#!/usr/bin/env python3
"""Why did the class theta target move?  Hygiene, or the estimator?

`theta_c` is what S4 calibration matches: synthetic curves of class c must fold
as tightly as the real ones.  So if `theta_c` has moved away from the frozen
pipeline's value, synthesis will be tuned to a different target, and it matters
whether the move is a real improvement or an artifact of changing the ruler.

Two things changed at once between the frozen pipeline and this one:

  hygiene    v1, the iterative 5-sigma-MAD clip, which erases 83.5% of injected
             eclipses outright (PACE_TESS.md 2), became v2 PACE-T
  estimator  theta at n_b = 10 on one arbitrary bin origin became n_b = 15
             averaged over 96 origins

Both push theta down and the char table cannot separate them.  This runs the
2x2 on the same objects at the same refined period, so each contribution is
attributed rather than assumed.  EA is the class under suspicion -- it is a
loose class in the spec (0.567) whose target moved like a tight one -- and ROT
is the control: an eclipse-free class where only the estimator should matter.
"""
from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from final_pipeline import bank, char, hygiene_switch, pdm      # noqa: E402
from final_pipeline.config import OUTPUT_ROOT                   # noqa: E402

ARMS = {"spec  (n_b=10, 1 origin)": dict(nbins=10, align=1),
        "prod  (n_b=15, 96 origins)": dict(nbins=pdm.N_BINS, align=None)}


def one(arg):
    sid, cls, P = arg
    t0, m0, e0, f0 = bank.read_raw(sid, flux=True)
    out = {"sample_id": sid, "cls": cls, "P": P}
    for hy in ("v1", "v2"):
        prep = hygiene_switch.prepare_lc(t0, m0, e0, periods=[P], flux=f0,
                                         version_=hy)
        if not prep.folded:
            return None
        for aname, kw in ARMS.items():
            out[f"{hy} | {aname}"] = pdm.theta(prep.t, prep.m, P, **kw)
        out[f"n_{hy}"] = prep.n_points
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--classes", default="EA,EB,ROT,DSCT,EW,RRab")
    ap.add_argument("--per-class", type=int, default=250)
    ap.add_argument("--n-jobs", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)

    df = pd.read_parquet(OUTPUT_ROOT / "s1_refine.parquet")
    prior = df[char.prior_mask(df)]
    rng = np.random.default_rng(a.seed)
    jobs = []
    for c in a.classes.split(","):
        s = prior[prior.cls == c]
        s = s.iloc[rng.permutation(len(s))[:a.per_class]]
        jobs += list(zip(s.sample_id, s.cls, s.P_refined))
    print(f"{len(jobs)} objects", flush=True)

    rows = []
    with ProcessPoolExecutor(max_workers=a.n_jobs) as ex:
        for r in ex.map(one, jobs, chunksize=2):
            if r:
                rows.append(r)
    d = pd.DataFrame(rows)
    d.to_parquet(OUTPUT_ROOT / "char_theta_provenance.parquet", index=False)

    cols = [f"{h} | {a_}" for h in ("v1", "v2") for a_ in ARMS]
    med = d.groupby("cls")[cols].median()
    print("\n### median theta, same objects, same period\n")
    print(med.to_string(float_format=lambda v: f"{v:7.4f}"))

    print("\n### attribution: how much of the move is hygiene, how much is the ruler\n")
    sp, pr = list(ARMS)
    att = pd.DataFrame({
        "frozen (v1, spec ruler)": med[f"v1 | {sp}"],
        "ruler only (v1, prod)": med[f"v1 | {pr}"],
        "hygiene only (v2, spec)": med[f"v2 | {sp}"],
        "ours (v2, prod ruler)": med[f"v2 | {pr}"],
    })
    att["d_ruler"] = att["ruler only (v1, prod)"] - att["frozen (v1, spec ruler)"]
    att["d_hygiene"] = att["hygiene only (v2, spec)"] - att["frozen (v1, spec ruler)"]
    att["d_total"] = att["ours (v2, prod ruler)"] - att["frozen (v1, spec ruler)"]
    print(att.to_string(float_format=lambda v: f"{v:+8.4f}"))
    print("\n  d_hygiene is the eclipse-preservation term.  It should be ~0 for a "
          "class with no sharp\n  feature and clearly negative for the eclipsers "
          "if PACE-T is doing what the dip\n  experiment says it does.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
