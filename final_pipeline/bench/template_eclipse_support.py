#!/usr/bin/env python3
"""How much real data is left under the eclipse when the template is fitted?

`template_amplitude_audit.py` asks what the template's amplitude is.  This asks
the prior question: was there anything there to fit.

Comparing v1 and v2 template *depths* turns out to be the wrong comparison, and
the reason is worth stating.  Under the 5-sigma-MAD clip a detached eclipser can
lose every cadence inside its own eclipse -- the clip's sigma is estimated from
the out-of-eclipse level, so in-eclipse points are outliers by construction.  An
order-16 Fourier series is then fitted through a hole, and what it puts there is
an extrapolation: sometimes it collapses to nothing, sometimes it overshoots and
produces a template DEEPER than the real eclipse.  Measured on 40 EA, 70% come
out shallower under v1 and 15% come out deeper.

So "v1 makes eclipse templates shallow" understates it.  The templates are not
shallow, they are **unconstrained** -- and a depth read off one is not a
measurement of anything.  Phase support is the statistic that says so directly.

Run:
  python final_pipeline/bench/template_eclipse_support.py --n 200 --n-jobs 30
"""
from __future__ import annotations

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from final_pipeline import bank, hygiene_switch, templates as T   # noqa: E402
from final_pipeline.config import OUTPUT_ROOT                     # noqa: E402
from final_pipeline.hygiene import clean as s0_clean              # noqa: E402

WIN = 0.05          # half-width in phase of the "eclipse window"


def one(arg):
    sid, cls, P = arg
    try:
        t, m, e = s0_clean(*bank.read_raw(sid))
    except Exception:
        return None
    if t.size < 500 or not (np.isfinite(P) and P > 0):
        return None
    ph = ((t - t[0]) % P) / P
    keep = {"v1": hygiene_switch._mad_clip_v1(m),
            "v2": np.asarray(hygiene_switch.pace_tess(t, m, e, periods=[P]), bool)}

    # Locate the eclipse from the UNCLIPPED fold, so neither cleaning gets to
    # define where its own performance is measured.
    c, med, _ = T.bin_curve(ph, m, 100)
    if c.size < 20:
        return None
    phi0 = float(c[int(np.argmax(med))])
    inw = np.abs((ph - phi0 + 0.5) % 1.0 - 0.5) < WIN
    n_in = int(inw.sum())
    if n_in < 20:
        return None
    out = dict(sample_id=sid, cls=cls, P=P, n=int(t.size), n_in=n_in,
               frac_in_raw=n_in / t.size)
    for k, msk in keep.items():
        out[f"support_{k}"] = float((msk & inw).sum() / n_in)
        out[f"deleted_{k}"] = float((~msk).mean())
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--classes", default="EA,EB,EW,RRab,ROT")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--n-jobs", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)

    s1 = pd.read_parquet(OUTPUT_ROOT / "s1_refine.parquet",
                         columns=["sample_id", "cls", "P_refined", "foldable"])
    s1 = s1[s1.foldable]
    rng = np.random.default_rng(a.seed)
    jobs = []
    for c in a.classes.split(","):
        s = s1[s1.cls == c]
        s = s.iloc[rng.permutation(len(s))[:a.n]]
        jobs += list(zip(s.sample_id, s.cls, s.P_refined))
    print(f"{len(jobs)} objects", flush=True)

    rows = []
    with ProcessPoolExecutor(max_workers=a.n_jobs) as ex:
        for r in ex.map(one, jobs, chunksize=4):
            if r:
                rows.append(r)
    d = pd.DataFrame(rows)
    d.to_parquet(OUTPUT_ROOT / "template_eclipse_support.parquet", index=False)

    g = d.groupby("cls").agg(
        n=("support_v1", "size"),
        support_v1=("support_v1", "median"),
        support_v2=("support_v2", "median"),
        wiped_v1=("support_v1", lambda v: 100 * (v < 0.05).mean()),
        wiped_v2=("support_v2", lambda v: 100 * (v < 0.05).mean()),
        deleted_v1=("deleted_v1", lambda v: 100 * v.median()),
        deleted_v2=("deleted_v2", lambda v: 100 * v.median()),
    )
    print("\n### fraction of the eclipse-window cadences still present when the "
          "template is fitted\n")
    print(g.to_string(float_format=lambda v: f"{v:9.3f}"))
    print("\n  support_*  median fraction of in-window cadences surviving "
          "(1.000 = nothing removed)")
    print("  wiped_*    % of objects with under 5% of the window left -- the "
          "template there is\n             an extrapolation, and its depth is "
          "not a measurement")
    print("  deleted_*  median % of ALL cadences removed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
