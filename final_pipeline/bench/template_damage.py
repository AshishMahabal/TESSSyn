"""SUPERSEDED by `bench/dip_recovery.py`.  Kept because its numbers are quoted
in PACE_TESS.md's history and because it is the only bench that runs the frozen
S3 fitters themselves; do not cite it as evidence about eclipse damage.

Its flaw is structural: it compares each cleaning's template against the
*uncleaned* template, and "uncleaned" is not the true eclipse -- it is the true
eclipse plus every cosmic ray and scattered-light ramp in the sector.  A method
is therefore debited for artifacts it correctly removed and credited for damage
it did not do, and there is no ground truth anywhere in the comparison.
`dip_recovery.py` injects eclipses of known depth into real hosts instead, so
the same question has an exact answer.

The original docstring follows.

The decision-relevant test: what each cleaning does to the S3 template.

Templates are what S5 actually paints synthetic training data from, so a
cleaning that shrinks an eclipse in the template has changed what the synthetic
eclipsing binaries *are*.  This runs the frozen TESS S3 fitters themselves
(`tess_repro.datasets.template_fitters`) on real light curves folded at the
Gao+2025 catalogue period, under each cleaning, and compares the templates.

Reported per class and fitter:
  depth      max(template) - median(template), in mag (fainter = larger)
  vs raw     that depth over the depth obtained with no clipping at all
  duty       fraction of the phase grid where the template is deeper than 25%
             of its own peak depth — the width the eclipse is smeared to
"""
from __future__ import annotations
import argparse, os, sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
if os.environ.get("TESS_REPRO_CODE"):            # frozen reference tree
    sys.path.insert(0, os.environ["TESS_REPRO_CODE"])

import baselines as M                                  # noqa: E402
from final_pipeline import pace_tess as PT             # noqa: E402
from final_pipeline.hygiene import clean as s0_clean   # noqa: E402
from bakeoff import BANK, sample                       # noqa: E402
from tess_repro.datasets import template_fitters as TF  # noqa: E402

GRID = (np.arange(200) + 0.5) / 200
CLEANINGS = {
    "raw (S0 only, no clip)":  lambda t, m, e, c: np.ones(m.size, bool),
    "status quo 5sig MAD x3":  lambda t, m, e, c: M.mad_clip(t, m, e),
    "PACE-T":                  lambda t, m, e, c: PT.pace_tess(t, m, e, periods=[c["period"]]),
}
FITTERS = {
    "fourier_bic(2,12)": lambda ph, m, e: TF.fourier_bic(ph, m, e, GRID, 2, 12)[0],
    "phase_binned_median": lambda ph, m, e: TF.phase_binned_median(ph, m, e, GRID)[0],
}


def _shape(tmpl):
    med = float(np.median(tmpl))
    depth = float(np.max(tmpl) - med)
    if depth <= 0:
        return depth, np.nan
    return depth, float(np.mean(tmpl - med >= 0.25 * depth))


def one(args):
    sid, cls, period = args
    import h5py
    with h5py.File(BANK, "r") as f:
        g = f["lightcurves"][sid]
        t, m, e = s0_clean(g["time"][:], g["mag"][:], g["magerr"][:])
    if t.size < 500:
        return None
    ctx = {"period": period}
    rows = []
    for cname, fn in CLEANINGS.items():
        keep = np.asarray(fn(t, m, e, ctx), bool)
        if keep.sum() < 100:
            continue
        tk, mk, ek = t[keep], m[keep], e[keep]
        ph = ((tk - t[0]) / period) % 1.0
        for fname, fit in FITTERS.items():
            try:
                tmpl = fit(ph, mk, np.clip(ek, 1e-4, None))
            except Exception:
                continue
            if not np.all(np.isfinite(tmpl)):
                continue
            d, duty = _shape(tmpl)
            rows.append(dict(sid=sid, cls=cls, cleaning=cname, fitter=fname,
                             depth=d, duty=duty, n_kept=int(keep.sum())))
    return rows


def report(df):
    for fname in df.fitter.unique():
        print(f"\n### fitter: {fname}")
        d = df[df.fitter == fname]
        base = (d[d.cleaning == "raw (S0 only, no clip)"]
                .set_index("sid").depth)
        print(f"{'class':10s} {'cleaning':26s} {'depth':>8s} {'vs raw':>8s} {'duty':>7s} {'n':>6s}")
        for c in sorted(d.cls.unique()):
            for cname in CLEANINGS:
                dd = d[(d.cls == c) & (d.cleaning == cname)]
                if dd.empty:
                    continue
                ratio = (dd.depth.values / base.reindex(dd.sid).values)
                ratio = ratio[np.isfinite(ratio)]
                print(f"{c:10s} {cname:26s} {dd.depth.median():8.4f} "
                      f"{np.median(ratio) if ratio.size else float('nan'):8.3f} "
                      f"{dd.duty.median():7.3f} {len(dd):6d}")
            print()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--classes", default="EA,EB,EW,RRab,DSCT")
    ap.add_argument("--per-class", type=int, default=200)
    ap.add_argument("--n-jobs", type=int, default=30)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(HERE), "outputs",
                                                  "template_damage.parquet"))
    a = ap.parse_args()
    want = set(a.classes.split(","))
    objs = [o for o in sample(BANK, a.per_class, 0) if o[1] in want]
    print(f"{len(objs)} objects", flush=True)
    rows = []
    with ProcessPoolExecutor(max_workers=a.n_jobs) as ex:
        for r in ex.map(one, objs, chunksize=1):
            if r:
                rows.extend(r)
    df = pd.DataFrame(rows)
    df.to_parquet(a.out, index=False)
    report(df)
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
