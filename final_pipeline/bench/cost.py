"""What each cleaning costs on REAL, uncorrupted TESS photometry.

The bake-off measures behaviour against *injected* artifacts.  This measures the
other half of the question the user actually asked — whether anything real is
being chopped off — with no injection at all: run each cleaning on the real
curve and report what it deleted and where.

Per class:
  deleted        % of cadences removed
  damaged        % of objects that lost at least one cadence
  enrich         deletions falling within +-0.05 in phase of the fold minimum,
                 over the 0.10 expected by chance.  >1 means the cleaning is
                 preferentially eating the eclipse.
  amp ret.       5-95 percentile magnitude range after / before
  depth ret.     (fold minimum - modal level) after / before, which is the
                 quantity S3 templates and S5 painting actually inherit
"""
from __future__ import annotations
import argparse, os, sys, time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))

import baselines as M                                  # noqa: E402
import inject as IJ                                    # noqa: E402
from final_pipeline import pace_tess as PT             # noqa: E402
from final_pipeline.hygiene import clean as s0_clean   # noqa: E402
from bakeoff import BANK, sample                       # noqa: E402

CLEANINGS = {
    "status quo 5sig MAD x3": lambda t, m, e, c: M.mad_clip(t, m, e),
    "PACE-T (default)":       lambda t, m, e, c: PT.pace_tess(t, m, e, periods=[c["period"]]),
    "PACE-T +lvlshift (off by default)":
                              lambda t, m, e, c: PT.pace_tess(t, m, e, periods=[c["period"]],
                                                              detect_level_shift=True),
    "PACE-T tier 2 (no P)":   lambda t, m, e, c: PT.pace_tess(t, m, e, periods=None,
                                                              witnesses=("W1",)),
}
NB = 200


def _fold_stats(t, m, P, nb=NB):
    """(modal level, fold-minimum level, phase of minimum) at period P."""
    mode, _ = IJ.shorth_core(m)
    ph = ((t - t[0]) / P) % 1.0
    b = np.minimum((ph * nb).astype(np.int64), nb - 1)
    o = np.argsort(b, kind="stable")
    bs, ms = b[o], m[o]
    ed = np.searchsorted(bs, np.arange(nb + 1))
    med = np.full(nb, np.nan)
    for i in range(nb):
        if ed[i + 1] - ed[i] >= 3:
            med[i] = np.median(ms[ed[i]:ed[i + 1]])
    if not np.isfinite(med).any():
        return mode, np.nan, np.nan
    j = int(np.nanargmax(med))          # faintest bin = deepest eclipse
    return mode, float(med[j]), (j + 0.5) / nb


def one(args):
    sid, cls, period, names = args
    import h5py
    with h5py.File(BANK, "r") as f:
        g = f["lightcurves"][sid]
        t, m, e = s0_clean(g["time"][:], g["mag"][:], g["magerr"][:])
    if t.size < 500:
        return None
    ph = ((t - t[0]) / period) % 1.0
    mode0, fmin0, phmin = _fold_stats(t, m, period)
    lo0, hi0 = np.percentile(m, [5, 95])
    near = np.abs(((ph - phmin + 0.5) % 1.0) - 0.5) <= 0.05
    ctx = {"period": period}
    rows = []
    for name in names:
        t0 = time.time()
        keep = np.asarray(CLEANINGS[name](t, m, e, ctx), bool)
        drop = ~keep
        r = dict(sid=sid, cls=cls, cleaning=name, n=t.size, secs=time.time() - t0,
                 n_drop=int(drop.sum()), damaged=int(drop.any()),
                 drop_near=int((drop & near).sum()), near_frac=float(near.mean()))
        if keep.sum() >= 50:
            lo1, hi1 = np.percentile(m[keep], [5, 95])
            _, fmin1, _ = _fold_stats(t[keep], m[keep], period)
            r["amp_ret"] = float((hi1 - lo1) / max(hi0 - lo0, 1e-9))
            r["depth_ret"] = float((fmin1 - mode0) / (fmin0 - mode0)) \
                if np.isfinite(fmin0) and abs(fmin0 - mode0) > 1e-9 else np.nan
        else:
            r["amp_ret"] = r["depth_ret"] = np.nan
        rows.append(r)
    return rows


def report(df):
    for name in df.cleaning.unique():
        d = df[df.cleaning == name]
        print(f"\n### {name}")
        print(f"{'class':10s} {'n':>5s} {'deleted%':>9s} {'damaged%':>9s} "
              f"{'enrich':>7s} {'amp ret':>8s} {'depth ret':>10s}")
        for c in sorted(d.cls.unique(), key=lambda x: -d[d.cls == x].n_drop.sum()):
            dd = d[d.cls == c]
            nd, nn = dd.n_drop.sum(), dd.n.sum()
            exp = (dd.near_frac * dd.n_drop).sum()
            enr = nd and exp and (dd.drop_near.sum() / exp)
            print(f"{c:10s} {len(dd):5d} {100*nd/max(nn,1):9.4f} "
                  f"{100*dd.damaged.mean():9.1f} {enr if enr else float('nan'):7.2f} "
                  f"{dd.amp_ret.median():8.3f} {dd.depth_ret.median():10.3f}")
        print(f"{'ALL':10s} {len(d):5d} {100*d.n_drop.sum()/max(d.n.sum(),1):9.4f} "
              f"{100*d.damaged.mean():9.1f} "
              f"{d.drop_near.sum()/max((d.near_frac*d.n_drop).sum(),1e-9):7.2f} "
              f"{d.amp_ret.median():8.3f} {d.depth_ret.median():10.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=120)
    ap.add_argument("--n-jobs", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(HERE), "outputs", "cost.parquet"))
    a = ap.parse_args()
    objs = sample(BANK, a.per_class, a.seed)
    names = list(CLEANINGS)
    print(f"{len(objs)} objects x {len(names)} cleanings", flush=True)
    tasks = [(s, c, p, names) for s, c, p in objs]
    rows, t0 = [], time.time()
    with ProcessPoolExecutor(max_workers=a.n_jobs) as ex:
        for k, r in enumerate(ex.map(one, tasks, chunksize=1), 1):
            if r:
                rows.extend(r)
            if k % 200 == 0:
                el = time.time() - t0
                print(f"  {k}/{len(tasks)}  {el:.0f}s eta {el/k*(len(tasks)-k):.0f}s", flush=True)
    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    df.to_parquet(a.out, index=False)
    report(df)
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
