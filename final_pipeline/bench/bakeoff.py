"""Injection-recovery bake-off of outlier-rejection methods on real TESS LCs.

Mirrors `data_refine/bench_hygiene.py` (the ZTF bake-off) so the two tables are
read side by side.  For every real light curve in a class-stratified sample we

  (a) label the *signal-excursion* cadences independently of every method
      (`inject.signal_points`, from the catalogue period only);
  (b) inject four families of synthetic artifact at known indices;
  (c) run each method and score artifact recall against signal retention.

Scores reported per method:
  signal ret.  fraction of labelled signal cadences kept
  real ret.    fraction of all non-injected cadences kept
  per-family   recall of each injected artifact family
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
from final_pipeline.config import BANK_H5              # noqa: E402

BANK = str(BANK_H5)


# ── the method table ────────────────────────────────────────────────────────
def _pace(**kw):
    def f(t, m, e, c):
        return PT.pace_tess(t, m, e, periods=[c["period"]], **kw)
    return f


METHODS = {
    "1 mad_clip(5,3)  [STATUS QUO]": lambda t, m, e, c: M.mad_clip(t, m, e),
    "2 mad_clip asymmetric 5/15":    lambda t, m, e, c: M.mad_clip_asym(t, m, e),
    "3 Hampel (time, 1 h window)":   lambda t, m, e, c: M.hampel(t, m, e),
    "4 AR(2) innovations":           lambda t, m, e, c: M.ar_innov(t, m, e, p=2),
    "5 CAR(1)/DRW Kalman":           lambda t, m, e, c: M.car1(t, m, e),
    "6 phase-binned median clip":    lambda t, m, e, c: M.phase_clip(t, m, e, period=c["period"]),
    "7 PACE-T model only":           _pace(witnesses=(), force_on=False, detect_level_shift=False),
    "8 PACE-T +W1 (or)":             _pace(witnesses=("W1",), force_on=False, detect_level_shift=False),
    "9 PACE-T +W3 (or)":             _pace(witnesses=("W3",), force_on=False, detect_level_shift=False),
    "A PACE-T +W1|W3 (any)":         _pace(witnesses=("W1", "W3"), combine="any",
                                           force_on=False, detect_level_shift=False),
    "B PACE-T +W1&W3 (all)":         _pace(witnesses=("W1", "W3"), combine="all",
                                           force_on=False, detect_level_shift=False),
    "C PACE-T +W1&W3 +force":        _pace(witnesses=("W1", "W3"), combine="all",
                                           force_on=True, detect_level_shift=False),
    "D PACE-T +W1&W3 +force +lvlsh": _pace(witnesses=("W1", "W3"), combine="all",
                                           force_on=True, detect_level_shift=True),
    "E PACE-T no period (tier 2)":   lambda t, m, e, c: PT.pace_tess(
        t, m, e, periods=None, witnesses=("W1",), force_on=True, detect_level_shift=False),
}
FAMILIES = [IJ.CR, IJ.DUMP, IJ.RAMP, IJ.APER]


def score_one(args):
    sid, cls, period, seed, methods = args
    import h5py
    with h5py.File(BANK, "r") as f:
        g = f["lightcurves"][sid]
        t, m, e = s0_clean(g["time"][:], g["mag"][:], g["magerr"][:])
    if t.size < 500:
        return None
    sig_pts = IJ.signal_points(t, m, period)
    rng = np.random.default_rng(seed)
    m2, e2, art, delta = IJ.inject(t, m, e, rng)
    clean_pts = art == IJ.CLEAN
    # a cadence is "recoverable" only if its injected displacement exceeds the
    # nomination threshold times the local scatter it has to stand out from
    core = max(IJ.shorth_core(m)[1], float(np.median(e)), 1e-6)
    recoverable = np.abs(delta) > 4.5 * core
    ctx = {"period": period}
    rows = []
    for name in methods:
        t0 = time.time()
        try:
            keep = np.asarray(METHODS[name](t, m2, e2, ctx), bool)
        except Exception as exc:                      # a method that dies scores nothing
            rows.append(dict(sid=sid, cls=cls, method=name, failed=str(exc)))
            continue
        r = dict(sid=sid, cls=cls, method=name, n=t.size, secs=time.time() - t0,
                 n_kept=int(keep.sum()),
                 sig_n=int((sig_pts & clean_pts).sum()),
                 sig_kept=int((sig_pts & clean_pts & keep).sum()),
                 real_n=int(clean_pts.sum()), real_kept=int((clean_pts & keep).sum()))
        for fam in FAMILIES:
            sel = art == fam
            r[f"f{fam}_n"] = int(sel.sum())
            r[f"f{fam}_hit"] = int((sel & ~keep).sum())
            r[f"f{fam}_rn"] = int((sel & recoverable).sum())
            r[f"f{fam}_rhit"] = int((sel & recoverable & ~keep).sum())
        rows.append(r)
    return rows


def sample(bank, per_class, seed=0):
    import h5py
    with h5py.File(bank, "r") as f:
        gt = f["metadata/ground_truth"]
        sid = np.array([s.decode() for s in gt["sample_id"][:]])
        cls = np.array([s.decode() for s in gt["table5_type"][:]])
        per = gt["period"][:]
        npt = gt["num_valid_points"][:]
    rng = np.random.default_rng(seed)
    ok = np.isfinite(per) & (per > 0) & (npt >= 500)
    out = []
    for c in np.unique(cls):
        idx = np.flatnonzero(ok & (cls == c))
        if idx.size == 0:
            continue
        pick = rng.choice(idx, min(per_class, idx.size), replace=False)
        out.extend((sid[i], c, float(per[i])) for i in pick)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank", default=BANK)
    ap.add_argument("--per-class", type=int, default=120)
    ap.add_argument("--n-jobs", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--methods", default="all")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(HERE), "outputs", "bakeoff.parquet"))
    a = ap.parse_args()

    methods = list(METHODS) if a.methods == "all" else [
        k for k in METHODS if any(k.startswith(p) for p in a.methods.split(","))]
    objs = sample(a.bank, a.per_class, a.seed)
    print(f"{len(objs)} objects x {len(methods)} methods", flush=True)
    tasks = [(s, c, p, a.seed + i, methods) for i, (s, c, p) in enumerate(objs)]

    rows, t0 = [], time.time()
    with ProcessPoolExecutor(max_workers=a.n_jobs) as ex:
        for k, r in enumerate(ex.map(score_one, tasks, chunksize=1), 1):
            if r:
                rows.extend(r)
            if k % 100 == 0:
                el = time.time() - t0
                print(f"  {k}/{len(tasks)}  {el:.0f}s  eta {el/k*(len(tasks)-k):.0f}s", flush=True)
    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    df.to_parquet(a.out, index=False)
    report(df)
    print(f"\nwrote {a.out}")


def report(df, classes=("EA", "EB", "EW", "RRab", "DSCT", "ROT", "GCAS", "YSO")):
    ok = df[df.get("failed").isna()] if "failed" in df else df
    print("\n" + "=" * 104)
    print("recall columns are over RECOVERABLE cadences (injected displacement "
          "> 4.5 x local scatter)")
    print(f"{'method':32s} {'signal':>7s} {'real':>7s} " +
          " ".join(f"{IJ.NAMES[f][:9]:>9s}" for f in FAMILIES) + f" {'s/obj':>7s}")
    print("-" * 104)
    for name in ok.method.unique():
        d = ok[ok.method == name]
        line = f"{name:32s} {100*d.sig_kept.sum()/max(d.sig_n.sum(),1):7.1f} " \
               f"{100*d.real_kept.sum()/max(d.real_n.sum(),1):7.1f} "
        line += " ".join(f"{100*d[f'f{f}_rhit'].sum()/max(d[f'f{f}_rn'].sum(),1):9.1f}" for f in FAMILIES)
        line += f" {d.secs.mean():7.3f}"
        print(line)
    print("=" * 104)
    print("\nsignal retention by class (%):")
    cl = [c for c in classes if c in set(ok.cls)]
    print(f"{'method':32s} " + " ".join(f"{c:>8s}" for c in cl))
    for name in ok.method.unique():
        d = ok[ok.method == name]
        cells = []
        for c in cl:
            dd = d[d.cls == c]
            cells.append(f"{100*dd.sig_kept.sum()/max(dd.sig_n.sum(),1):8.1f}")
        print(f"{name:32s} " + " ".join(cells))


if __name__ == "__main__":
    main()
