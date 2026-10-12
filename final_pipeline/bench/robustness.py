"""Robustness of PACE-T to a wrong period and to its own parameters.

Two questions the ZTF benchmark never had to answer in this form.

1. WRONG PERIOD.  PACE-T's reference is a fold at a supplied period.  The
   Gao+2025 catalogue period is a period-finder output, and period finders
   return P/2 and 2P.  If a wrong period silently produced a bad model, PACE-T
   would nominate real signal and the `min_gain` gate would be the only thing
   standing between the pipeline and a repeat of the MAD failure.  This measures
   signal retention when the fold is deliberately corrupted.

2. PARAMETER SENSITIVITY.  A result that only holds at one setting of `k_nom`
   or `phase_err` is a tuned result, not a robust one.  This sweeps each
   parameter one at a time and reports signal retention and deletion rate on
   real, uncorrupted photometry.
"""
from __future__ import annotations
import argparse, os, sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))

import inject as IJ                                    # noqa: E402
from final_pipeline import pace_tess as PT             # noqa: E402
from final_pipeline.hygiene import clean as s0_clean   # noqa: E402
from bakeoff import BANK, sample                       # noqa: E402

PERIOD_CASES = {"true P": 1.0, "P/2": 0.5, "2P": 2.0, "1.37P": 1.37, "P/3": 1 / 3.0}
SWEEPS = {
    "k_nom":     [3.5, 4.0, 4.5, 5.0, 6.0],
    "phase_err": [0.0, 0.002, 0.005, 0.010, 0.020],
    "dphi":      [0.001, 0.002, 0.004, 0.008, 0.016],
    "n_wit":     [1, 2, 3, 5],
    "min_gain":  [0.05, 0.10, 0.20, 0.40],
}


def one(args):
    sid, cls, period, mode = args
    import h5py
    with h5py.File(BANK, "r") as f:
        g = f["lightcurves"][sid]
        t, m, e = s0_clean(g["time"][:], g["mag"][:], g["magerr"][:])
    if t.size < 500:
        return None
    sig = IJ.signal_points(t, m, period)          # labelled at the TRUE period
    rows = []
    if mode == "period":
        for name, mult in PERIOD_CASES.items():
            keep, det = PT.pace_tess(t, m, e, periods=[period * mult], return_detail=True)
            rows.append(dict(sid=sid, cls=cls, axis="period", setting=name,
                             n=t.size, n_drop=int((~keep).sum()),
                             sig_n=int(sig.sum()), sig_kept=int((sig & keep).sum()),
                             used_phase=det["used_phase"], gain=det["gain"]))
        rng = np.random.default_rng(abs(hash(sid)) % 2**31)
        keep, det = PT.pace_tess(t, m, e, periods=[float(rng.uniform(0.1, 10.0))],
                                 return_detail=True)
        rows.append(dict(sid=sid, cls=cls, axis="period", setting="random P",
                         n=t.size, n_drop=int((~keep).sum()),
                         sig_n=int(sig.sum()), sig_kept=int((sig & keep).sum()),
                         used_phase=det["used_phase"], gain=det["gain"]))
    else:
        for par, vals in SWEEPS.items():
            for v in vals:
                keep = PT.pace_tess(t, m, e, periods=[period], **{par: v})
                rows.append(dict(sid=sid, cls=cls, axis=par, setting=str(v),
                                 n=t.size, n_drop=int((~keep).sum()),
                                 sig_n=int(sig.sum()), sig_kept=int((sig & keep).sum()),
                                 used_phase=True, gain=np.nan))
    return rows


def report(df):
    for axis in df.axis.unique():
        d = df[df.axis == axis]
        print(f"\n### {axis}")
        print(f"{'setting':12s} {'signal ret%':>11s} {'deleted%':>9s} "
              f"{'used phase%':>11s} {'EA sig ret%':>11s}")
        order = (list(PERIOD_CASES) + ["random P"]) if axis == "period" \
            else [str(v) for v in SWEEPS[axis]]
        for s in order:
            dd = d[d.setting == s]
            if dd.empty:
                continue
            ea = dd[dd.cls == "EA"]
            print(f"{s:12s} {100*dd.sig_kept.sum()/max(dd.sig_n.sum(),1):11.2f} "
                  f"{100*dd.n_drop.sum()/max(dd.n.sum(),1):9.3f} "
                  f"{100*dd.used_phase.mean():11.1f} "
                  f"{100*ea.sig_kept.sum()/max(ea.sig_n.sum(),1):11.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["period", "params", "both"], default="both")
    ap.add_argument("--per-class", type=int, default=60)
    ap.add_argument("--n-jobs", type=int, default=30)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(HERE), "outputs",
                                                  "robustness.parquet"))
    a = ap.parse_args()
    objs = sample(BANK, a.per_class, 1)
    modes = ["period", "params"] if a.mode == "both" else [a.mode]
    rows = []
    for mode in modes:
        tasks = [(s, c, p, mode) for s, c, p in objs]
        print(f"{mode}: {len(tasks)} objects", flush=True)
        with ProcessPoolExecutor(max_workers=a.n_jobs) as ex:
            for r in ex.map(one, tasks, chunksize=1):
                if r:
                    rows.extend(r)
    df = pd.DataFrame(rows)
    df.to_parquet(a.out, index=False)
    report(df)
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
