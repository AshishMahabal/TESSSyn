"""Does the local frequency snap recover a known period?

The spec freezes the PDM bin count at n_b = 10.  That is a single phase
resolution, and this pipeline has now met the same pathology three times:
the 5-sigma MAD clip (a single amplitude scale), Q95-Q5 (a single occupancy
scale) and now theta (a single phase scale).  Each was calibrated for sparse
sampling and each destroys a feature that 2-min cadence resolves.

Method.  Real TESS noise, real gaps: the residual of a real light curve about
its own robust time model.  A signal of KNOWN period and known duty is injected,
the catalogue period is displaced by a known number of grid steps, and the local
snap is asked to put it back.  Scored as |log10(P_ref / P_true)|, and as the
fraction of objects recovered to within 0.1%.

theta at the true period is reported too, because it is not only an intermediate:
`characterize()` routes on it (< 0.40 clean, < 0.70 quasi, else complex), so a
theta that is high for a narrow eclipse mislabels the object for S5.
"""
from __future__ import annotations
import argparse, os, sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))

from final_pipeline import pdm                                     # noqa: E402
from final_pipeline.pace_tess import time_model                    # noqa: E402
from final_pipeline.hygiene import clean as s0_clean               # noqa: E402
from bakeoff import BANK, sample                                   # noqa: E402
from amplitude_bench import _signal                                # noqa: E402

DUTIES = (0.01, 0.02, 0.04, 0.08, 0.16, 0.32)
SHAPES = ("vee", "box", "sine")
OFFSETS = (0, 3, 8, 20)          # grid steps the catalogue period is displaced
AMP = 0.20
NBINS = (10, 50, 200, "multi", "morph")


def one(args):
    sid, cls, _, seed = args
    import h5py
    with h5py.File(BANK, "r") as f:
        g = f["lightcurves"][sid]
        t, m, e = s0_clean(g["time"][:], g["mag"][:], g["magerr"][:])
    if t.size < 2000:
        return None
    fit, _ = time_model(t, m)
    noise = m - fit
    t = t - t[0]
    T = float(t[-1])
    P_true = T / 9.0                       # 9 clean cycles
    ph = np.mod(t, P_true) / P_true
    rows = []
    for shape in SHAPES:
        for duty in (DUTIES if shape != "sine" else (0.5,)):
            mm = -11.0 + _signal(ph, shape, duty, AMP) + noise
            V = float(mm.var())
            mc = mm - mm.mean()
            for nb in NBINS:
                for k in OFFSETS:
                    P0 = 1.0 / (1.0 / P_true + k / (5.0 * T))
                    _, P_ref, det = pdm.local_refine(t, mm, P0, T, nbins=nb,
                                                     var_tot=V, m_centred=mc,
                                                     align=ALIGN,
                                                     return_detail=True)
                    # theta at the TRUE period, at whatever resolution this
                    # setting actually used -- for "multi" that is chosen per
                    # object, so it cannot be read off the column header
                    th_true = pdm.theta(t, mm, P_true, nbins=det.get("nbins", pdm.N_BINS),
                                        var_tot=V, m_centred=mc, align=ALIGN)
                    rows.append(dict(sid=sid, cls=cls, shape=shape, duty=duty,
                                     nbins=str(nb), offset=k,
                                     used_nbins=int(det.get("nbins", 0)),
                                     theta_true=th_true,
                                     dlogP=abs(np.log10(P_ref / P_true))))
    return rows


def report(df):
    print("\n### |log10(P_ref/P_true)| after the snap — median over all "
          "displacements (0.00043 = 0.1%)")
    print(f"{'shape/duty':>12s} " + " ".join(f"{'nb='+n:>12s}" for n in map(str, NBINS)))
    for shape in SHAPES:
        for duty in sorted(df[df.shape_ == shape].duty.unique()):
            d = df[(df.shape_ == shape) & (df.duty == duty)]
            cells = [f"{d[d.nbins==str(n)].dlogP.median():12.5f}" for n in NBINS]
            print(f"{shape+'/'+format(duty,'g'):>12s} " + " ".join(cells))
    print("\n### recovered to within 0.1% in log P (%)")
    print(f"{'shape/duty':>12s} " + " ".join(f"{'nb='+n:>12s}" for n in map(str, NBINS)))
    for shape in SHAPES:
        for duty in sorted(df[df.shape_ == shape].duty.unique()):
            d = df[(df.shape_ == shape) & (df.duty == duty)]
            cells = [f"{100*(d[d.nbins==str(n)].dlogP < np.log10(1.001)).mean():12.1f}"
                     for n in NBINS]
            print(f"{shape+'/'+format(duty,'g'):>12s} " + " ".join(cells))
    print("\n### resolution actually used (median bins)")
    print(f"{'shape/duty':>12s} " + " ".join(f"{'nb='+n:>12s}" for n in map(str, NBINS)))
    for shape in SHAPES:
        for duty in sorted(df[df.shape_ == shape].duty.unique()):
            d = df[(df.shape_ == shape) & (df.duty == duty)]
            cells = [f"{d[d.nbins==str(n)].used_nbins.median():12.0f}" for n in NBINS]
            print(f"{shape+'/'+format(duty,'g'):>12s} " + " ".join(cells))
    print("\n### theta at the TRUE period — this is what characterize() routes on")
    print(f"{'shape/duty':>12s} " + " ".join(f"{'nb='+n:>12s}" for n in map(str, NBINS))
          + "   (<0.40 clean, <0.70 quasi, else complex)")
    for shape in SHAPES:
        for duty in sorted(df[df.shape_ == shape].duty.unique()):
            d = df[(df.shape_ == shape) & (df.duty == duty) & (df.offset == 0)]
            cells = [f"{d[d.nbins==str(n)].theta_true.median():12.4f}" for n in NBINS]
            print(f"{shape+'/'+format(duty,'g'):>12s} " + " ".join(cells))


ALIGN = None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=10)
    ap.add_argument("--nbins", default=None,
                    help="comma-separated ladder, e.g. 10,15,20,50")
    ap.add_argument("--align", type=int, default=None,
                    help="bin origins averaged over; 1 = single-origin control")
    ap.add_argument("--n-jobs", type=int, default=30)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(HERE), "outputs",
                                                  "refine_bench.parquet"))
    a = ap.parse_args()
    global ALIGN, NBINS
    ALIGN = a.align
    if a.nbins:
        NBINS = tuple(int(x) if x.strip().isdigit() else x.strip()
                      for x in a.nbins.split(","))
    objs = sample(BANK, a.per_class, 5)
    print(f"{len(objs)} host curves x {len(SHAPES)} shapes x {len(DUTIES)} duties "
          f"x {len(NBINS)} bin counts x {len(OFFSETS)} displacements", flush=True)
    tasks = [(s, c, p, i) for i, (s, c, p) in enumerate(objs)]
    rows = []
    with ProcessPoolExecutor(max_workers=a.n_jobs) as ex:
        for r in ex.map(one, tasks, chunksize=1):
            if r:
                rows.extend(r)
    df = pd.DataFrame(rows).rename(columns={"shape": "shape_"})
    df.to_parquet(a.out, index=False)
    report(df)
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
