"""Which raw-amplitude estimator recovers a known amplitude?

The question is not "which number is biggest" but "which one tracks the true
amplitude as the duty cycle shrinks", because the duty cycle is exactly what
Q95-Q5 is blind to.

Design.  Real TESS cadence, real gaps and real noise are taken from actual light
curves: the noise is the residual of a real curve about its own robust model, so
it carries the true per-cadence scatter, its time correlation and the sector's
gap structure.  A signal of KNOWN peak-to-peak amplitude is then added:

  * `box`    a flat-bottomed eclipse of duty d  (the hard case)
  * `vee`    a triangular eclipse of duty d     (a detached EA)
  * `sine`   a sinusoid                         (duty 0.5, the easy control)
  * `flat`   no signal at all                   (the null: what does each
                                                 estimator report on a constant
                                                 star? this is the noise floor)

Reported: recovered / true, as a function of duty cycle.  1.000 is correct,
below 1 is understatement, above 1 means the estimator is reading noise.
"""
from __future__ import annotations
import argparse, os, sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))

from final_pipeline.amplitude import ESTIMATORS                    # noqa: E402
from final_pipeline.pace_tess import phase_model, time_model       # noqa: E402
from final_pipeline.hygiene import clean as s0_clean               # noqa: E402
from bakeoff import BANK, sample                                   # noqa: E402

DUTIES = (0.002, 0.005, 0.01, 0.02, 0.04, 0.08, 0.16, 0.32, 0.50)
TRUE_AMP = 0.20          # mag, peak-to-peak of the injected signal
SHAPES = ("box", "vee", "sine", "flat")


def _signal(ph, shape, duty, amp):
    """Peak-to-peak of every shape returned here is exactly `amp`."""
    if shape == "flat":
        return np.zeros_like(ph)
    if shape == "sine":
        return 0.5 * amp * np.sin(2 * np.pi * ph)
    d = np.abs(((ph - 0.5 + 0.5) % 1.0) - 0.5)      # distance from phase 0.5
    if shape == "box":
        return amp * (d <= duty / 2.0).astype(float)
    return amp * np.clip(1.0 - 2.0 * d / duty, 0.0, None)          # vee


def one(args):
    sid, cls, period, seed = args
    import h5py
    with h5py.File(BANK, "r") as f:
        g = f["lightcurves"][sid]
        t, m, e = s0_clean(g["time"][:], g["mag"][:], g["magerr"][:])
    if t.size < 2000:
        return None
    # real noise: the curve's residual about its own robust time model, so the
    # per-cadence scatter, its correlation and the gap structure are all real
    fit, _ = time_model(t, m)
    noise = m - fit
    T = float(t[-1] - t[0])
    P = max(T / 12.0, 1e-3)             # 12 clean cycles, well above the gate
    ph = np.mod(t - t[0], P) / P
    rows = []
    for shape in SHAPES:
        for duty in (DUTIES if shape in ("box", "vee") else (np.nan,)):
            sig = _signal(ph, shape, duty if np.isfinite(duty) else 0.5, TRUE_AMP)
            mm = -11.0 + sig + noise
            truth = TRUE_AMP if shape != "flat" else 0.0
            for name, fn in ESTIMATORS.items():
                try:
                    a = float(fn(t - t[0], mm, e, P))
                except Exception:
                    a = np.nan
                rows.append(dict(sid=sid, cls=cls, shape=shape, duty=duty,
                                 estimator=name, amp=a, truth=truth,
                                 noise_sigma=float(np.std(noise))))
    return rows


def report(df):
    names = list(ESTIMATORS)
    for shape in ("box", "vee"):
        d = df[df.shape_ == shape]
        print(f"\n### {shape} eclipse, true peak-to-peak {TRUE_AMP} mag "
              f"— recovered / true (1.000 is correct)")
        print(f"{'duty':>7s} " + " ".join(f"{n[:20]:>21s}" for n in names))
        for duty in DUTIES:
            dd = d[d.duty == duty]
            cells = []
            for n in names:
                v = dd[dd.estimator == n].amp / TRUE_AMP
                cells.append(f"{v.median():21.3f}" if len(v) else " " * 21)
            print(f"{duty:7.3f} " + " ".join(cells))
    print(f"\n### sine (duty 0.5) and flat (the null) "
          f"— sine: recovered/true; flat: recovered in mag, and in units of the "
          f"curve's own noise sigma")
    print(f"{'case':>7s} " + " ".join(f"{n[:20]:>21s}" for n in names))
    for shape in ("sine", "flat"):
        dd = df[df.shape_ == shape]
        cells = []
        for n in names:
            s = dd[dd.estimator == n]
            if shape == "sine":
                cells.append(f"{(s.amp/TRUE_AMP).median():21.3f}")
            else:
                cells.append(f"{s.amp.median():11.5f} ({(s.amp/s.noise_sigma).median():5.2f}s)")
        print(f"{shape:>7s} " + " ".join(cells))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=15)
    ap.add_argument("--n-jobs", type=int, default=30)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(HERE), "outputs",
                                                  "amplitude_bench.parquet"))
    a = ap.parse_args()
    objs = sample(BANK, a.per_class, 3)
    print(f"{len(objs)} host curves x {len(SHAPES)} shapes x {len(DUTIES)} duties "
          f"x {len(ESTIMATORS)} estimators", flush=True)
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
