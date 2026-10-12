"""GPU fold statistics must equal the CPU ones.

    python -m final_pipeline.tests.test_gpu_pdm

`gpu_pdm.measure` replaces `calibrate.best_ratio` and
`calibrate.theta_refined_like` in calibration and resynthesis.  The recovery
flag and the adopted knobs depend on an argmin, so "close" is not enough: the
trial period the GPU picks must be the CPU's, on every curve.  Skips without a
GPU.
"""
from __future__ import annotations

import numpy as np

from final_pipeline import calibrate as C, paint as PA

FAILED = []


def check(name, cond, msg=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {name}   {msg}")
    if not cond:
        FAILED.append(name)


def batch(n=120, seed=4):
    """Short and long periods, sinusoids and narrow eclipses, red noise, gaps,
    a flat curve and a too-short window -- every branch of the kernel."""
    rng = np.random.default_rng(seed)
    base = np.arange(0, 27, 2 / 1440.)
    base = base[(base % 13.7) < 12.7]
    grid = np.arange(200) / 200
    ts, ms, Ps = [], [], []
    for k in range(n):
        P = 10 ** rng.uniform(np.log10(0.03), np.log10(15))
        t = base[rng.random(base.size) > 0.1]
        e = np.full(t.size, 2e-3)
        shape = (np.where(np.abs(grid - 0.5) < 0.02, -1.0, 0.0) if k % 3 == 0
                 else np.sin(2 * np.pi * grid))
        kn = C.knobs_for("clean", 0.4, 0.4, 0.02, 0.1, True, 0.01, beat=0.7,
                         red_tau_frac=0.02, amod_kind="gain")
        m = PA.paint(rng, shape, grid, P, 10 ** rng.uniform(-3, -1), 0.0, t,
                     e, 1e-3, "clean", kn)
        ts.append(t)
        ms.append(m)
        Ps.append(P)
    ts.append(base.copy())
    ms.append(np.zeros(base.size))                 # no variance: nan on both
    Ps.append(1.0)
    ts.append(base[:40].copy())                    # window << period
    ms.append(np.random.default_rng(1).normal(0, 1e-3, 40))
    Ps.append(20.0)
    return ts, ms, Ps


def main():
    try:
        import torch
        if not torch.cuda.is_available():
            print("SKIP (no GPU)")
            return 0
    except ImportError:
        print("SKIP (no torch)")
        return 0
    from final_pipeline import gpu_pdm as G
    print("GPU fold statistics against the CPU")
    ts, ms, Ps = batch()
    r, s = G.measure(ts, ms, Ps)
    cr = np.array([C.best_ratio(t, m, P) for t, m, P in zip(ts, ms, Ps)])
    cs = np.array([C.theta_refined_like(t, m, P) for t, m, P in zip(ts, ms, Ps)])
    same = (r == cr) | (np.isnan(r) & np.isnan(cr))
    check("P_hat / P identical on every curve", bool(same.all()),
          f"{int(same.sum())}/{same.size}")
    fin = np.isfinite(cs)
    check("nan exactly where the CPU is nan",
          bool((np.isfinite(s) == fin).all()))
    rel = float(np.max(np.abs(s[fin] / cs[fin] - 1)))
    check("theta_snap to rounding", rel < 1e-12, f"max rel {rel:.1e}")
    r1, s1 = G.measure(ts, ms, Ps, devs=[0])
    check("one device and all devices agree bit for bit",
          bool(((r1 == r) | np.isnan(r)).all() and ((s1 == s) | np.isnan(s)).all()))
    r2, s2 = G.measure(ts, ms, Ps)
    check("repeat runs are bit-identical (fixed-point histogram)",
          bool(((r2 == r) | np.isnan(r)).all() and ((s2 == s) | np.isnan(s)).all()))
    print(f"\n{'ALL PASS' if not FAILED else 'FAILED: ' + ', '.join(FAILED)}")
    return 1 if FAILED else 0


if __name__ == "__main__":
    raise SystemExit(main())
