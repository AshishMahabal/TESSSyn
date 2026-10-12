#!/usr/bin/env python3
"""S5 paint + calibration invariants.

The regression that matters most here is `test_recovery_grid`: the spec's
400-point logarithmic trial grid cannot resolve a short period over a 27 d
window, and that single defect drove the "hard" real recovery rates the
calibration then used as its safety bar.

Run:  python final_pipeline/tests/test_calibration.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from final_pipeline import calibrate as C, paint as PA, pdm   # noqa: E402

CAD = 0.001389
FAILED: list[str] = []


def check(name, cond, msg=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"   {msg}" if msg else ""))
    if not cond:
        FAILED.append(name)


def window(P_days=27.0, cad=CAD):
    t = np.arange(0.0, P_days, cad)
    return t, np.full(t.size, 1e-3)


def sine_template(n=200, harmonic=1):
    return np.cos(2 * np.pi * harmonic * np.arange(n) / n), np.arange(n) / n


# ── 1. amplitude envelope ───────────────────────────────────────────────────
def test_envelope():
    print("1. amplitude modulation envelope")
    z = np.random.default_rng(0).normal(size=200000)
    for eta in (0.05, 0.2, 0.45, 0.8, 1.3):
        a = PA.amod_envelope(z, eta)
        check(f"eta={eta}: strictly positive", bool((a > 0).all()))
        check(f"eta={eta}: unit mean", abs(a.mean() - 1) < 0.02, f"{a.mean():.4f}")
    check("legacy form goes negative at eta=0.8",
          float(np.mean(PA.amod_envelope(z, 0.8, legacy=True) < 0)) > 0.10)
    small = PA.amod_envelope(z, 0.02)
    check("agrees with 1+eta*z to first order",
          np.std(small - (1 + 0.02 * z)) < 1e-3,
          f"rms {np.std(small - (1 + 0.02*z)):.2e}")
    check("the departure is second order in eta",
          abs(np.std(PA.amod_envelope(z, 0.04) - (1 + 0.04 * z))
              / np.std(small - (1 + 0.02 * z)) - 4.0) < 0.3)
    check("eta=0 is exactly 1", bool((PA.amod_envelope(z, 0.0) == 1).all()))


# ── 2. red noise matches the scalar recurrence ──────────────────────────────
def test_ar1():
    print("2. AR(1) red noise")
    t = np.sort(np.random.default_rng(1).uniform(0, 27, 4000))
    got = PA.ar1_red(t, np.random.default_rng(2), 0.01, 4.0)
    rng = np.random.default_rng(2)
    innov = rng.normal(size=t.size)
    want = np.empty(t.size)
    want[0] = 0.01 * innov[0]
    for i in range(1, t.size):
        rho = np.exp(-(t[i] - t[i - 1]) / 4.0)
        want[i] = rho * want[i - 1] + 0.01 * np.sqrt(1 - rho ** 2) * innov[i]
    check("vectorised == scalar recurrence",
          np.max(np.abs(got - want)) < 1e-9, f"{np.max(np.abs(got-want)):.2e}")
    check("sigma=0 gives exactly zero",
          bool((PA.ar1_red(t, np.random.default_rng(0), 0.0, 4.0) == 0).all()))
    check("marginal rms is sigma",
          abs(np.std(PA.ar1_red(t, np.random.default_rng(3), 0.01, 1.0)) / 0.01 - 1) < 0.35)


# ── 3. shape handling ───────────────────────────────────────────────────────
def test_shape():
    print("3. template interpolation and warp")
    T, grid = sine_template()
    check("wraps across phase 1", abs(PA.circ_interp(T, grid, np.array([0.999999]))[0]
                                      - PA.circ_interp(T, grid, np.array([1e-6]))[0]) < 1e-3)
    ph = np.linspace(0, 1, 1000, endpoint=False)
    for s in (-0.4, 0.0, 0.4):
        check(f"phase_warp monotonic at s={s}",
              bool(np.all(np.diff(PA.phase_warp(ph, s)) > 0)))


# ── 4. the beat is a knob ───────────────────────────────────────────────────
def test_beat():
    print("4. pulsator beat scale")
    t, _ = window()
    e = np.zeros(t.size)          # noiseless, so only the SIGNAL is compared;
    T, grid = sine_template()     # the beat loop consumes rng either way
    kn = C.knobs_for("complex", 0.0, 0.0, 0.0, 0.0, True, 0.0, beat=0.0)
    a = PA.paint(np.random.default_rng(0), T, grid, 0.1, 0.1, 0.0, t, e, 0.0,
                 "complex", kn)
    kn0 = dict(kn); kn0["two_freq"] = False
    b = PA.paint(np.random.default_rng(0), T, grid, 0.1, 0.1, 0.0, t, e, 0.0,
                 "complex", kn0)
    check("beat=0 adds nothing", np.max(np.abs(a - b)) < 1e-12,
          f"{np.max(np.abs(a-b)):.2e}")
    # Amplitude SHARING: turning the beat up moves power out of the fold at
    # roughly fixed total amplitude, and raises theta.  The frozen model added
    # the modes on top, so its total amplitude grew instead.
    P = 0.1
    tot, th = [], []
    for beat in (0.0, 0.35, 0.7, 1.0):
        k = dict(kn); k["beat"] = beat
        m = PA.paint(np.random.default_rng(1), T, grid, P, 0.1, 0.0, t, e, 0.0,
                     "complex", k)
        tot.append(float(np.std(m)))
        th.append(C.theta_refined_like(t, m, P))
    check("total amplitude is conserved as the beat grows",
          max(tot) / min(tot) < 1.25, "  ".join(f"{v:.4f}" for v in tot))
    check("theta rises monotonically with the beat",
          all(b > a for a, b in zip(th, th[1:])),
          "  ".join(f"{v:.3f}" for v in th))
    leg = []
    for beat in (0.0, 1.0):
        k = dict(kn); k["beat"] = beat
        leg.append(float(np.std(PA.paint(np.random.default_rng(1), T, grid, P,
                                         0.1, 0.0, t, e, 0.0, "complex", k,
                                         legacy=True))))
    check("the frozen model instead INFLATES the total amplitude",
          leg[1] / leg[0] > 1.3, f"{leg[1]/leg[0]:.2f}x")
    # The second modes belong to the class, not to the template's route: 96%
    # of the delta Scuti pool and 98% of HADS are "clean" templates, and a
    # route == "complex" gate left `beat` changing no calibration score.
    kc = C.knobs_for("clean", 0.0, 0.0, 0.0, 0.0, True, 0.0, beat=1.0)
    k0 = dict(kc); k0["beat"] = 0.0
    on = PA.paint(np.random.default_rng(1), T, grid, P, 0.1, 0.0, t, e, 0.0,
                  "clean", kc)
    off = PA.paint(np.random.default_rng(1), T, grid, P, 0.1, 0.0, t, e, 0.0,
                   "clean", k0)
    check("the beat acts on a clean-route curve of a two-mode class",
          C.theta_refined_like(t, on, P) > C.theta_refined_like(t, off, P) + 0.1,
          f"{C.theta_refined_like(t, off, P):.3f} -> "
          f"{C.theta_refined_like(t, on, P):.3f}")
    lg = [PA.paint(np.random.default_rng(1), T, grid, P, 0.1, 0.0, t, e, 0.0,
                   "clean", k, legacy=True) for k in (kc, k0)]
    check("legacy keeps the frozen route gate",
          np.max(np.abs(lg[0] - lg[1])) < 1e-12)


def test_period_draw():
    """Calibration and product draw log P from ONE function, truncated by
    resampling.  The calibration used to clip, which put 0-13% of a class on
    the two support edges while the product shipped the truncated draw."""
    print("4b. period draw shared with the product")
    import pandas as pd
    from final_pipeline.stages import s5_resynth as R
    x = np.random.default_rng(3).normal(0.0, 0.3, 400)
    row = pd.Series(dict(logP_p10=np.quantile(x, .1), logP_p50=np.median(x),
                         logP_p90=np.quantile(x, .9), partial_frac=0.0,
                         asym_med=0.05, ap_slope=0.0, ap_intercept=-1.0,
                         ap_scatter=0.1, outlier_frac=0.0))
    lo, hi = C.logP_support(row)
    y = C.draw_logP(x, 1.3, lo, hi, 50000, np.random.default_rng(0))
    edge = np.mean((np.abs(y - lo) < 1e-12) | (np.abs(y - hi) < 1e-12))
    check("no draw sits on the support edge", edge == 0.0, f"{edge:.2%}")
    check("every draw is inside the support",
          bool(((y >= lo) & (y <= hi)).all()))
    a = R.draw_logP("X", {"X/logP": x, "X/bw": [1.3]}, lo, hi, 1000,
                    np.random.default_rng(7))
    b = C.draw_logP(x, 1.3, lo, hi, 1000, np.random.default_rng(7))
    check("the product calls the same function", bool((a == b).all()))


def test_amp_draw():
    """Amplitude is truncated to the class support by resampling, by one
    function the calibration and the product share.  A clip put 15.3% of EW on
    a single value."""
    print("4c. amplitude draw shared with the product")
    import pandas as pd
    from final_pipeline.stages import s5_resynth as R
    rng = np.random.default_rng(0)
    P = 10 ** rng.uniform(-0.7, 0.3, 50000)
    lo, hi = 0.05, 0.6
    a = C.draw_amp(P, 0.3, -0.45, 0.35, lo, hi, np.random.default_rng(1))
    on = float(np.mean((a == lo) | (a == hi)))
    check("no draw sits on a support bound", on == 0.0, f"{on:.2%}")
    check("every draw is inside the support", bool(((a >= lo) & (a <= hi)).all()))
    r = np.corrcoef(np.log10(P), np.log10(a))[0, 1]
    free = 10 ** (0.3 * np.log10(P) - 0.45
                  + np.random.default_rng(1).normal(0, 0.35, P.size))
    r0 = np.corrcoef(np.log10(P), np.log10(free))[0, 1]
    check("the A|P relation survives the truncation", r > 0.5 * r0,
          f"r = {r:.3f} vs {r0:.3f} untruncated")
    row = pd.Series(dict(logP_p10=-0.5, logP_p50=-0.2, logP_p90=0.1,
                         partial_frac=0.0, asym_med=0.05, ap_slope=0.3,
                         ap_intercept=-0.45, ap_scatter=0.35, outlier_frac=0.0))
    ptypes = np.array(["clean_periodic"] * 4, dtype=object)
    x = np.random.default_rng(3).normal(-0.2, 0.2, 400)
    pri = {"X/logP": x, "X/bw": [1.3]}
    _, _, Pp, Ap, _, _, _ = R.draw_jobs("X", row, np.arange(4), ptypes, pri,
                                        2000, np.random.default_rng(9),
                                        amp_clip=(lo, hi))
    check("the product amplitude is inside the support and off its bounds",
          bool(((Ap > lo) & (Ap < hi)).all()))
    s = pd.Series(dict(partial_frac=0.0, asym_med=0.05, logP_p10=-0.5,
                       logP_p50=-0.2, logP_p90=0.1))
    _, Pc, Ac, _, _ = C.sample_class("X", s, x, 1.3, (0.3, -0.45, 0.35),
                                     np.arange(4), ptypes, np.random.default_rng(9),
                                     2000, amp_clip=(lo, hi))
    check("the calibration amplitude is inside the support and off its bounds",
          bool(((Ac > lo) & (Ac < hi)).all()))


# ── 5. THE regression: the trial grid must resolve the period ──────────────
def test_recovery_grid():
    print("5. recovery search grid")
    T_win = 27.0
    # The right criterion is in FREQUENCY: a trial frequency offset df smears
    # the fold by T*df cycles, so the worst-case (half-step) phase error is
    # T*df/2 and must stay well under a bin.  A relative PERIOD step is the
    # wrong yardstick, which is exactly the mistake the spec's grid encodes.
    for P in (0.05, 0.1, 0.35, 1.0, 5.0, 15.0):
        g = C.recovery_grid(P, T_win)
        phase_err = T_win * np.max(np.abs(np.diff(1.0 / g))) / 2.0
        check(f"P={P}: worst-case phase error {phase_err:.3f} cycles < 0.15",
              phase_err < 0.15, f"{g.size} points")
        spec = P * np.exp(np.linspace(np.log(0.4), np.log(2.5), 400))
        spec_err = T_win * np.max(np.abs(np.diff(1.0 / spec))) / 2.0
        if P < 0.5:
            check(f"P={P}: the spec's 400-point grid is far coarser",
                  spec_err > 2.0 * phase_err,
                  f"{spec_err:.2f} vs {phase_err:.2f} cycles")
        if P >= 5.0:
            check(f"P={P}: the resolved grid is CHEAPER than 400 points",
                  g.size < 400, f"{g.size} points")

    # end to end: a clean short-period signal must be recovered
    t, e = window()
    T, grid = sine_template()
    for P in (0.08, 0.35, 3.0):
        m = 0.05 * PA.circ_interp(T, grid, (t / P) % 1.0) \
            + np.random.default_rng(0).normal(0, 0.002, t.size)
        r_new = C.best_ratio(t, m, P)
        gs = P * np.exp(np.linspace(np.log(0.4), np.log(2.5), 400))
        th = pdm.theta_grid(t, m, gs, var_tot=float(m.var()),
                            m_centred=m - m.mean())
        r_spec = float(gs[int(np.nanargmin(th))] / P)
        check(f"P={P}: resolved grid recovers it", abs(r_new - 1) < 0.02,
              f"ratio {r_new:.4f}  (spec grid: {r_spec:.4f})")


# ── 6. harmonic rule and the measured statistics ───────────────────────────
def test_statistics():
    print("6. recovery rule and target statistics")
    for r, want in ((1.0, True), (0.5, True), (2.0, True), (1.0 / 3, True),
                    (1.05, True), (1.5, False), (0.75, False), (np.nan, False)):
        check(f"harm_recovered({r:.3f}) is {want}", C.harm_recovered(r) is want)

    t, e = window()
    T, grid = sine_template()
    rng = np.random.default_rng(0)
    P, A, sig = 2.0, 0.10, 0.004
    m = 0.5 * A * PA.circ_interp(T, grid, (t / P) % 1.0) + rng.normal(0, sig, t.size)
    q = C.scatter_ratio(t, m, P, A)
    check("scatter_ratio == sigma / (0.5 A)", abs(q / (sig / (0.5 * A)) - 1) < 0.05,
          f"{q:.4f} vs {sig/(0.5*A):.4f}")
    th = C.theta_refined_like(t, m, P)
    check("theta_refined_like == local_refine minimum",
          abs(th - pdm.local_refine(t, m, P, float(t[-1] - t[0]))[0]) < 1e-12)
    check("a tight fold gives small theta", th < 0.1, f"{th:.4f}")


# ── 7. the search grids ────────────────────────────────────────────────────
def test_grids():
    print("7. knob grids")
    check("drift can be exactly zero", 0.0 in C.DRIFT_GRID)
    check("eta can be exactly zero", 0.0 in C.ETA_GRID)
    check("red can be exactly zero", 0.0 in C.RED_GRID)
    check("beat can be exactly zero", 0.0 in C.BEAT_GRID)
    check("eta reaches past the spec's 0.80", max(C.ETA_GRID) > 0.80)
    for g in (C.ETA_GRID, C.RED_GRID, C.DRIFT_GRID, C.BEAT_GRID):
        check(f"grid sorted {g[0]}..{g[-1]}", list(g) == sorted(g))
        check(f"coarse({g[0]}..{g[-1]}) keeps both ends",
              C.coarse(g)[0] == g[0] and C.coarse(g)[-1] == g[-1])
    n = C.neighbourhood(C.ETA_GRID, 0.20)
    check("neighbourhood brackets the value", 0.20 in n and len(n) == 3, str(n))
    check("neighbourhood at an edge stays inside",
          C.neighbourhood(C.ETA_GRID, 0.0)[0] == 0.0)


def test_margin():
    """"As close above 1.00x as possible" is not a floor at 15,000 curves.

    The calibration measures on 800 curves per cell, where the bootstrap SE of
    the median theta ratio is 0.6-2.4%.  Placing the pick at 1.0004 (DSCT),
    1.0027 (EW) or 1.0052 (EA) therefore says nothing about which side of the
    floor the PRODUCT lands on -- measured on a 400/class resynthesis, DSCT came
    back at 0.997x and EW at 0.992x from exactly those picks.  The margin has to
    exceed the noise in the measurement that set it.
    """
    import pandas as pd
    from final_pipeline.stages.s5_calibrate import choose, UNDER_MARGIN
    g = pd.DataFrame(dict(
        theta=[0.99, 1.001, 1.03, 1.30], scatter=[0.99, 1.001, 1.02, 1.40],
        rec=[1.0, 1.0, 1.0, 1.0], theta_iqr=[1.0, 1.0, 1.0, 1.0],
        label_drift=[0.0] * 4))
    zero = choose(g, 1.0, 1.0, 1.0, "joint", 1.0, margin=0.0)[0]
    kept = choose(g, 1.0, 1.0, 1.0, "joint", 1.0)[0]
    check("zero margin sits on the floor", abs(zero.theta - 1.001) < 1e-9,
          f"{zero.theta:.4f}")
    check(f"the default margin ({UNDER_MARGIN:.0%}) clears it",
          kept.theta >= 1.0 + UNDER_MARGIN, f"{kept.theta:.3f}")
    check("and does not run away to the far cell", kept.theta < 1.2,
          f"{kept.theta:.3f}")


if __name__ == "__main__":
    for fn in (test_envelope, test_ar1, test_shape, test_beat, test_period_draw,
               test_amp_draw,
               test_recovery_grid, test_statistics, test_grids, test_margin):
        fn()
    print(f"\n{'ALL PASS' if not FAILED else 'FAILED: ' + ', '.join(FAILED)}")
    raise SystemExit(1 if FAILED else 0)
