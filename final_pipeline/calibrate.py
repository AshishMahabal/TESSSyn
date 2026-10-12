"""S5 calibration — choosing the per-class generator knobs.

Two blanks remain in the char table, `drift_amp` and `red_frac`.  They decide how
much cycle-to-cycle mess and how much correlated noise a synthetic curve of class
`c` carries.  The spec (`ztf_procedure.tex` sec. Calibration) sweeps one knob,
`eta = drift_amp`, against one target, `theta`, and turns red noise down only as
an escape hatch for classes that overshoot at `eta = 0`.

Four things are done differently here, each because the frozen run left visible
evidence of a problem.

1.  **The ruler is the pipeline's own.**  The frozen calibration measured
    synthetic theta with a private 10-bin, single-origin PDM while the class
    targets in the char table are measured with `pdm.theta` at `n_b = 15` with
    bin origins averaged, and as the *minimum over the 81-point snap grid*
    (`theta_refined`).  Those are different statistics -- on this cohort the
    targets differ by up to 2x (EW 0.075 here against 0.149 in the spec table) --
    so a synthetic curve was being matched to a target measured with a different
    instrument.  Here both sides use `pdm.local_refine`, the identical operator.

2.  **Two targets, not one.**  S4 established that painted white noise sits
    30-65% below the real residual scatter for *every* class, so a sweep that
    matches theta alone will close that gap with whichever knob it is given --
    converting missing photometric scatter into fake amplitude modulation.  The
    scatter budget is therefore a target in its own right: the synthetic curve's
    `real_sigma` relative to its own amplitude must match the real class's.  Both
    sides are measured with `templates.real_sigma`, again the identical operator.

3.  **The knobs are searched jointly, not in sequence.**  `eta` and `red_frac`
    both move both targets, so calibrating one and then the other has no fixed
    point.  A 3-D grid over `(eta, red_frac, phase_drift)` is scored on a single
    loss and the whole surface is reported.

4.  **Phase drift is on the grid, bounded by the recovery bar.**  The frozen run
    froze it at a route default because it moves the apparent period.  But that
    is exactly what the recovery bar tests, so it is self-policing -- and for a
    spotted rotator, differential rotation genuinely does move the phase.  The
    measured label drift is reported per class beside the pass/fail so it is
    visible rather than merely bounded.

5.  **Outliers are off while the targets are measured.**  `theta_med` was
    measured on real photometry *after* hygiene, so its outliers are gone.
    Painting `outlier_frac` 4-8 sigma spikes and then measuring theta without
    cleaning compares a pre-hygiene synthetic curve against a post-hygiene real
    one.  Measured cost of the mismatch: theta inflated 1.21x on RRcd
    (`outlier_frac` 0.075), 1.09x on RRab and HADS, 1.07x on EW, 1.01x on ROT --
    against class targets as small as 0.023, so it is not negligible where it
    bites.  `outlier_frac` is calibrated separately from real data and is
    unaffected; it is simply not part of the theta measurement.

6.  **The donor is matched in noise, not drawn blind.**  A synthetic curve pairs
    a class amplitude with a uniformly drawn donor, so its noise-to-amplitude
    ratio is whatever the accident of the draw gives.  On this cohort that is
    badly wrong for the tight classes: at zero modulation and zero red noise,
    synthetic DSCT already sits at 1.94x the real scatter budget and EW at
    1.47x, so theta *overshoots* before a single knob is turned and no knob can
    bring it down -- every mechanism in the generator adds mess.  The fix is to
    draw the donor whose white noise puts the curve at a noise-to-amplitude
    ratio sampled from the class's own real distribution.  `--donor-match none`
    restores the blind draw.

The recovery bar itself is unchanged from the spec, because it is the one part
that is clearly right: a synthetic class must not be *easier or harder* to
period-find than the real one, judged harmonic-aware.
"""
from __future__ import annotations

import numpy as np

import pandas as pd

from . import paint as PA
from . import pdm, templates
from .config import OUTPUT_ROOT

import os as _os
P_CAP = float(_os.environ.get("FP_P_CAP", 27.0))          # TESS default; ZTF pipeline overrides via env
REC_TOL = 0.10
HARMONICS = (1.0 / 3.0, 0.5, 1.0, 2.0, 3.0)
TRIAL_LO, TRIAL_HI = 0.4, 2.5
TRIAL_OVERSAMPLE = 4.0              # frequency samples per 1/T resolution element
TRIAL_MAX = int(_os.environ.get("FP_TRIAL_MAX", 20000))   # safety cap on the grid size; ZTF raises it (T ~ 2200 d)
DONOR_MIN_PTS = 100
ECLIPSERS = ("EW", "EB", "EA")

# How the amplitude envelope acts, per class.  This is FIXED by morphology, not
# searched: letting the grid choose would let it pick the physically wrong
# mechanism again whenever that mechanism happens to fit the two summary
# statistics, which is exactly how the eclipse-depth wander survived.
#
# Pulsators keep "gain" -- Blazhko modulation and mode beating really do scale
# the whole light curve.  Spotted rotators keep it too: their amplitude IS the
# spot coverage, and it varies.  Eclipsers take "additive": eclipse depth is set
# by the geometry of the orbit, and what varies out of eclipse is spots on the
# components, ellipsoidal distortion and reflection.  See paint.AMOD_KINDS.
MIN_DEPTH_SNR = 2.0          # amp_range / (2 sigma_real)
TEMPLATE_GATES = ("depth", "qc", "none")


def template_pool(gate="depth"):
    """The paintable shapes, and why each predicate is there.

    This lives in the shared module on purpose.  s5_calibrate gated on
    `qc_pass` while s5_resynth gated on depth-over-noise, so the knobs were
    fitted painting one set of shapes and the product painted another -- the
    pools overlap at Jaccard 0.52 for DSCT, 0.64 for EA, 0.75 for ROT.  That is
    the same defect as calibrating with matched donors and shipping uniform
    ones, and the only durable fix is that there is exactly one predicate.
    """
    if gate not in TEMPLATE_GATES:
        raise ValueError(f"gate must be one of {TEMPLATE_GATES}, got {gate!r}")
    ts = pd.read_parquet(OUTPUT_ROOT / "templates_summary.parquet")
    s1 = pd.read_parquet(OUTPUT_ROOT / "s1_refine.parquet").set_index("sample_id")
    hold = set(pd.read_parquet(OUTPUT_ROOT / "holdout.parquet").sample_id)
    ts["ptype"] = s1.periodicity_type.reindex(ts.sample_id).values
    ts["alias"] = s1.alias_suggest.reindex(ts.sample_id).fillna("none").values
    ts["depth_snr"] = ts.amp_range / (2.0 * ts.sigma_real.replace(0, np.nan))
    keep = ((ts.cls != "UV")
            & ~ts.sample_id.isin(hold)
            & ts.ptype.isin(list(PA.ROUTE_MAP))          # partial excluded
            & ((ts.alias == "none")
               | (ts.cls.isin(ECLIPSERS) & (ts.alias == "half"))))
    if gate == "depth":
        keep &= (ts.depth_snr >= MIN_DEPTH_SNR)
    elif gate == "qc":
        keep &= ts.qc_pass.astype(bool)
    return ts, keep


def template_mask_for(sample_ids, gate="depth"):
    """`template_pool` as a boolean array aligned to `sample_ids`."""
    ts, keep = template_pool(gate)
    m = dict(zip(ts.sample_id.values, keep.values))
    return np.array([bool(m.get(s_, False)) for s_ in sample_ids])


def amod_kind_for(cls):
    return "additive" if cls in ECLIPSERS else "gain"


def outlier_draw(samples, n, rng, fallback=0.005):
    """Per-curve glitch rates, drawn from the class's own measured sample.

    Not the class mean: see `stages.s2_characterize.outlier_rates`.  76.6% of
    real HADS have no glitches at all, so 76.6% of synthetic HADS must have none
    either -- injecting the mean into every curve is a different population.
    """
    if samples is None or not len(samples):
        return np.full(int(n), float(fallback))
    v = np.asarray(samples, float)
    v = v[np.isfinite(v)]
    if not v.size:
        return np.full(int(n), float(fallback))
    return v[rng.integers(0, v.size, int(n))]

# ── the search grid ─────────────────────────────────────────────────────────
# eta runs past the spec's 0.80: DSCT and YSO both *selected* 0.80 in the frozen
# run, i.e. they were stopped by the end of the grid and not by the recovery
# bar, and the spec reports them as recovery-limited misses.
ETA_GRID = (0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.45, 0.60, 0.80, 1.00, 1.30)
# red runs both below the route defaults (0.10-0.12, the spec's overshoot
# escape) and well above them, which is where the S4 scatter deficit lives.
RED_GRID = (0.0, 0.02, 0.05, 0.10, 0.15, 0.25, 0.40, 0.60, 0.85)
# drift MUST be able to reach zero.  The frozen route defaults start at 0.01,
# and 1% of a cycle of phase wander is not a small perturbation for a sharp,
# short-period fold: on EW it alone raises the residual scatter to 3.7x the
# injected white noise, so a class needing a tight fold could not obtain one.
DRIFT_GRID = (0.0, 0.01, 0.03, 0.06, 0.12, 0.20)
# The pulsator beat was hard-coded at r2 in [0.45, 0.95] with 2-3 extra modes and
# tuned against recovery alone.  It is by far the largest single contributor to a
# DSCT's scatter -- switching it off drops the scatter ratio from 0.99 to 0.28 --
# so leaving it fixed while calibrating theta is calibrating around a constant
# that dominates the answer.  It becomes a knob, on the classes that use it.
BEAT_GRID = (0.0, 0.35, 0.70, 1.0)

# The red-noise CORRELATION TIME, as a fraction of the observing baseline.
#
# The frozen generator has no such knob: `ar1_red` is always run at
# `tau = 0.15 T` ~ 3.8 d, whatever the star.  That is an instrument timescale --
# TESS scattered light and momentum dumps -- being used as the model for the
# star's own variability, and for a short-period object it is the worst possible
# choice: a GCAS at the class median P = 0.32 d gets a wander coherent over
# twelve cycles, which displaces whole blocks of the fold and is exactly what a
# period search cannot survive.  Real Be-star and YSO red noise is not a 3.8-day
# systematic; the stochastic low-frequency variability of hot stars and the
# granulation of cool ones both live on hours.
#
# Measured on 400 curves per class, at FIXED red amplitude, shortening tau buys
# recovery at constant scatter -- YSO at red = 0.60 goes from (scatter 1.01,
# recovery 0.748, below the bar) at tau = 0.15 to (1.08, 0.878) at tau = 0.003,
# and GCAS from (1.02, 0.732) to (1.08, 0.790).  Both classes were reported
# "recovery-bound" against the scatter floor, and neither is once the noise is
# allowed a timescale of its own.  These are the only two classes the global
# calibration left below the floor.
#
# Floored at 0.003: `ar1_red`'s exact fast path holds to tau/T = 0.002, and at
# 0.003 the process still has lag-1 autocorrelation 0.98 on a 2-minute cadence,
# so the short end of this grid is genuinely red noise and not white noise in
# disguise.
TAU_GRID = (0.003, 0.008, 0.02, 0.05, 0.15)

# Per-curve heterogeneity of the mechanism knobs.
#
# Every knob above is a CLASS CONSTANT, so every synthetic member of a class is
# equally difficult.  Real classes are not: measured with the same ruler on both
# sides, the synthetic theta_refined IQR is 8% of the real one for Cepheids, 19%
# for HADS, and under 70% for six more classes.  Real Cepheids run theta 0.024
# to 0.204 across the quartiles; ours all sat in 0.030-0.044.  A model trained
# on that never meets the hard quarter of the population it is deployed on, and
# the calibration cannot see the problem because it scores medians.
#
# This is NOT the donor library's doing -- the realised noise-to-amplitude IQR
# is 0.88-1.10x real for every class, so the observing windows already carry the
# right spread.  What is missing is diversity in the MECHANISMS.
#
# Nor is it label error.  Splitting the real high-theta quartile against the
# low: for EB, EA, EW, YSO, ROT, GCAS and DSCT it is 4.7-35.9x the
# noise-to-amplitude, and for Cepheids and RRab it is drift (0.001 -> 0.385
# excess theta for Cepheids) at UNCHANGED noise.  A harmonic of the labelled
# period folds better for only 0-16% of that quartile in most classes.  The
# spread is overwhelmingly real per-object diversity, so reproducing it does not
# mean manufacturing mislabelled curves.
#
# `het` is the width of a unit-median log-normal multiplier applied per curve to
# (amod, red_frac, phase_drift) together -- one draw, because "this is a
# difficult object" is one property.  It is independent of the donor draw, which
# is why it can widen Cepheids (whose hard quarter is quieter than its easy one)
# rather than only making noisy curves noisier.  Measured on 400 curves: HADS
# reaches median 1.08x and IQR 1.33x at recovery 1.00, Cepheids IQR 0.92x.
HET_GRID = (0.0, 0.4, 0.8, 1.2, 1.6, 2.0)


def het_multiplier(het, k, seed=99):
    """Per-curve knob multiplier: unit-median log-normal, common across cells.

    Seeded on the CURVE index alone, never on the cell, so two knob settings are
    compared on the same population of curves -- the same reason the paint rng
    is seeded on `k`.
    """
    if not (het > 0):
        return 1.0
    return float(np.exp(het * np.random.default_rng([seed, int(k)]).normal()))
RED_TAU_DEFAULT = 0.15   # the frozen value, and the default for a 1-D sweep


def harm_recovered(ratio, tol=REC_TOL):
    """Is `P_hat / P_true` within `tol` of 1 or a simple harmonic?"""
    if not np.isfinite(ratio):
        return False
    return any(abs(ratio - h) / h < tol for h in HARMONICS)


def recovery_grid(P, T, lo=TRIAL_LO, hi=TRIAL_HI,
                  oversample=TRIAL_OVERSAMPLE, cap=TRIAL_MAX):
    """Trial periods for the recovery search, resolved in FREQUENCY.

    The spec searches "a logarithmic grid of 400 trial periods on [0.4P, 2.5P]".
    That is a fixed *relative* period step of ln(6.25)/399 = 4.6e-3 whatever the
    period is, while the step a fold can actually tolerate is set by the number
    of cycles in the window: a period error of dP/P smears the fold by
    (T/P)(dP/P) cycles, so the grid must satisfy dP/P < ~0.1 P/T.

    For a 27 d window that is 1.9e-2 at P = 5 d -- the 400-point grid is four
    times finer than needed -- but 6.3e-4 at P = 0.17 d, where the 400-point
    grid is **seven times too coarse to see the minimum at all**.  Measured on
    real EW: the grid's argmin lands at 1.5015 P with theta = 0.209 while the
    true minimum at 0.5 P has theta = 0.028, an order of magnitude deeper, simply
    because no grid point falls near enough to 0.5 P to stay in phase across
    155 cycles.  The consequence is not a small bias: it drives the real
    harmonic-aware recovery rate for EW to 0.24, and that number is the *bar*
    the synthetic class has to clear, so an under-resolved search silently
    disables the safety check for exactly the classes that need it most.

    Uniform in frequency with `oversample` samples per 1/T is the standard
    construction and costs nothing at long period, where the grid shrinks.
    """
    if not (np.isfinite(P) and P > 0 and np.isfinite(T) and T > 0):
        return np.zeros(0)
    f_lo, f_hi = 1.0 / (hi * P), 1.0 / (lo * P)
    df = 1.0 / (oversample * T)
    n = int(min(cap, max(16, np.ceil((f_hi - f_lo) / df) + 1)))
    return 1.0 / np.linspace(f_lo, f_hi, n)


def best_ratio(t, m, P, oversample=TRIAL_OVERSAMPLE):
    """`argmin_theta` over the resolved trial grid, as `P_hat / P`."""
    if not (np.isfinite(P) and P > 0) or m.var() <= 0:
        return np.nan
    grid = recovery_grid(P, float(t[-1] - t[0]), oversample=oversample)
    if grid.size == 0:
        return np.nan
    th = pdm.theta_grid(t, m, grid, var_tot=float(m.var()),
                        m_centred=m - m.mean())
    if not np.isfinite(th).any():
        return np.nan
    return float(grid[int(np.nanargmin(th))] / P)


def theta_refined_like(t, m, P):
    """Synthetic theta measured exactly as `theta_refined` was on real data.

    `theta_refined` is the minimum of `pdm.theta` over the 81-point local snap
    grid around the catalogue period, not `theta` at the period itself.  Using
    `theta(P)` here would compare a non-minimised synthetic number against a
    minimised real one and would read low by the depth of the snap.
    """
    T = float(t[-1] - t[0])
    if not (np.isfinite(P) and P > 0 and T > 0) or m.var() <= 0:
        return np.nan
    return float(pdm.local_refine(t, m, P, T, var_tot=float(m.var()),
                                  m_centred=m - m.mean())[0])


def scatter_ratio(t, m, P, amp):
    """`real_sigma / (0.5 A)`: residual scatter about the fold, in amplitude units.

    Dimensionless because `red_frac` is itself defined as a fraction of the half
    amplitude, and because the real target has to survive a different amplitude
    draw.  `templates.real_sigma` is the same estimator S3 ran on real curves.
    """
    if not (np.isfinite(P) and P > 0 and np.isfinite(amp) and amp > 0):
        return np.nan
    ph = np.mod(t, P) / P
    return float(templates.real_sigma(ph, m) / (0.5 * amp))


def route_of(ptype, is_partial):
    return "partial" if is_partial else PA.ROUTE_MAP[ptype]


def knobs_for(route, eta, red, drift, asym_s, two_freq, outlier_frac, **extra):
    d = dict(PA.ROUTE_DEFAULTS[route])
    d.update(amod=float(eta), red_frac=float(red), phase_drift=float(drift),
             asym_s=float(asym_s), two_freq=bool(two_freq),
             outlier_frac=float(outlier_frac))
    d.update(extra)
    return d


# ── per-class draw, matching resynthesis ────────────────────────────────────
def amp_bounds(s1, classes, mask=None, q=(0.5, 99.5)):
    """Per-class amplitude range the real population actually occupies.

    The A|P draw is log-normal with the class's fitted scatter, and a Gaussian in
    log has no upper bound while a class of star does.  For the wide-scatter
    classes that is not a tail detail: 8.3% of drawn EW amplitudes exceed the
    LARGEST amplitude any real EW in the cohort has (p90 1.58 mag against a real
    0.65), and a 1.6 mag contact binary is not a contact binary.  Period is
    already clipped to the class's own support; amplitude was not.
    """
    df = s1 if mask is None else s1[mask]
    df = df[df.amplitude > 0]
    out = {}
    for c in classes:
        v = df.amplitude[df.cls == c].values
        out[c] = (float(np.percentile(v, q[0])),
                  float(np.percentile(v, q[1]))) if v.size >= 20 else (1e-3, 5.0)
    return out


LOGP_PAD = 0.20           # dex beyond the class p10 / p90
PARTIAL_LO_DAYS = (3.0, 20.0)


def logP_support(row):
    """The period support of a class: p10 - 0.2 to p90 + 0.2 dex, within a sector."""
    lo = float(row.logP_p10) - LOGP_PAD
    hi = min(float(row.logP_p90) + LOGP_PAD, np.log10(P_CAP))
    return (lo, hi) if hi > lo else (lo, lo + 0.1)


def draw_logP(logP_samples, bw, lo, hi, n, rng, tries=40):
    """log10 P from the class KDE truncated to `[lo, hi]` by RESAMPLING.

    One definition for calibration and product.  Clipping instead puts every
    rejected draw on the boundary exactly: 0-13% of a class (YSO 13%, EB 10%)
    lands on one of two period values, and the calibration measured its knobs on
    that population while the product shipped the truncated one.  `bw` is the
    factor S2 stored, so the kernel is `bw * logP.std()` (`char.sample_period`).
    """
    from . import char
    x = None if logP_samples is None else np.asarray(logP_samples, float)
    if x is None or not x.size:
        return rng.uniform(lo, hi, n)
    prior = char.PeriodPrior(x, float(bw), lo, 0.5 * (lo + hi), hi, x.size,
                             "kde" if x.size >= char.MIN_KDE else "uniform")
    out = np.empty(n)
    todo = np.arange(n)
    for _ in range(tries):
        v = char.sample_period(prior, todo.size, rng)
        ok = (v >= lo) & (v <= hi)
        out[todo[ok]] = v[ok]
        todo = todo[~ok]
        if not todo.size:
            return out
    # the tail that never landed: uniform inside the support, never on its edge
    out[todo] = rng.uniform(lo, hi, todo.size)
    return out


def draw_amp(P, slope, intercept, scatter, lo, hi, rng, tries=60):
    """Amplitude from the class A|P relation, truncated to `[lo, hi]` by
    RESAMPLING, as `draw_logP` truncates the period.

    One definition for calibration and product.  Clipping put every rejected
    draw on the bound: 15.3% of EW, 7.4% of RR Lyrae ab and 5.0% of EA shared
    one amplitude, a point mass no real class has.  Each rejected curve redraws
    its own residual at its own period, so the A|P relation is kept.
    """
    P = np.asarray(P, float)
    mu = slope * np.log10(P) + intercept
    sd = max(float(scatter), 1e-3)
    out = np.empty(P.size)
    todo = np.arange(P.size)
    for _ in range(tries):
        a = 10.0 ** (mu[todo] + rng.normal(0.0, sd, todo.size))
        ok = (a >= lo) & (a <= hi)
        out[todo[ok]] = a[ok]
        todo = todo[~ok]
        if not todo.size:
            return out
    # a period whose A|P mean lies far outside the support: log-uniform inside
    out[todo] = 10.0 ** rng.uniform(np.log10(lo), np.log10(hi), todo.size)
    return out


def partial_logP(row, n, rng):
    """A long period for a window covering few cycles: U[log max(P50, 3 d), log 27 d],
    the lower end capped at 20 d."""
    plo = min(max(float(row.logP_p50), np.log10(PARTIAL_LO_DAYS[0])),
              np.log10(PARTIAL_LO_DAYS[1]))
    return rng.uniform(plo, np.log10(P_CAP), n)


def sample_class(c, row, logP_samples, bw, ap, pool, ptype, rng, n,
                 amp_clip=None):
    """Draw `n` synthetic specifications for class `c`.

    Identical in structure to the frozen `_sample_jobs`: template index, route,
    period from the class KDE (clipped to the class's own prior support and to
    one sector, truncated by resampling), amplitude from the class A|P relation plus its scatter, and a
    per-curve asymmetry.  The partial route substitutes a long-period draw, which
    is how partial coverage is manufactured.
    """
    ti = rng.choice(pool, n, replace=True)
    is_partial = rng.random(n) < float(row.partial_frac)
    routes = np.array([route_of(ptype[i], p) for i, p in zip(ti, is_partial)])

    lo, hi = logP_support(row)
    logP = draw_logP(logP_samples, bw, lo, hi, n, rng)
    logP = np.where(is_partial, partial_logP(row, n, rng), logP)
    P = np.clip(10.0 ** logP, 0.02, P_CAP)

    slope, intercept, scatter = ap
    lo_a, hi_a = amp_clip if amp_clip is not None else (1e-3, 5.0)
    amp = draw_amp(P, slope, intercept, scatter, lo_a, hi_a, rng)
    s = np.clip(rng.normal(0, max(float(row.asym_med), 1e-3), n), -0.4, 0.4)
    return ti, P, amp, routes, s


# ── donor matching ──────────────────────────────────────────────────────────
def donor_white(median_magerr, sigma_excess):
    """The white noise a donor contributes: `sqrt(magerr^2 + sigma_excess^2)`."""
    sx = np.nan_to_num(np.asarray(sigma_excess, float))
    return np.sqrt(np.asarray(median_magerr, float) ** 2 + sx ** 2)


def real_noise_ratio(dsum, s1, classes):
    """Per class, the real distribution of `donor_white / (0.5 A)`.

    Each real object is its own donor, so this is the noise-to-amplitude ratio
    the survey actually produces for that class.  It is what the synthetic draw
    has to reproduce, and it is measured on exactly the columns S4 wrote.
    """
    amp = s1[["sample_id", "amplitude"]].rename(columns={"amplitude": "amp_s1"})
    m = dsum.merge(amp, on="sample_id")
    m = m[(m.amp_s1 > 0)]
    w = donor_white(m.median_magerr.values, m.sigma_excess.values) / (0.5 * m.amp_s1.values)
    m = m.assign(w=w)
    m = m[np.isfinite(m.w) & (m.w > 0)]
    return {c: np.sort(m.w[m.cls == c].values) for c in classes}


def match_donor(white_sorted, order, target, rng, k=25):
    """Index of a donor whose white noise is near `target`, one per element.

    The `k` nearest candidates are offered and one is chosen at random, so the
    matching does not collapse the donor pool onto a handful of windows.
    """
    pos = np.searchsorted(white_sorted, target)
    lo = np.clip(pos - k // 2, 0, max(len(white_sorted) - k, 0))
    off = rng.integers(0, min(k, len(white_sorted)), size=len(target))
    return order[np.clip(lo + off, 0, len(white_sorted) - 1)]


# ── two-stage search over the knob grids ────────────────────────────────────
# The resolved recovery search costs 5-10x the spec's under-resolved one on the
# short-period classes, so the full outer product is no longer free.  A coarse
# pass over every second grid value, followed by a fine pass over the immediate
# neighbourhood of the winner, visits ~120-260 cells instead of 600-2400 and
# lands on exactly the same fine-grid resolution.
def coarse(grid, stride=2):
    out = list(grid[::stride])
    if grid[-1] not in out:
        out.append(grid[-1])
    return tuple(out)


def neighbourhood(grid, value, radius=1):
    i = int(np.argmin(np.abs(np.asarray(grid, float) - float(value))))
    return tuple(grid[max(0, i - radius): i + radius + 1])


def cell_grid(etas, reds, drifts, beats=(1.0,), taus=(RED_TAU_DEFAULT,),
              hets=(0.0,)):
    return [(e, r, d, b, u, h) for e in etas for r in reds for d in drifts
            for b in beats for u in taus for h in hets]
