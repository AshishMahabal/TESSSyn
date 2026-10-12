"""S2 characterization: the per-class description synthesis draws from.

`ztf_procedure.tex` §Characterization.  One row per class, eleven rows (UV is
dropped), and every number in it is measured on the real cohort rather than
taken from the catalogue.  Downstream, S5 samples a period from the class KDE,
an amplitude from the class A|P relation, a partial-coverage flag from the class
rate, and a glitch rate from the class outlier rate; S4 calibration then tunes
drift and red noise until synthetic theta matches the class theta target.

Everything here is a *description*, not a filter.  Nothing in this module
removes an object from the pipeline; the population rules below only decide
which objects are allowed to inform a prior.

Three deliberate departures from the spec, each measured
-------------------------------------------------------
1.  **The detection gate is `snr_amp >= 3`, not `snr_raw >= 3`.**  Both mean
    "the amplitude is not consistent with noise", but they divide by different
    noises: `snr_raw = A / sigma_single-point` and `snr_amp = A / SE`, the
    standard error of the binned amplitude.  Over a 16,000-cadence sector these
    are not close.  The spec's gate drops 16,653 objects whose median `snr_amp`
    is 17.2 -- amplitudes seventeen standard errors from zero, on curves of
    16,165 points -- almost all of them ROT, GCAS and DSCT.  Excluding a third
    of the rotators from the period prior because their variability is smaller
    than one exposure's error bar would misdescribe the population the
    generator is supposed to reproduce.

2.  **Amplitude is the multiscale range, not `Q95 - Q5`.**  The spec's A|P
    relation uses the same robust range as detectability.  A fixed pair of
    percentiles is the same failure mode as the fixed-width MAD clip PACE-T
    replaced: a low-duty-cycle eclipser spends under 5% of its phase in
    eclipse, so `Q95 - Q5` measures the out-of-eclipse scatter and misses the
    eclipse.  Measured here, it understates EA by **1.51x** (0.084 vs 0.161
    mag).  It errs the other way on the noisy classes, where it charges
    single-point noise as signal: 0.59x for DSCT, 0.65x for GCAS.  Both columns
    are written so the difference stays auditable.

3.  **The theta target is reported three ways.**  The spec stores
    `theta_refined`, the minimised statistic.  That is the right target *if*
    calibration measures synthetic theta the same minimised way -- consistency
    matters more than optimism for a matching target -- so it stays the primary
    column, but `theta_cross` (out-of-sample) and `theta_fine` (the routing
    statistic) are stored beside it so S4 can match whichever it computes.

One step cannot be run yet: template asymmetry (spec step 6) needs the QC-pass
S3 templates, which this pipeline has not built.  `asym_med` / `asym_iqr` are
written as NaN and `asym_blocked_on` records why, rather than being silently
omitted or back-filled from the frozen pipeline's templates -- those were fitted
on 5-sigma-MAD-clipped photometry, which erases 83.5% of eclipses outright
(PACE_TESS.md §2), so an EA asymmetry read off them would be an artifact.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np

# ── population rules (spec step 1) ──────────────────────────────────────────
import os as _os
P_CAP = float(_os.environ.get("FP_P_CAP", 27.0))   # d; no prior mass beyond one sector (TESS default; ZTF sets FP_P_CAP)
SNR_DETECT = 3.0
ECLIPSERS = frozenset({"EA", "EB", "EW"})
DROP_CLASS = frozenset({"UV"})     # flare stars are not resynthesised
PULSATORS_2FREQ = frozenset({"DSCT", "HADS"})

# ── estimator constants ─────────────────────────────────────────────────────
KDE_BW_WIDEN = 1.3                 # widen Scott's rule so draws can leave the pile-up
MIN_KDE = 8                        # below this a class gets a uniform fallback
AMOD_KIND_UNSET = "unset"          # filled by S5; see calibrate.amod_kind_for
OUTLIER_WIN = 7                    # cadences in the local median (spec step 7)
OUTLIER_NSIGMA = 5.0
N_OUTLIER_SAMPLE = 200


def prior_mask(df, snr_column="snr_amp"):
    """Spec step 1: the objects allowed to inform the priors.

    Foldable, detected, with a refined period inside one sector, and not
    aliased -- except that an eclipsing class may keep a `half` suggestion,
    because a half-period fold of an eclipsing binary is the correct
    double-humped morphology rather than a mislabelled period.  A `double`
    suggestion is still dropped: that one really is a doubled period.
    """
    cls = df["cls"]
    alias = df["alias_suggest"]
    ok_alias = (alias == "none") | (cls.isin(ECLIPSERS) & (alias == "half"))
    return (df["foldable"].astype(bool)
            & ~cls.isin(DROP_CLASS)
            & (df[snr_column] >= SNR_DETECT)
            & (df["P_refined"] > 0)
            & (df["P_refined"] <= P_CAP)
            & ok_alias)


# ── step 2: the log-period prior ────────────────────────────────────────────
class PeriodPrior(NamedTuple):
    """What is stored is the SAMPLE and a bandwidth, not a fitted estimator.

    The density is rebuilt at draw time.  This is the spec's instruction and it
    is also the only portable choice: a `gaussian_kde` whose bandwidth has been
    set is not picklable, and a pickled estimator would bind the artifact to one
    scipy version.
    """
    logP: np.ndarray
    bandwidth: float
    p10: float
    p50: float
    p90: float
    n: int
    kind: str                      # "kde" or "uniform"


def period_prior(P) -> PeriodPrior:
    y = np.log10(np.asarray(P, float))
    y = y[np.isfinite(y)]
    n = y.size
    if n == 0:
        nan = float("nan")
        return PeriodPrior(y, nan, nan, nan, nan, 0, "uniform")
    q10, q50, q90 = (float(np.percentile(y, q)) for q in (10, 50, 90))
    if n >= MIN_KDE and np.ptp(y) > 0:
        from scipy.stats import gaussian_kde
        bw = float(gaussian_kde(y).factor * KDE_BW_WIDEN)
        return PeriodPrior(y, bw, q10, q50, q90, n, "kde")
    return PeriodPrior(y, float("nan"), q10, q50, q90, n, "uniform")


def sample_period(prior: PeriodPrior, size, rng) -> np.ndarray:
    """Draw log10 P from a stored prior.  S5's entry point, and the reason the
    sample is stored rather than the estimator."""
    if prior.n == 0:
        raise ValueError("empty prior")
    if prior.kind == "kde":
        i = rng.integers(0, prior.n, size)
        return prior.logP[i] + rng.normal(0, prior.bandwidth * prior.logP.std(), size)
    lo, hi = prior.logP.min(), prior.logP.max()
    return rng.uniform(lo, hi, size) if hi > lo else np.full(size, lo)


# ── step 3: amplitude on period ─────────────────────────────────────────────
class APRelation(NamedTuple):
    slope: float
    intercept: float
    scatter: float
    logP_lo: float
    logP_hi: float
    n: int


def ap_relation(P, A) -> APRelation:
    """`log10 A = s log10 P + c`, with the intercept anchored at the medians.

    The least-squares intercept is deliberately not used.  On a class with large
    residual scatter it is pulled away from the centre of the data and
    under-predicts the median amplitude by up to a factor of three; anchoring
    through `median(a) - s * median(y)` guarantees the synthetic amplitude
    median matches the real one while the least-squares slope still carries the
    physical trend.
    """
    y = np.log10(np.asarray(P, float))
    a = np.log10(np.clip(np.asarray(A, float), 1e-4, None))
    ok = np.isfinite(y) & np.isfinite(a)
    y, a = y[ok], a[ok]
    n = y.size
    if n == 0:
        return APRelation(0.0, -1.0, 0.3, -2.0, np.log10(P_CAP), 0)
    if n < MIN_KDE or np.ptp(y) <= 0:
        return APRelation(0.0, float(np.median(a)),
                          float(np.std(a)) if n > 1 else 0.3,
                          float(y.min()), float(y.max()), n)
    slope = float(np.polyfit(y, a, 1)[0])
    intercept = float(np.median(a) - slope * np.median(y))
    scatter = float(np.std(a - (slope * y + intercept)))
    return APRelation(slope, intercept, scatter, float(y.min()), float(y.max()), n)


# ── step 7: the instrumental outlier rate ───────────────────────────────────
def outlier_frac(t, m, win=OUTLIER_WIN, nsigma=OUTLIER_NSIGMA):
    """Fraction of cadences that jump from their LOCAL median.

    Local is the point: an eclipse is a run of consecutive cadences and moves
    its own local median with it, so it does not register, while a single-cadence
    glitch does.  Eclipsers are therefore not charged for their eclipses -- the
    same reasoning PACE-T's W1 witness rests on, applied to counting rather than
    to removing.

    Measured on S0-cleaned photometry, deliberately BEFORE outlier rejection.
    The number wanted is the rate of glitches a real curve arrives with, because
    S5 injects that rate into synthetic curves which are then cleaned by the same
    hygiene.  Measuring it after PACE-T would give the rate that survives
    cleaning, and synthesis would under-inject by exactly the amount the cleaning
    is good.
    """
    from scipy.ndimage import median_filter
    m = np.asarray(m, float)
    if m.size < 50:
        return np.nan
    resid = m - median_filter(m, size=win, mode="nearest")
    mad = 1.4826 * np.median(np.abs(resid - np.median(resid)))
    if not (mad > 0):
        return 0.0
    return float(np.mean(np.abs(resid) > nsigma * mad))


# ── step 6: template asymmetry ──────────────────────────────────────────────
def template_skew(tmpl, grid):
    """`|phi_half - 0.5|`: how lopsided a folded shape is about its peak.

    Provided and tested now so S3 can call it the day templates exist; the stage
    writes NaN until then rather than borrowing the frozen pipeline's templates,
    which were fitted on clipped photometry.
    """
    T = np.asarray(tmpl, float)
    w = T - T.min()
    s = w.sum()
    if not (s > 0):
        return np.nan
    w = w / s
    cdf = np.cumsum(np.roll(w, -int(np.argmax(T))))
    i = int(np.searchsorted(cdf, 0.5))
    if i >= grid.size:
        return np.nan
    return float(abs(grid[i] - 0.5))
