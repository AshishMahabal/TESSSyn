"""S0 hygiene, steps 1-2: pointwise validity and time ordering.

This is the first operation performed on a TESS light curve after it leaves
the bank HDF5, and it is a verbatim port of the opening of the frozen
reference implementation

    generalization_tess/code/tess_repro/datasets/period_refine.py::clean_lc_tess

up to and including the stable sort:

    1. retain a point iff t, m and sigma are finite and 0 < sigma < 0.5 mag;
    2. sort the survivors by time.

The iterative 5-sigma-MAD clip that follows in the reference implementation is
deliberately NOT part of this module. It is a separate, contested stage (it
deletes 7.35% of EA epochs, concentrated at eclipse minima) and it is resolved
downstream, not here.

Two properties of the reference are preserved exactly and are not incidental:

* magnitudes and uncertainties are promoted to float64 before masking, even
  though the bank stores them as float32, so any arithmetic downstream matches
  the frozen pipeline bit for bit;
* the sort is `kind="stable"`, so simultaneous epochs keep their bank order.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np

from .config import MAGERR_MAX, MIN_POINTS


def valid_mask(t: np.ndarray, m: np.ndarray, e: np.ndarray,
               magerr_max: float = MAGERR_MAX) -> np.ndarray:
    """Step 1 as a boolean mask over the raw epochs."""
    return (np.isfinite(t) & np.isfinite(m) & np.isfinite(e)
            & (e > 0) & (e < magerr_max))


def clean(t, m, e, magerr_max: float = MAGERR_MAX):
    """Steps 1-2. Returns `(t, m, e)` as float64, valid-only, time-ordered."""
    t = np.asarray(t, np.float64)
    m = np.asarray(m, np.float64)
    e = np.asarray(e, np.float64)
    good = valid_mask(t, m, e, magerr_max)
    t, m, e = t[good], m[good], e[good]
    order = np.argsort(t, kind="stable")
    return t[order], m[order], e[order]


class Report(NamedTuple):
    """Per-object accounting for one pass of `clean`.

    The rejection counters are attributed to a single cause each, in the order
    the predicate short-circuits conceptually (non-finite first), so they sum
    to `n_raw - n_kept` and can be totalled across the cohort without
    double-counting a point that fails two tests at once.
    """
    n_raw: int
    n_nonfinite: int      # t, m or sigma not finite
    n_sigma_nonpos: int   # sigma <= 0 (finite)
    n_sigma_high: int     # sigma >= 0.5 (finite, positive)
    n_kept: int
    n_out_of_order: int   # raw epochs whose predecessor was later in time
    n_dup_time: int       # survivors sharing a timestamp with the previous one
    t_first: float
    t_last: float
    baseline: float


def clean_with_report(t, m, e, magerr_max: float = MAGERR_MAX):
    """`clean`, plus the diagnostics needed to audit the step.

    Costs one extra pass over the raw arrays and allocates no copy of them
    beyond what `clean` already needs.
    """
    t = np.asarray(t, np.float64)
    m = np.asarray(m, np.float64)
    e = np.asarray(e, np.float64)
    n_raw = t.size

    finite = np.isfinite(t) & np.isfinite(m) & np.isfinite(e)
    good = finite & (e > 0) & (e < magerr_max)

    n_nonfinite = int(n_raw - np.count_nonzero(finite))
    n_sigma_nonpos = int(np.count_nonzero(finite & ~(e > 0)))
    n_sigma_high = int(np.count_nonzero(finite & (e > 0) & ~(e < magerr_max)))

    # Raw ordering, measured before the sort so the sort's necessity is a
    # recorded fact rather than an assumption.
    n_out_of_order = int(np.count_nonzero(np.diff(t[finite]) < 0)) if n_raw > 1 else 0

    tc, mc, ec = t[good], m[good], e[good]
    order = np.argsort(tc, kind="stable")
    tc, mc, ec = tc[order], mc[order], ec[order]

    n_kept = tc.size
    n_dup_time = int(np.count_nonzero(np.diff(tc) == 0)) if n_kept > 1 else 0
    t_first = float(tc[0]) if n_kept else float("nan")
    t_last = float(tc[-1]) if n_kept else float("nan")

    rep = Report(n_raw=n_raw, n_nonfinite=n_nonfinite,
                 n_sigma_nonpos=n_sigma_nonpos, n_sigma_high=n_sigma_high,
                 n_kept=n_kept, n_out_of_order=n_out_of_order,
                 n_dup_time=n_dup_time, t_first=t_first, t_last=t_last,
                 baseline=t_last - t_first if n_kept else float("nan"))
    return tc, mc, ec, rep


def dropped_indices(t, m, e, magerr_max: float = MAGERR_MAX) -> np.ndarray:
    """Raw-array positions removed by step 1.

    The cut is nearly inert on this cohort, so the pipeline stores these
    indices rather than a copy of the surviving photometry: the manifest is
    kilobytes where a rewritten bank would be ~17 GB.
    """
    t = np.asarray(t, np.float64)
    m = np.asarray(m, np.float64)
    e = np.asarray(e, np.float64)
    return np.flatnonzero(~valid_mask(t, m, e, magerr_max)).astype(np.int32)


# ── steps 4-6 ───────────────────────────────────────────────────────────────
# Step 4 in the frozen reference is `t0 = t - t[0]` at period_refine.py:207 and
# step 5 is the `MIN_POINTS` guard, enforced twice (period_refine.py:341 on the
# bank's `num_valid_points`, and again at :377 on the cleaned length).  Step 6
# is the *absence* of two filters the ZTF pipeline applies, so it is written
# here as an explicit named constant rather than left as silence.

NO_ABSOLUTE_TIME_WINDOW = None   # step 6: no HJD_MIN/HJD_MAX cut, unlike ZTF
NO_MAGNITUDE_WINDOW = None       # step 6: no MAG_MIN/MAG_MAX cut, unlike ZTF


def reduce_time(t: np.ndarray):
    """Step 4. Returns `(t - t1, t1)` with t1 the first remaining epoch.

    The origin is returned rather than discarded: `t1` is the object's absolute
    BTJD zero point and nothing else records it once the curve is in relative
    time.  Arithmetic stays in float64, as the reference specifies — BTJD values
    are ~2000 d and the cadence is 1.4e-3 d, so float32 would quantise the time
    axis to roughly a tenth of a cadence.

    One deliberate difference from the reference.  There, `t - t[0]` is applied
    *after* the optional subsample to `max_points`, so the origin is the first
    surviving epoch of the subsample, while the baseline `T` is computed from
    the full cleaned curve.  Here step 4 is applied where §Hygiene puts it —
    immediately after cleaning — so `t1` and `T` refer to the same curve and the
    origin does not move when a later stage subsamples.  For folding the two
    differ only by a constant phase offset.
    """
    t = np.asarray(t, np.float64)
    if t.size == 0:
        return t, float("nan")
    t1 = float(t[0])
    return t - t1, t1


def enough_points(n: int, min_points: int = MIN_POINTS) -> bool:
    """Step 5. False if the object has too few surviving points to be folded.

    Measured on this cohort the cut is empty: the smallest cleaned curve holds
    2,485 points, fifty times the floor.  It is kept as a rail for a future bank
    that is not this clean, not as an active filter.
    """
    return int(n) >= int(min_points)
