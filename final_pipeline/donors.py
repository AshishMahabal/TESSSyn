"""S4 donors — per-object observing windows and their noise summaries.

A donor is a *window*, not a light curve: the times TESS looked and how noisy
each visit was.  Magnitudes are read only long enough to form a noise summary
and are then discarded, so no period can leak from a donor into a synthetic
label (`ztf_procedure.tex` sec. Donors).

The contested step in this stage is the noise summary, not the window.  The
spec's excess-noise estimator is a first difference,

    sigma_pp = 1.4826 / sqrt(2) * median |m_{i+1} - m_i|,

which is a white-noise estimator *only if the signal is flat between adjacent
cadences*.  At the 2-minute cadence that is true for a 10-day rotator and badly
false for a 72-minute HADS pulsator, whose magnitude moves 2.8% of a cycle
between one cadence and the next.  Whatever signal survives the difference is
then handed to S5 as `sigma_excess` and *painted back as white noise* onto a
template that has nothing to do with the donor -- so a fast pulsator's own
amplitude becomes scatter on somebody else's rotator.  This module therefore
computes the spec estimator and a family of signal-immune alternatives side by
side, and `bench/noise_estimators.py` decides between them against the
template-residual scatter `sigma_real` that S3 already measured.

Order-k differences.  For a k-th finite difference

    d_i = sum_j (-1)^j C(k,j) m_{i+j},

iid noise of scale sigma gives Var(d) = sigma^2 * C(2k,k), and any polynomial
of degree < k in the signal is annihilated exactly.  So

    sigma_k = 1.4826 * median|d| / sqrt(C(2k,k))

is unbiased for white noise and leaves a signal residual of order
(2 pi dt / P)^k instead of (2 pi dt / P).  k=1 is the spec.  The cost of larger
k is a modest loss of efficiency, not bias.

Gaps.  A difference taken *across* a downlink gap is not a cadence-to-cadence
difference at all; it contains hours of drift.  Every estimator here is
therefore evaluated only on runs of k+1 consecutive cadences whose spacings are
all within `GAP_TOL` of the object's median cadence.
"""
from __future__ import annotations

from math import comb

import numpy as np

# ── constants ───────────────────────────────────────────────────────────────
MIN_POINTS: int = 50        # spec: every acquired curve with N >= 50 is a donor
GAP_TOL: float = 0.25       # |dt - med_cad| <= GAP_TOL * med_cad is "consecutive"
GAP_FACTOR: float = 5.0     # dt > GAP_FACTOR * med_cad counts as a gap
MAD_C: float = 1.4826
# median|sin| for uniform phase is sin(pi/4); see `signal_step`
SINE_MEDIAN: float = 1.4826 / np.sqrt(2.0)
DIFF_ORDERS: tuple[int, ...] = (1, 2, 3, 4)
SPEC_ORDER: int = 1         # what ztf_procedure.tex sec. Donors specifies


def _mad_scale(x: np.ndarray) -> float:
    """Robust scale of `x` about ZERO -- differences are already centred."""
    return float(MAD_C * np.median(np.abs(x))) if x.size else np.nan


def consecutive_mask(t: np.ndarray, med_cad: float, k: int,
                     tol: float = GAP_TOL) -> np.ndarray:
    """Positions `i` such that `t[i..i+k]` are k+1 evenly spaced cadences."""
    dt = np.diff(t)
    if dt.size < k:
        return np.zeros(0, dtype=bool)
    ok = np.abs(dt - med_cad) <= tol * med_cad
    keep = ok[: dt.size - k + 1].copy()
    for j in range(1, k):
        keep &= ok[j: dt.size - k + 1 + j]
    return keep


def sigma_diff(t: np.ndarray, m: np.ndarray, order: int, med_cad: float,
               gap_aware: bool = True, tol: float = GAP_TOL) -> float:
    """Robust white-noise scale from the `order`-th finite difference.

    `order=1, gap_aware=False` is the spec's `sigma_pp` exactly.
    """
    m = np.asarray(m, float)
    n = m.size
    if n <= order:
        return np.nan
    w = np.array([(-1) ** j * comb(order, j) for j in range(order + 1)], float)
    # d_i = sum_j w_j m_{i+j};  strided window sum, no (n, k) materialisation
    d = np.zeros(n - order, float)
    for j, wj in enumerate(w):
        d += wj * m[j: n - order + j]
    if gap_aware and np.isfinite(med_cad) and med_cad > 0:
        keep = consecutive_mask(t, med_cad, order, tol)
        if keep.sum() < 32:            # too few clean runs to be robust
            return np.nan
        d = d[keep]
    return _mad_scale(d) / np.sqrt(comb(2 * order, order))


def sigma_excess(sigma_white: float, sigma_med: float) -> float:
    """Excess of the measured scatter over the formal error envelope."""
    if not np.isfinite(sigma_white) or not np.isfinite(sigma_med):
        return np.nan
    return float(np.sqrt(max(0.0, sigma_white ** 2 - sigma_med ** 2)))


def signal_step(amplitude: float, period: float, cadence: float,
                order: int = 1) -> float:
    """Analytic leakage of a SINGLE sinusoid into `sigma_k`.

    The k-th difference operator applied to exp(2 pi i t / P) multiplies it by
    (exp(2 pi i dt/P) - 1)^k, whose modulus is |2 sin(pi dt / P)|^k, so a
    sinusoid of peak-to-peak `amplitude` produces a difference sequence of
    amplitude B = (A/2) |2 sin(pi dt/P)|^k.  The estimator then reports
    `1.4826 * median|d| / sqrt(C(2k,k))`, and for a well-sampled sinusoid
    `median|sin|` is `sin(pi/4) = 1/sqrt(2)`, so the constant below is
    `1.4826 / sqrt(2)`.  Without it the prediction is low by 4.8%.

    This is the single-harmonic limit and it is what makes the failure
    *predictable*, but it UNDERSTATES anything whose light curve is not a
    sinusoid: an EW has two minima per cycle, so its dominant harmonic is at
    2/P and its leak is larger than this returns.  For a per-object prediction
    with no such assumption use `template_leak`.
    """
    if not (np.isfinite(amplitude) and np.isfinite(period) and period > 0):
        return np.nan
    step = abs(2.0 * np.sin(np.pi * cadence / period)) ** order
    return float(SINE_MEDIAN * 0.5 * amplitude * step / np.sqrt(comb(2 * order, order)))


def template_series(template_mag: np.ndarray, period: float, cadence: float,
                    n: int = 8000) -> tuple[np.ndarray, np.ndarray]:
    """The object's own template sampled on the phases its cadence visits.

    Band-limited evaluation, NOT `np.interp`.  A template stored on a 200-point
    phase grid is piecewise linear under interpolation, and when the cadence
    advances less than one grid cell per point -- which is every object with
    `P/dt >> 200`, i.e. most of the cohort -- a second difference of a piecewise
    linear function is exactly zero.  The predictor would then report no leak for
    the classes where there genuinely is none AND for the classes where the grid
    is merely too coarse to show it, which is the same mistake with the opposite
    sign.  The template is band-limited by construction, so it is evaluated from
    its own Fourier coefficients.
    """
    tm = np.asarray(template_mag, float)
    t = np.arange(n) * cadence
    ph = np.mod(t / period, 1.0)
    c = np.fft.rfft(tm) / tm.size
    j = np.arange(c.size)
    w = np.where((j == 0) | ((tm.size % 2 == 0) & (j == tm.size // 2)), 1.0, 2.0)
    ang = 2.0 * np.pi * np.outer(ph, j)
    m = (np.cos(ang) @ (w * c.real)) - (np.sin(ang) @ (w * c.imag))
    return t, m


def template_leak(template_mag: np.ndarray, period: float, cadence: float,
                  order: int = 1, n: int = 8000) -> float:
    """Exact leakage of a real template's own shape into `sigma_k`.

    No harmonic assumption and no fitted constant: sample the object's S3
    template on the phases its own cadence actually visits, run the estimator on
    that noiseless sequence, and report what it returns.  Whatever this gives is
    by definition the part of `sigma_k` that is the star.
    """
    if not (np.isfinite(period) and period > 0 and np.isfinite(cadence)):
        return np.nan
    t, m = template_series(template_mag, period, cadence, n)
    return sigma_diff(t, m, order, cadence, gap_aware=False)


# ── the window itself ───────────────────────────────────────────────────────
def window_stats(t: np.ndarray, med_cad_factor: float = GAP_FACTOR) -> dict:
    """Cadence, regularity and gap structure of one observing window."""
    t = np.asarray(t, float)
    n = t.size
    dt = np.diff(t)
    if dt.size == 0:
        return dict(n_points=n, baseline=0.0, med_cad=np.nan, creg=np.nan,
                    n_gaps=0, max_gap=0.0, duty=np.nan, frac_consecutive=np.nan)
    med_cad = float(np.median(dt))
    big = dt > med_cad_factor * med_cad
    return dict(
        n_points=int(n),
        baseline=float(t[-1] - t[0]),
        med_cad=med_cad,
        # spec's cadence_regularity: std/mean of dt.  It is a *gap* statistic on
        # TESS, not a jitter statistic -- one 1.5 d downlink gap in a 27 d window
        # dominates it -- so the gap columns below are reported alongside it.
        creg=float(np.std(dt) / (np.mean(dt) + 1e-12)),
        n_gaps=int(big.sum()),
        max_gap=float(dt.max()),
        duty=float(n * med_cad / (t[-1] - t[0])) if t[-1] > t[0] else np.nan,
        frac_consecutive=float(np.mean(np.abs(dt - med_cad) <= GAP_TOL * med_cad)),
    )


def noise_stats(t: np.ndarray, m: np.ndarray, e: np.ndarray,
                med_cad: float, orders=DIFF_ORDERS) -> dict:
    """Every noise summary this stage can form from one window, in one pass."""
    out = {"median_magerr": float(np.median(e)) if e.size else np.nan}
    # the spec estimator, verbatim: first difference, gaps included
    out["sigma_pp_spec"] = sigma_diff(t, m, 1, med_cad, gap_aware=False)
    for k in orders:
        out[f"sigma_d{k}"] = sigma_diff(t, m, k, med_cad, gap_aware=True)
    for key in ("sigma_pp_spec", *[f"sigma_d{k}" for k in orders]):
        out["excess_" + key.replace("sigma_", "")] = sigma_excess(
            out[key], out["median_magerr"])
    return out


def time_offsets(t: np.ndarray) -> tuple[float, np.ndarray, float]:
    """Split a BTJD window into `t0` (float64) and float32 offsets.

    BTJD is ~1300-3500 d, so a float32 *absolute* timestamp quantises to ~2e-4 d
    (17 s) -- an eighth of a cadence, which would corrupt the very sampling the
    donor exists to reproduce.  Stored as an offset from `t0` the span is at most
    ~30 d and the quantum is ~2e-6 d (0.17 s), 700x finer than the cadence.  Same
    trick, and same reason, as `template_rel` in S3.  The exact round-trip error
    is measured per object and reported by the stage driver.
    """
    t = np.asarray(t, float)
    t0 = float(t[0])
    off = (t - t0).astype(np.float32)
    err = float(np.max(np.abs(off.astype(np.float64) + t0 - t))) if t.size else 0.0
    return t0, off, err


def read_window(h5, i: int) -> tuple[np.ndarray, np.ndarray]:
    """Reconstruct donor `i` as absolute `(time, magerr)` from a donors.h5."""
    a, b = int(h5["offsets"][i]), int(h5["offsets"][i + 1])
    t = h5["time_offset"][a:b].astype(np.float64) + float(h5["t0"][i])
    return t, h5["magerr"][a:b].astype(np.float64)
