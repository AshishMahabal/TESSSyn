"""Outlier-rejection methods for TESS 2-min light curves.

Every method has the signature  f(t, m, e, **ctx) -> keep (bool array).
`ctx` may carry `period` (days) and `flux` when a method can use them.
Mag convention: larger = fainter, so eclipses push m UP.

Methods 1-6 are the same families benchmarked for ZTF in
`data_refine/bench_hygiene_baselines.py`, re-tuned where a parameter was
expressed in epochs and TESS's cadence makes the epoch count meaningless.
"""
from __future__ import annotations
import numpy as np


def mad_sigma(x):
    if x.size < 2:
        return 0.0
    return float(1.4826 * np.median(np.abs(x - np.median(x))))


# ── 1. status quo: the clip inside period_refine.clean_lc_tess ──────────────
def mad_clip(t, m, e, k=5.0, iters=3, **ctx):
    """Verbatim logic of the third step of `clean_lc_tess`."""
    keep = np.ones(m.size, bool)
    for _ in range(iters):
        mm = m[keep]
        if mm.size < 2:
            break
        med, sig = np.median(mm), mad_sigma(mm)
        if sig <= 0:
            break
        new = keep & (np.abs(m - med) <= k * sig)
        if new.sum() == keep.sum():
            break
        keep = new
    return keep


# ── 2. asymmetric clip (faint side generous) ────────────────────────────────
def mad_clip_asym(t, m, e, k_bright=5.0, k_faint=15.0, iters=3, **ctx):
    keep = np.ones(m.size, bool)
    for _ in range(iters):
        mm = m[keep]
        if mm.size < 2:
            break
        med, sig = np.median(mm), mad_sigma(mm)
        if sig <= 0:
            break
        new = keep & ((m - med <= k_faint * sig) & (med - m <= k_bright * sig))
        if new.sum() == keep.sum():
            break
        keep = new
    return keep


# ── 3. Hampel filter, window in TIME (this is admissible on TESS) ───────────
def hampel(t, m, e, win_hours=1.0, k=5.0, **ctx):
    """Rolling-median Hampel.  The ZTF benchmark used an 11-epoch window, which
    at 0.91 d cadence spans 10 days and is meaningless; here the window is set
    in hours and the 2-min cadence makes it a genuine local filter."""
    n = m.size
    bw = win_hours / 24.0 / 2.0
    lo = np.searchsorted(t, t - bw, side="left")
    hi = np.searchsorted(t, t + bw, side="right")
    med = np.empty(n)
    dev = np.empty(n)
    for i in range(n):
        s = m[lo[i]:hi[i]]
        med[i] = np.median(s)
    r = m - med
    for i in range(n):
        dev[i] = np.median(np.abs(r[lo[i]:hi[i]]))
    sig = 1.4826 * np.maximum(dev, 1e-9)
    return np.abs(r) <= k * sig


# ── 4. AR(2) innovations ────────────────────────────────────────────────────
def ar_innov(t, m, e, p=2, k=5.0, **ctx):
    n = m.size
    if n < 4 * p + 8:
        return np.ones(n, bool)
    y = m - np.median(m)
    X = np.column_stack([y[p - 1 - j:n - 1 - j] for j in range(p)])
    yy = y[p:]
    coef = np.linalg.lstsq(X, yy, rcond=None)[0]
    innov = np.zeros(n)
    innov[p:] = yy - X @ coef
    s = mad_sigma(innov[p:])
    if s <= 0:
        return np.ones(n, bool)
    return np.abs(innov) <= k * s


# ── 5. CAR(1)/DRW Kalman residual ───────────────────────────────────────────
def car1(t, m, e, k=5.0, tau=None, **ctx):
    n = m.size
    if n < 16:
        return np.ones(n, bool)
    if tau is None:
        tau = max(10.0 * float(np.median(np.diff(t))), 1e-3)
    y = m - np.median(m)
    s2 = max(mad_sigma(y), 1e-6) ** 2
    xh, Ph = 0.0, s2
    r = np.zeros(n)
    for i in range(n):
        if i:
            a = np.exp(-(t[i] - t[i - 1]) / tau)
            xh *= a
            Ph = Ph * a * a + s2 * (1 - a * a)
        R = max(e[i], 1e-6) ** 2
        S = Ph + R
        r[i] = (y[i] - xh) / np.sqrt(S)
        K = Ph / S
        xh += K * (y[i] - xh)
        Ph *= (1 - K)
    s = mad_sigma(r)
    return np.abs(r) <= k * max(s, 1e-9)


# ── 6. phase-binned median clip ─────────────────────────────────────────────
def phase_clip(t, m, e, period=None, nb=200, k=5.0, **ctx):
    n = m.size
    if not (period and np.isfinite(period) and period > 0):
        return mad_clip(t, m, e)
    ph = ((t - t[0]) / period) % 1.0
    b = np.minimum((ph * nb).astype(np.int64), nb - 1)
    med = np.full(nb, np.nan)
    for i in range(nb):
        s = m[b == i]
        if s.size:
            med[i] = np.median(s)
    ok = np.isfinite(med)
    if ok.sum() < 3:
        return mad_clip(t, m, e)
    idx = np.arange(nb)
    med = np.interp(idx, idx[ok], med[ok], period=nb)
    r = m - med[b]
    s = mad_sigma(r)
    return np.abs(r) <= k * max(s, 1e-9)
