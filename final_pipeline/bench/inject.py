"""Synthetic TESS artifact injection and independent signal labelling.

The four artifact families are the TESS analogues of the ZTF bench's spike /
bad-night / level-shift / subtraction-failure set, re-derived from what actually
corrupts SPOC 2-min photometry:

  1 cosmic ray            1-2 consecutive cadences, 6-20 sigma
  2 momentum dump         a short burst (3-20 cadences) with a decaying tail
  3 scattered-light ramp  a contiguous run of 1-8 h, rigidly offset
  4 aperture failure      isolated cadences with nonsense mag and inflated error

Family 3 is deliberately the hard case for TESS and the reason this benchmark
exists in this form: at 2-min cadence a contiguous offset run is *also* what an
eclipse looks like, so a method that scores well on 3 by removing runs will pay
for it in signal retention.
"""
from __future__ import annotations
import numpy as np

CLEAN, CR, DUMP, RAMP, APER = 0, 1, 2, 3, 4
NAMES = {CR: "cosmic ray", DUMP: "momentum dump",
         RAMP: "scattered-light ramp", APER: "aperture failure"}


def shorth_core(m, frac=0.5):
    x = np.sort(np.asarray(m, float)); n = x.size
    h = max(2, int(np.ceil(frac * n)))
    if n <= h:
        return float(np.median(x)), 1.4826 * np.median(np.abs(x - np.median(x)))
    i = int(np.argmin(x[h - 1:] - x[:n - h + 1]))
    c = x[i:i + h]
    return float(np.median(c)), float(1.4826 * np.median(np.abs(c - np.median(c))))


def signal_points(t, m, P, nb=200):
    """Cadences sitting on a genuine, phase-repeating excursion from the modal
    (out-of-eclipse) level — the points a clip must never remove.

    Defined from the data and the catalogue period only, independently of every
    method under test.  `nb` is 200 rather than the ZTF bench's 60 because a
    27 d sector at 2-min cadence supports a far finer fold.
    """
    if not (np.isfinite(P) and P > 0):
        return np.zeros(m.size, bool)
    mode, sig = shorth_core(m)
    ph = ((t - t[0]) / P) % 1.0
    b = np.minimum((ph * nb).astype(np.int64), nb - 1)
    med = np.full(nb, np.nan); cnt = np.bincount(b, minlength=nb)
    order = np.argsort(b, kind="stable")
    bs, ms = b[order], m[order]
    edges = np.searchsorted(bs, np.arange(nb + 1))
    for i in range(nb):
        if edges[i + 1] - edges[i] >= 3:
            med[i] = np.median(ms[edges[i]:edges[i + 1]])
    model = med[b]
    ok = np.isfinite(model) & (cnt[b] >= 3)
    return ok & (np.abs(model - mode) > 4 * max(sig, 1e-6))


def inject(t, m, e, rng, frac=0.004):
    """Returns (m2, e2, art, delta).

    `art` is the per-cadence family code and `delta` the magnitude perturbation
    actually applied.  `delta` exists so recall can be reported against a
    *recoverable* denominator: a momentum-dump tail displaced by 0.5 sigma is
    not detectable by any method at any threshold, and counting it as a miss
    would flatter or punish methods for the injection's amplitude distribution
    rather than for their own behaviour.
    """
    n = m.size
    m2, e2 = m.copy(), e.copy()
    art = np.zeros(n, np.int8)
    sig = max(shorth_core(m)[1], np.median(e), 1e-5)
    cad = float(np.median(np.diff(t)))

    # 1 cosmic rays: 1-2 consecutive cadences
    k = max(1, int(frac * n))
    idx = rng.choice(n - 2, k, replace=False)
    for i in idx:
        L = int(rng.integers(1, 3))
        amp = rng.uniform(6, 20) * sig * rng.choice([-1, 1])
        m2[i:i + L] += amp
        art[i:i + L] = CR

    # 2 momentum dumps: short burst with a decaying tail
    for _ in range(int(rng.integers(1, 4))):
        L = int(rng.integers(3, 21))
        s0 = int(rng.integers(0, max(1, n - L)))
        amp = rng.uniform(4, 12) * sig * rng.choice([-1, 1])
        m2[s0:s0 + L] += amp * np.exp(-np.arange(min(L, n - s0)) / max(L / 3.0, 1.0))
        art[s0:s0 + L] = np.where(art[s0:s0 + L] == CLEAN, DUMP, art[s0:s0 + L])

    # 3 scattered-light ramp: a contiguous 1-8 h run, rigidly offset
    hours = rng.uniform(1.0, 8.0)
    L = max(5, int(round(hours / 24.0 / max(cad, 1e-9))))
    L = min(L, max(5, n // 6))
    s0 = int(rng.integers(0, max(1, n - L)))
    m2[s0:s0 + L] += rng.uniform(2.0, 8.0) * sig * rng.choice([-1, 1])
    art[s0:s0 + L] = np.where(art[s0:s0 + L] == CLEAN, RAMP, art[s0:s0 + L])

    # 4 aperture failures: nonsense mag, inflated error
    k4 = max(1, int(0.3 * frac * n))
    idx4 = rng.choice(n, k4, replace=False)
    m2[idx4] = rng.uniform(np.min(m) - 0.5, np.max(m) + 0.5, k4)
    e2[idx4] = np.minimum(e2[idx4] * rng.uniform(5, 10, k4), 0.49)
    art[idx4] = APER
    return m2, e2, art, m2 - m
