"""S5 paint mechanisms — the generator the calibration sweeps over.

Port of the frozen `tess_repro.datasets.generators`, with the mechanisms kept
identical in form and three defects fixed.  Every departure is switchable back
with `legacy=True`, which reproduces the frozen function exactly, so the
calibration can be run both ways and the difference measured rather than
asserted.

A synthetic curve is

    m(t) = m0 + 0.5 * A * a(t) * shape(warp(phi(t) + dphi(t)))
                + red(t) + white(t) + outliers

with `shape` the S3 template on [-1, 1], `A` drawn from the class A|P relation,
and the donor supplying `t`, `sigma_i` and `sigma_excess`.

THE FIXES
---------
1.  **Amplitude modulation must be positive.**  The frozen envelope is
    `a(t) = 1 + eta * z(t)` with `z` unit-rms and near-Gaussian, so
    `P(a < 0) = Phi(-1/eta)`: 1.3% of cadences at eta = 0.45 and **10.6% at
    eta = 0.80**.  A negative multiplier does not "modulate" a light curve, it
    *inverts* it -- maxima become minima -- which destroys the fold and is why
    period recovery collapses at the top of the sweep.  Those are exactly the
    grid points DSCT, ROT and YSO were driven to.  Replaced by the log-normal
    envelope `a(t) = exp(eta * z - eta^2 / 2)`: unit mean, strictly positive,
    and identical to `1 + eta*z` to first order in eta, so nothing changes where
    the frozen model was already sane.

2.  **The modulation timescale is tied to the window, not to the star.**
    `smooth_lowfreq` builds its envelope from 0.5-2.5 cycles *per observing
    window*, whatever the period is.  For a 0.1 d pulsator that is a slow drift
    across 270 cycles; for a 10 d rotator it is comparable to the rotation
    itself.  The two are not the same physical process and should not share one
    knob, so the timescale is exposed (`amod_cycles`, and `amod_tau_p` to set it
    in units of the period) and measured.

4.  **The pulsator beat adds amplitude instead of sharing it.**  The frozen
    model paints the full class amplitude `A` at the labelled period and then
    ADDS 2-3 further modes at `r2 in [0.45, 0.95]` of it, so a "multi-mode"
    curve carries roughly `A * sqrt(1 + sum r2^2)` ~ 1.5 A of total amplitude.
    That is the wrong physics and it is measurable: the observed amplitude of a
    real multiperiodic pulsator is SHARED between its modes, and because the
    frozen version inflates the total it cannot raise theta -- which needs the
    coherent fraction *down* -- without inflating the residual scatter with it.
    On DSCT the beat alone takes the scatter ratio from 0.28 to 0.99 against a
    real budget of 0.41.  Here the whole signal is renormalised by
    `1 / sqrt(1 + sum r2^2)`, so turning the beat up moves power OUT of the fold
    at fixed total amplitude, which is what a real second mode does.

5.  **Red noise is one AR(1) with tau tied to the baseline** (0.15 T ~ 4 d),
    which is an instrumental-systematics model.  Kept as the default, with `tau`
    exposed, because a rotator's astrophysical red noise lives on the rotation
    timescale, not the downlink timescale.

`theta` is deliberately NOT defined here.  The calibration measures it with
`final_pipeline.pdm`, the same ruler (n_b = 15, bin origins averaged) that
produced the `theta_med` targets in the char table; the frozen generator carried
its own 10-bin single-origin copy, and comparing a synthetic theta from one
ruler against a real target from another is not a calibration.
"""
from __future__ import annotations

import numpy as np

# ── multi-mode pulsator beat (complex pulsator route) ───────────────────────
TWO_FREQ_R2_RANGE = (0.45, 0.95)
TWO_FREQ_DF2_RANGE = (0.05, 0.40)
TWO_FREQ_NMODES = (2, 3)

RED_TAU_FRAC = 0.15          # AR(1) correlation time as a fraction of baseline
AMOD_CYCLES = (0.5, 2.5)     # modulation frequencies, in cycles per window
AMOD_MODES = 4

# How the envelope acts on the signal.
#
# "gain" is the frozen behaviour: `sig = 0.5 A a(t) shape(phi)`.  For a pulsator
# that is the physics -- Blazhko modulation and mode beating really do scale the
# whole light curve -- but for a detached eclipser it is wrong, and measurably
# so.  An EA template sits within 10% of its bright end for 58% of the cycle, so
# a gain perturbs almost nothing out of eclipse and scales the eclipse DEPTH by
# tens of percent from one cycle to the next.  A real EA's depth is set by the
# geometry of the orbit and does not wander like that; what varies out of
# eclipse is spots on the components, ellipsoidal distortion and reflection.
#
# The signature is in the residual about the fold: synthetic EA came out at
# excess kurtosis 1535 and sd/(1.4826 MAD) = 2.85, against 6.8 and 1.13 for real
# EA -- real TESS residuals are close to Gaussian and ours were not.  Removing
# the envelope entirely took the synthetic figure from 1535 to 14, which is what
# identified it.  EA still matched both summary statistics; it reached them
# through a mechanism that is not the physical one.
#
# "additive" is that extra light: a smooth component added on top of a static
# eclipse rather than a gain applied to it.  It is scaled to the same
# perturbation rms as the gain form, so `eta` keeps its meaning and the two are
# a controlled comparison.  It stays distinct from `red_frac`, which is an AR(1)
# with its own correlation time; this is the narrow-band, bounded, quasi-
# periodic process `smooth_lowfreq` produces.
AMOD_KINDS = ("gain", "additive")

ROUTE_DEFAULTS = {
    "clean":   dict(amod=0.05, phase_drift=0.01, red_frac=0.10),
    "quasi":   dict(amod=0.20, phase_drift=0.03, red_frac=0.12),
    "complex": dict(amod=0.20, phase_drift=0.05, red_frac=0.12),
    "partial": dict(amod=0.10, phase_drift=0.02, red_frac=0.10),
}
ROUTE_MAP = {"clean_periodic": "clean", "quasi_periodic": "quasi",
             "complex": "complex"}


def circ_interp(shape, grid, phs):
    """Circular interpolation of a normalised template `shape(grid)` at `phs`."""
    xg = np.concatenate(([grid[-1] - 1.0], grid, [grid[0] + 1.0]))
    yg = np.concatenate(([shape[-1]], shape, [shape[0]]))
    return np.interp(phs % 1.0, xg, yg)


def smooth_lowfreq(t, rng, n_modes=AMOD_MODES, cycles=AMOD_CYCLES, tau=None):
    """Zero-mean, unit-rms smooth process: a sum of `n_modes` low-frequency sines.

    `cycles` is the frequency range in cycles per observing window.  Passing
    `tau` (a correlation time in days) overrides it with `cycles` expressed
    relative to that timescale instead, which is how a period-relative envelope
    is requested.
    """
    T = t[-1] - t[0] + 1e-9
    span = T if tau is None else float(tau)
    s = np.zeros_like(t)
    for _ in range(n_modes):
        k = rng.uniform(*cycles)
        ph = rng.uniform(0, 2 * np.pi)
        s += rng.normal() * np.sin(2 * np.pi * k * (t - t[0]) / span + ph)
    sd = s.std()
    return s / sd if sd > 0 else s


def amod_envelope(z, eta, legacy=False):
    """Amplitude envelope from a unit-rms process `z`.

    Log-normal, so it cannot change sign; see fix 1 in the module docstring.
    `legacy=True` restores the frozen additive form.
    """
    if legacy:
        return 1.0 + eta * z
    if eta <= 0:
        return np.ones_like(z)
    return np.exp(eta * z - 0.5 * eta * eta)


def ar1_red(t, rng, sigma, tau):
    """AR(1)/DRW correlated noise on an irregular cadence, vectorised.

    Exact solution of `x[i] = rho[i] x[i-1] + w[i]` as a cumulative product:
    `C[i] = prod_{k<=i} rho[k]`, `x[i] = C[i] * cumsum(w / C)`.

    `C` decays like `exp(-(t_i - t_0) / tau)`, so that one-shot form UNDERFLOWS
    to 0.0 once the baseline exceeds ~700 tau and the result is `0 * inf = nan`
    for the whole curve.  It is invisible at the shipped `tau = 0.15 T` (a total
    decay of e^-6.7) and fatal the moment tau becomes a calibration knob: with
    an 18k-cadence TESS window, every cell below `tau/T ~ 0.0025` came back nan
    -- silently, because a nan cell just loses the argmin.

    So: the one-shot form is kept verbatim as the fast path wherever it is safe,
    which is every tau down to `tau/T = 0.002` (parity there is bit-exact
    -- past what the frozen form can compute at all).  Below it the series is
    evaluated in blocks, each re-anchored on the cadence BEFORE its first point
    so the `rho` carrying the state across the boundary is not dropped, and each
    short enough to keep the exponent in range.  Blocking is exact rather than
    approximate because the recursion is Markov: `x[a-1]` is the whole of the
    past.  The per-block decay is re-accumulated locally too: a global `cumsum`
    of `log rho` reaches ~1e9 nepers at small tau and differencing it loses the
    exponent to rounding (3e-8 relative vs 1e-13 for this form).
    """
    if sigma <= 0:
        return np.zeros_like(t)
    n = len(t)
    innov = rng.normal(size=n)
    if n == 1:
        return sigma * innov
    dt = np.diff(t)
    lrho = -dt / max(float(tau), 1e-6)
    rho = np.exp(lrho)
    w = np.empty(n)
    w[0] = sigma * innov[0]
    w[1:] = sigma * np.sqrt(np.maximum(1e-12, 1.0 - rho ** 2)) * innov[1:]

    LIM = 500.0                              # nepers of decay per block
    lc = np.empty(n)                          # lc[i] = log prod_{k<i} rho[k]
    lc[0] = 0.0
    np.cumsum(lrho, out=lc[1:])
    if -lc[-1] <= LIM:
        C = np.empty(n)
        C[0] = 1.0
        np.cumprod(rho, out=C[1:])
        return C * np.cumsum(w / C)

    x = np.empty(n)
    carry, a = 0.0, 0
    while a < n:
        # anchor on a-1 so C[a] = rho[a-1] carries the state; if that one step
        # already decays past LIM the past is genuinely gone, so restart at a
        if a > 0 and -lrho[a - 1] < LIM:
            base, c0 = a - 1, carry
        else:
            base, c0 = a, 0.0
        b = min(max(int(np.searchsorted(-lc, -lc[base] + LIM, side="left")),
                    a + 1), n)
        ce = np.empty(b - base)
        ce[0] = 0.0
        np.cumsum(lrho[base:b - 1], out=ce[1:])
        C = np.exp(ce[a - base:])            # in [e^-LIM, 1], never underflows
        x[a:b] = C * (c0 + np.cumsum(w[a:b] / C))
        carry, a = x[b - 1], b
    return x


def phase_warp(phase_frac, s):
    """Rise/fall asymmetry, monotonic for |s| < 1."""
    return phase_frac + s * np.sin(2 * np.pi * phase_frac) / (2 * np.pi)


def paint(rng, shape, grid, P, amp, m0, t, e, sx, route, knobs, legacy=False):
    """One synthetic magnitude series, aligned with `t` and `e`.

    knobs: `amod`, `phase_drift`, `red_frac`, `asym_s`, `two_freq`,
    `outlier_frac`, and optionally `amod_tau_p` (modulation timescale in units
    of the period), `red_tau_frac`, `amod_cycles`.
    """
    amod = float(knobs["amod"])
    phase_drift = float(knobs["phase_drift"])
    red_frac = float(knobs["red_frac"])
    s = float(knobs["asym_s"])
    cycles = knobs.get("amod_cycles", AMOD_CYCLES)
    beat = float(knobs.get("beat", 1.0))
    tau_p = knobs.get("amod_tau_p", None)
    tau = None if (tau_p is None or legacy) else float(tau_p) * P

    kind = "gain" if legacy else str(knobs.get("amod_kind", "gain"))
    if kind not in AMOD_KINDS:
        raise ValueError(f"amod_kind must be one of {AMOD_KINDS}, got {kind!r}")

    dphi = phase_drift * smooth_lowfreq(t, rng, cycles=cycles, tau=tau)
    z = smooth_lowfreq(t, rng, cycles=cycles, tau=tau)
    frac = phase_warp((t / P) % 1.0 + dphi, s)
    core = 0.5 * amp * circ_interp(shape, grid, frac)
    if kind == "additive":
        # extra light on top of a static eclipse.  Scaled by the core's own rms
        # so the perturbation carries the same power as the gain form at the
        # same eta -- what changes is WHERE in phase it lands, not how much.
        sig = core + amod * float(np.std(core)) * z
    else:
        sig = amod_envelope(z, amod, legacy=legacy) * core

    # Second modes belong to the CLASS (`two_freq`), not to the template: a
    # delta Scuti template is a single-period fold whatever its own route, and
    # gating on route == "complex" reached 1.0% of the delta Scuti pool and none
    # of HADS, so `beat` changed no calibration score.  `legacy` keeps the gate.
    if knobs.get("two_freq", False) and (route == "complex" or not legacy):
        extra = np.zeros_like(sig)
        power = 0.0
        for _ in range(rng.integers(TWO_FREQ_NMODES[0], TWO_FREQ_NMODES[1] + 1)):
            df2 = rng.uniform(*TWO_FREQ_DF2_RANGE) * rng.choice([-1.0, 1.0])
            r2 = beat * rng.uniform(*TWO_FREQ_R2_RANGE)
            f2 = (1.0 / P) * (1.0 + df2)
            mode = 0.5 * amp * r2 * np.sin(2 * np.pi * f2 * t
                                           + rng.uniform(0, 2 * np.pi))
            if legacy:                       # keep the frozen summation order
                sig = sig + mode
            else:
                extra = extra + mode
            power += r2 * r2
        # Fix 4 (see the module docstring): the extra modes SHARE the amplitude
        # instead of being added on top of it.
        if not legacy:
            sig = (sig + extra) / np.sqrt(1.0 + power)

    white = rng.normal(0.0, np.sqrt(e ** 2 + sx ** 2))
    tau_red = float(knobs.get("red_tau_frac", RED_TAU_FRAC)) * (t[-1] - t[0] + 1e-9)
    red = ar1_red(t, rng, red_frac * 0.5 * amp, tau_red)
    mag = m0 + sig + white + red

    of = float(knobs.get("outlier_frac", 0.0))
    n_out = int(of * len(mag))
    if n_out:
        idx = rng.choice(len(mag), n_out, replace=False)
        ns = np.sqrt(e[idx] ** 2 + sx ** 2)
        mag[idx] += (rng.uniform(4.0, 8.0, n_out) * ns
                     * rng.choice([-1.0, 1.0], n_out))
    return mag
