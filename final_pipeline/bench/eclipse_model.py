"""A geometric eclipsing-binary generator, for injecting dips of known truth.

The dip experiment this feeds (`bench/dip_recovery.py`) exists to answer one
question exactly: **does a cleaning stage delete the eclipse?**  Answering it
needs the injected signal to be known per cadence, which real photometry can
never give.  So the noise, the cadence, the gaps and the systematics come from
real TESS light curves, and only the eclipse is synthetic.

The eclipse is generated from geometry rather than drawn as a trapezoid,
because the shape is the thing under test.  A trapezoid has a flat floor and
straight walls; a real eclipse has a curved floor set by limb darkening, walls
whose steepness is set by the radius ratio, and — when grazing — no floor at
all.  A clip that survives a trapezoid can still eat a V-shaped grazing minimum,
and that case is 20-30% of real EAs.

Model
-----
Two limb-darkened spheres on a Keplerian orbit.  Free parameters:

    duty    primary eclipse first-to-last-contact duration, as a fraction of P
    graze   b / (1 + k) in [0, 1): 0 is a central, flat-floored eclipse and
            values approaching 1 are grazing minima with no floor at all.  This
            is the shape axis, and it is parameterised this way rather than as a
            bare impact parameter because b's effect on the floor depends
            entirely on k, so b alone does not name a shape.
    k       R2/R1, the radius ratio.  Left free by default and solved so the
            requested depth is reachable before dilution (see below)
    J       surface-brightness ratio I2/I1, which sets the secondary depth
    u1, u2  linear limb-darkening coefficients
    e, w    eccentricity and argument of periastron (radians)

`a/R1` is solved from `duty` rather than given, so the grid axis is the
observable (how long the eclipse lasts) rather than a latent scale.

Depth and shape are not independent, and the model does not pretend otherwise.
A grazing pair hides only a sliver of the primary no matter how bright it is, so
`graze = 0.95` cannot make a 1-mag eclipse at any radius ratio.  `make` first
raises `k` until the undiluted minimum clears the requested depth, and raises
`Unreachable` if even an equal-radius pair cannot — a real constraint on the
grid, reported rather than silently clipped.

Depth is set last, by **third-light dilution**: the eclipse shape is computed
first, then blended with a constant flux until the primary minimum reaches the
requested depth.  This is the physically correct knob on TESS — 21" pixels blend
neighbours into nearly every aperture — and unlike rescaling the magnitudes it
preserves the shape exactly while moving the depth.

Occultation is integrated numerically over concentric annuli.  The closed-form
Mandel & Agol (2002) expressions are faster but are written for a dark occulter
over a limb-darkened source; here both stars are luminous and both eclipses are
needed, and the annulus integral handles both with one function and no case
analysis.  Cost is irrelevant: the profile is evaluated once on a fine phase
grid per parameter cell and interpolated onto the real cadences.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np

# Radial nodes for the annulus integral.  512 midpoint nodes hold the occulted
# fraction to ~1e-5 of the total flux, two orders below the shallowest depth
# on the grid (0.005 mag ~ 0.005 in fractional flux).
N_RING = 512


def _overlap_angle(r, p, z):
    """Angular extent (radians, 0..2pi) of the circle of radius `r` centred at
    the origin that lies inside the disk of radius `p` centred at distance `z`.

    Broadcasts over any shapes.  The three degenerate branches are the ones
    that make an eclipse profile continuous, so they are handled explicitly
    rather than left to the arccos: totality (`z + r <= p`), no contact
    (`z >= r + p`), and the annulus lying entirely inside the occulter's
    shadow-free interior (`z + p <= r`).
    """
    r, p, z = np.broadcast_arrays(np.asarray(r, float), np.asarray(p, float),
                                  np.asarray(z, float))
    out = np.zeros(r.shape)
    full = (z + r <= p)
    none = (z >= r + p) | (z + p <= r)
    part = ~(full | none)
    out[full] = 2.0 * np.pi
    if np.any(part):
        rr, pp, zz = r[part], p[part], z[part]
        c = (zz * zz + rr * rr - pp * pp) / (2.0 * zz * rr)
        out[part] = 2.0 * np.arccos(np.clip(c, -1.0, 1.0))
    return out


def _blocked_fraction(z, p, u):
    """Fraction of a limb-darkened star's flux hidden by an opaque disk.

    The star has unit radius and linear limb darkening `I(mu) = 1 - u(1 - mu)`
    with `mu = sqrt(1 - r^2)`; the occulter has radius `p` and its centre is at
    projected distance `z` (same units).  `z` may be an array.
    """
    z = np.atleast_1d(np.asarray(z, float))
    r = (np.arange(N_RING) + 0.5) / N_RING          # midpoint radial nodes
    dr = 1.0 / N_RING
    inten = 1.0 - u * (1.0 - np.sqrt(np.clip(1.0 - r * r, 0.0, None)))
    total = float(np.sum(inten * 2.0 * np.pi * r * dr))
    ang = _overlap_angle(r[None, :], p, z[:, None])
    hidden = np.sum(inten[None, :] * ang * r[None, :] * dr, axis=1)
    return hidden / total


class Eclipse(NamedTuple):
    """A generated profile plus the geometry that produced it."""
    phase: np.ndarray      # phase grid, 0..1, primary minimum at phase 0
    delta: np.ndarray      # magnitudes ADDED (positive = fainter), diluted
    depth: float           # primary depth actually achieved, mag
    depth2: float          # secondary depth, mag
    duty: float            # primary first-to-last contact, fraction of P
    duty2: float           # secondary duration, fraction of P
    phase2: float          # secondary mid-eclipse phase
    aR: float              # a / R1, solved from duty
    k: float               # R2/R1, solved from depth unless given
    graze: float           # b / (1 + k), the shape axis
    incl: float            # inclination, radians
    J: float               # surface-brightness ratio actually used
    third_light: float     # fraction of total flux contributed by the blend


def _separation(phase, aR, incl, e, w):
    """Sky-projected centre separation in units of R1, and a sign telling which
    star is in front (+1 = star 2 in front, the primary eclipse).

    Circular orbits are handled by the same code path with `e = 0`; the Kepler
    solve is skipped there because `M = E = nu` exactly and the iteration would
    only add float noise to the phase zero point.
    """
    ph = np.asarray(phase, float)
    # Convention: primary conjunction (star 2 in front) is at nu + w = +pi/2, so
    # phase 0 is primary minimum and the secondary falls at
    # phase ~ 0.5 + (2/pi) e cos w -- the standard eccentric offset, with the
    # standard sign.  Getting this backwards would still produce a valid binary,
    # but every displaced secondary in the benchmark would be mirrored relative
    # to the literature, which is the kind of thing that survives review and
    # then confuses someone two years later.
    if e <= 0:
        nu = 2.0 * np.pi * ph + np.pi / 2.0 - w
        r = np.full(ph.shape, aR)
    else:
        nu0 = np.pi / 2.0 - w
        E0 = 2.0 * np.arctan2(np.sqrt(1 - e) * np.sin(nu0 / 2.0),
                              np.sqrt(1 + e) * np.cos(nu0 / 2.0))
        M0 = E0 - e * np.sin(E0)
        M = M0 + 2.0 * np.pi * ph
        E = M.copy()                                # Newton; 12 passes is ample for e < 0.9
        for _ in range(12):
            E = E - (E - e * np.sin(E) - M) / (1.0 - e * np.cos(E))
        nu = 2.0 * np.arctan2(np.sqrt(1 + e) * np.sin(E / 2.0),
                              np.sqrt(1 - e) * np.cos(E / 2.0))
        r = aR * (1 - e * e) / (1 + e * np.cos(nu))
    # Standard projected separation and line-of-sight sign.
    sin_t, cos_t = np.sin(nu + w), np.cos(nu + w)
    z = r * np.sqrt(cos_t ** 2 + (sin_t * np.cos(incl)) ** 2)
    front = np.where(sin_t > 0, 1.0, -1.0)           # star 2 in front near nu+w = +pi/2
    return z, front


def _solve_aR(duty, k, b, e, w, n=4096):
    """Invert `duty(a/R1)` by bisection on the exact projected separation.

    A closed form exists under the small-angle and circular approximations
    (`a/R1 = sqrt((1+k)^2 - b^2) / (pi * duty)`) and is used as the bracket
    seed, but the grid runs to 20% duty and includes eccentric orbits, where
    that form is wrong by tens of percent.
    """
    ph = np.linspace(-0.5, 0.5, n)

    def measured(aR):
        incl = np.arccos(np.clip(b / aR, -1.0, 1.0))
        z, front = _separation(ph, aR, incl, e, w)
        inside = (z < 1.0 + k) & (front > 0)
        return float(inside.mean()), incl

    seed = np.sqrt(max((1 + k) ** 2 - b * b, 1e-6)) / (np.pi * max(duty, 1e-4))
    lo, hi = max(seed * 0.05, 1.0 + k + 1e-3), seed * 20.0
    # duty decreases monotonically with a/R1, so bisect on (measured - duty).
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        d, _ = measured(mid)
        if d > duty:
            lo = mid
        else:
            hi = mid
    aR = 0.5 * (lo + hi)
    d, incl = measured(aR)
    return aR, incl, d


class Unreachable(ValueError):
    """The requested (depth, graze) pair has no geometry behind it."""


def _undiluted_depth(duty, k, b, J, u1, u2, e, w, n_phase=2048):
    """Primary depth in mag with no third light, used to solve for `k`."""
    aR, incl, _ = _solve_aR(duty, k, b, e, w)
    ph = np.arange(n_phase) / n_phase
    phc = np.where(ph > 0.5, ph - 1.0, ph)
    z, front = _separation(phc, aR, incl, e, w)
    pri = front > 0
    if not np.any(pri):
        return 0.0
    L1, L2 = 1.0, J * k * k
    hid = L1 * _blocked_fraction(z[pri], k, u1)
    fmin = float(((L1 + L2 - hid) / (L1 + L2)).min())
    return -2.5 * np.log10(max(fmin, 1e-12))


def solve_k(duty, depth, graze, J=0.3, u1=0.4, u2=0.4, e=0.0, w=0.0,
            margin=1.02, kmax=1.5):
    """Smallest radius ratio whose undiluted primary clears `depth`.

    Undiluted depth rises monotonically with k at fixed `graze` (a larger
    companion blocks more even as b grows with it), so this is a bisection.
    `margin` leaves a little headroom so the dilution factor stays strictly
    positive and the shape is not evaluated at the exact degenerate point.
    `kmax` runs past 1 on purpose: R2 > R1 is the giant-plus-dwarf case, where
    the primary is *totally* occulted, and it is the only geometry that reaches
    the deepest (> 1 mag) eclipses on the grid.
    """
    need = depth * margin

    def d_of(k):
        return _undiluted_depth(duty, k, graze * (1.0 + k), J, u1, u2, e, w)

    if d_of(kmax) < need:
        raise Unreachable(
            f"depth {depth:.4f} mag is not reachable at graze={graze:.3f}, "
            f"J={J:.4f} (deepest available, k={kmax}, is {d_of(kmax):.4f} mag)")
    lo, hi = 0.02, kmax
    if d_of(lo) >= need:
        return lo
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if d_of(mid) >= need:
            hi = mid
        else:
            lo = mid
    return hi


def make(duty=0.02, depth=0.10, graze=0.2, k=None, J=0.3, u1=0.4, u2=0.4,
         e=0.0, w=0.0, n_phase=8192) -> Eclipse:
    """Generate one eclipse profile on a phase grid, diluted to `depth`.

    `n_phase` is 8192 by default so that even a 0.3%-duty eclipse is carried by
    ~25 grid points; the profile is interpolated onto real cadences downstream,
    and interpolating a 3-point ingress is how a synthetic eclipse acquires a
    shape its parameters never specified.
    """
    if not (0 < duty < 0.5):
        raise ValueError("duty must lie in (0, 0.5)")
    if not (0.0 <= graze < 1.0):
        raise ValueError("graze must lie in [0, 1)")
    if k is None:
        # Two knobs reach depth and they are not interchangeable.  Radius ratio
        # is tried first because it is the one that also sets the eclipse shape;
        # only when even a totally-occulting companion is too bright to leave a
        # deep enough minimum is the surface-brightness ratio lowered.  That is
        # the physical ordering too: a >1 mag primary means a cool companion,
        # and it comes with a shallow secondary, which the model then reports.
        for _ in range(24):
            try:
                k = solve_k(duty, depth, graze, J, u1, u2, e, w)
                break
            except Unreachable:
                J *= 0.5
                if J < 1e-4:
                    raise Unreachable(
                        f"depth {depth:.4f} mag is not reachable at "
                        f"graze={graze:.3f} for any surface-brightness ratio: "
                        "a grazing pair hides too little of the primary")
    b = graze * (1.0 + k)
    aR, incl, duty_hit = _solve_aR(duty, k, b, e, w)

    ph = np.arange(n_phase) / n_phase                     # 0..1, primary at 0
    phc = np.where(ph > 0.5, ph - 1.0, ph)                # -0.5..0.5
    z, front = _separation(phc, aR, incl, e, w)

    # Luminosities: L1 = 1 by construction, L2 = J k^2 (surface brightness x area).
    L1, L2 = 1.0, J * k * k
    hidden = np.zeros(n_phase)
    pri = front > 0
    if np.any(pri):                                       # star 2 occults star 1
        hidden[pri] = L1 * _blocked_fraction(z[pri], k, u1)
    sec = ~pri
    if np.any(sec):                                       # star 1 occults star 2
        hidden[sec] = L2 * _blocked_fraction(z[sec] / k, 1.0 / k, u2)
    flux = (L1 + L2 - hidden) / (L1 + L2)

    # Third-light dilution to the requested depth.  f is the diluted flux;
    # depth_mag = -2.5 log10(f_min') with f' = (1-g) f + g, g = third light.
    fmin = float(flux.min())
    if fmin >= 1.0:
        raise ValueError("degenerate geometry: no eclipse")
    target = 10 ** (-depth / 2.5)
    g = (target - fmin) / (1.0 - fmin)
    if not (0.0 <= g < 1.0):
        raise Unreachable(f"depth {depth} unreachable without dilution "
                          f"(undiluted depth is {-2.5*np.log10(fmin):.4f} mag)")
    fd = (1.0 - g) * flux + g
    delta = -2.5 * np.log10(fd)                           # >= 0, fainter

    # Report the secondary as measured, not as intended.  Its phase is the
    # CENTRE of the deepest plateau rather than the first index reaching it:
    # when the smaller star is totally occulted the secondary floor is exactly
    # flat, and an argmax over a flat plateau returns its leading edge, which
    # would report every total secondary as arriving half a duration early.
    d2 = float(np.max(np.where(sec, delta, -np.inf))) if np.any(sec) else 0.0
    if d2 > 0:
        top = np.flatnonzero(sec & (delta >= d2 - 1e-12))
        a = np.unwrap(2 * np.pi * ph[top]) / (2 * np.pi)
        ph2 = float(np.mean(a) % 1.0)
    else:
        ph2 = np.nan
    duty2 = float(np.mean(sec & (delta > 1e-6)))
    return Eclipse(phase=ph, delta=delta, depth=float(delta.max()), depth2=d2,
                   duty=float(duty_hit), duty2=duty2,
                   k=float(k), graze=float(graze), J=float(J),
                   phase2=ph2,
                   aR=float(aR), incl=float(incl), third_light=float(g))


def sample_at(ecl: Eclipse, t, P, t0=0.0):
    """Interpolate a generated profile onto real epochs.

    Periodic interpolation: the grid is closed by appending its first sample at
    phase 1, so ingress on either side of the wrap is continuous.
    """
    ph = ((np.asarray(t, float) - t0) / P) % 1.0
    x = np.append(ecl.phase, 1.0)
    y = np.append(ecl.delta, ecl.delta[0])
    return np.interp(ph, x, y)
