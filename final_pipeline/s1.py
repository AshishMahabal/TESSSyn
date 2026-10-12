"""S1 period refinement, on the full light curve.

Two departures from the frozen reference (`period_refine.refine_one`):

1.  **No subsample.**  The reference draws `max_points = 5000` cadences without
    replacement before computing anything.  Every statistic here is computed on
    every surviving cadence.  This is affordable because `pdm.theta` is
    vectorised: a full 81-point frequency grid on an 18,000-cadence curve takes
    ~11 ms, against ~16 ms for the reference's loop over a 5,000-point subsample.
    Dropping the subsample also removes a seeded RNG from the middle of the
    pipeline, so S1 becomes a pure function of the cleaned light curve.

2.  **`A_raw` is no longer `Q95 - Q5`.**  See `amplitude.py`: below ~10% duty
    cycle that statistic does not measure the eclipse at all, it measures the
    out-of-eclipse noise, and `snr_raw = A_raw / sigma_med` is what drives
    `SNR_DETECT`, the pipeline's only exclusion.  `amplitude_q95q5` is still
    reported alongside so the change stays quantifiable at every downstream
    stage.

3.  **The routing statistic is cross-fitted.**  `theta_refined` is the minimum
    of theta over the 81-point snap grid, so routing on it would mean grading
    the optimisation with its own objective.  `theta_cross` (see
    `theta_crossfit`) snaps on one interleaved half of the cadences and scores
    theta on the other, and `characterize` routes on that.  Both are reported.

Everything else follows the spec exactly except the two theta knobs recorded in
`pdm`: n_b = 15 rather than 10, and theta averaged over 1440/n_b bin origins
rather than one arbitrary origin.  Both are reported and both are overridable.
The local snap is unchanged: at
Delta f = 1/(5T) over j = -40..+40, the diagnostic harmonic scan over
{1/3, 1/2, 1, 2, 3} which never rewrites `P_ref`, and the guarded de-alias
suggestion.
"""
from __future__ import annotations

import numpy as np

from . import pdm
from .amplitude import multiscale_ptp, q95_q5
from .pdm import FOLD_MIN_CYCLES, HARMONICS

SNR_DETECT = 3.0          # below this: no detectable variability -> excluded

# ROUTING.  Both cuts are FITTED, not inherited: see
# bench/threshold_calibration.py, which scores the routing against the
# catalogue's own physical grouping (RRab/RRcd/HADS/Cepheids/EW/EB/EA strictly
# periodic, ROT/GCAS/YSO quasi, DSCT/UV multimode or stochastic) by macro-F1.
#
# The old scheme cut theta twice, at 0.40 and 0.70.  That cannot work, because
# theta conflates NARROW with INCOHERENT: a detached eclipser is strictly
# periodic but spends most of its phase flat, so its within-bin variance is
# most of its total variance.  On the real cohort theta correlates with EA
# amplitude at Spearman -0.42, and the best possible pure-theta cuts score
# macro-F1 0.636 against 0.603 for the inherited pair.
#
# `pdm.drift` measures the property the routing actually names -- whether the
# waveform is the same in the second half of the run as in the first -- and
# cancels noise, amplitude and duty cycle by differencing against an
# interleaved control.  Routing on drift first, then on theta, scores 0.726.
# Held out on unseen objects it scores 0.724, and the optimum is a plateau
# (0.706-0.726 over d = 0.04..0.10 and c = 0.45..0.65), so neither number is
# balanced on a knife edge.
# The second cut is taken on theta at a FINE bin count, not the n_b = 15 used
# for the snap, because the two cuts ask different questions.  The snap needs
# coarse bins: it compares 81 trial periods and needs a stable per-bin variance,
# which is set by occupancy.  Characterisation asks the opposite question at a
# period already fixed -- "is there coherent structure at ANY phase scale" --
# and coarse bins cannot see a narrow one.  Measured on the calibration sample,
# median theta for stable objects:
#
#            n_b=15   n_b=200          n_b=15   n_b=200
#   EA        0.405     0.040    DSCT   0.757     0.755
#   EB        0.101     0.009    UV     0.760     0.756
#   EW        0.073     0.007    GCAS   0.655     0.650
#
# Refining the bins rescues the eclipsers, whose high theta was a resolution
# artifact, and does nothing at all for the genuinely incoherent classes.  That
# is the whole discrimination: macro-F1 0.727 at n_b=15 against 0.747 at
# "auto", with periodic F1 going 0.800 -> 0.834.
# Fitted on the real cohort (bench/threshold_calibration.py), then held: the
# optimum is a broad plateau, and the objective scores a per-class proxy in
# which each class is forced to one type.  Classes are mixtures -- EA and ROT
# legitimately split across buckets -- so these are NOT to be retuned toward
# per-class purity.  Routing is per object.
DRIFT_QUASI = 0.06        # >= : the waveform changes over the run -> quasi
THETA_COMPLEX = 0.41      # among stable objects, >= : no coherent fold at all
THETA_FINE_BINS = "auto"  # occupancy-chosen bins for the characterisation theta
THETA_CLEAN = 0.40        # RETAINED for continuity: the inherited n_b=10 cuts,
THETA_QUASI = 0.70        # reported alongside so the change stays quantifiable
ALIAS_MARGIN = 0.85
EB_SECONDARY_MIN = 0.15
EB_CLASSES = {"EA", "EB", "EW"}


# ── fold diagnostics (unchanged in definition, vectorised in implementation) ─
def string_length(t, m, P):
    """Dworetsky string length (normalised); lower = tighter fold."""
    if not (P > 0):
        return np.nan
    ph = np.mod(t, P) / P
    o = np.argsort(ph)
    ph, mm = ph[o], m[o]
    rng = mm.max() - mm.min()
    if rng <= 0:
        return np.nan
    mr = (mm - mm.min()) / rng
    dph = np.diff(np.concatenate([ph, [ph[0] + 1.0]]))
    dm = np.diff(np.concatenate([mr, [mr[0]]]))
    return float(np.sum(np.hypot(dph, dm)))


def _binned(ph, m, nbins, min_per_bin=2):
    b = np.minimum((ph * nbins).astype(np.int64), nbins - 1)
    o = np.argsort(b, kind="stable")
    bs, ms = b[o], m[o]
    ed = np.searchsorted(bs, np.arange(nbins + 1))
    med = np.full(nbins, np.nan)
    sca = np.full(nbins, np.nan)
    for i in range(nbins):
        a, z = ed[i], ed[i + 1]
        if z - a >= min_per_bin:
            v = ms[a:z]
            med[i] = np.median(v)
            sca[i] = 1.4826 * np.median(np.abs(v - med[i]))
    return med, sca


def folded_snr(t, m, P, nbins=20):
    """Peak-to-peak of the binned medians over the typical per-bin scatter."""
    if not (P > 0):
        return np.nan
    nbins = int(max(8, min(nbins, len(m) // 5)))
    med, sca = _binned(np.mod(t, P) / P, m, nbins)
    occ = np.isfinite(med)
    if occ.sum() < 4:
        return np.nan
    ptp = float(np.nanmax(med[occ]) - np.nanmin(med[occ]))
    return ptp / (float(np.nanmedian(sca[occ])) + 1e-6)


def eclipse_depth_ratio(t, m, P2, nbins=40):
    """At the doubled period, secondary/primary dip depth.  ~1 => P2 is orbital."""
    nbins = int(max(16, min(nbins, len(m) // 5)))
    med, _ = _binned(np.mod(t, P2) / P2, m, nbins)
    occ = np.isfinite(med)
    if occ.sum() < 8:
        return np.nan
    centers = (np.arange(nbins) + 0.5) / nbins
    depth = med - np.nanpercentile(med[occ], 10)
    bp = int(np.nanargmax(np.where(occ, depth, -np.inf)))
    depth_p, phi_p = float(depth[bp]), centers[bp]
    dphi = np.abs(((centers - phi_p + 0.5) % 1.0) - 0.5)
    sec = occ & (np.abs(dphi - 0.5) < 0.2)
    if not sec.any() or depth_p <= 1e-6:
        return np.nan
    bs = int(np.nanargmax(np.where(sec, depth, -np.inf)))
    return float(depth[bs] / depth_p)


# -- the out-of-sample theta ------------------------------------------------
MIN_FOLD_HALF = 50        # cadences needed in a half before cross-fitting


def theta_crossfit(t, m, P0, T, nbins=pdm.N_BINS):
    """theta at a period that was NEVER chosen using the cadences it scores.

    `theta_refined` is the MINIMUM of theta over the 81-point snap grid, and
    `characterize` then routes on it.  A referee is entitled to point out that
    the routing statistic is the optimisation objective: minimising a statistic
    and then reporting it as evidence is grading your own homework.

    Two-fold cross-fitting removes the objection by construction.  The cadences
    are split into interleaved halves -- interleaved, not sequential, so both
    halves keep the FULL baseline and therefore the identical frequency
    resolution 1/(5T).  The snap runs on one half; theta is evaluated on the
    other, which never entered the argmin.  Both directions are averaged so no
    data is wasted.

    The measured selection bias this removes is small (0.0008 in theta, against
    a 0.40 routing threshold, from the magnitude-permuted null), and switching
    the routing to this statistic moves 0.44% of objects.  It costs one extra
    snap on half-length data.  It is worth paying to make the claim unarguable.
    """
    idx = np.arange(len(t))
    A, B = idx % 2 == 1, idx % 2 == 0
    out = []
    for fit, evl in ((A, B), (B, A)):
        tf, mf, te, me = t[fit], m[fit], t[evl], m[evl]
        if (len(tf) < MIN_FOLD_HALF or len(te) < MIN_FOLD_HALF
                or mf.var() <= 0 or me.var() <= 0):
            return np.nan
        P_fit = pdm.local_refine(tf, mf, P0, T, nbins=nbins,
                                 var_tot=float(mf.var()),
                                 m_centred=mf - mf.mean())[1]
        out.append(pdm.theta(te, me, P_fit, nbins=nbins,
                             var_tot=float(me.var()),
                             m_centred=me - me.mean()))
    out = [v for v in out if np.isfinite(v)]
    return float(np.mean(out)) if out else np.nan


def characterize(row):
    """Variability TYPE: drives the S5 generative model and stratification."""
    if not np.isfinite(row["snr_amp"]) or row["snr_amp"] < SNR_DETECT:
        return "low_snr"                       # the only thing dropped
    if not row.get("foldable", True):
        return "partial_coverage"              # <2.5 cycles: time-domain path
    # ROUTE on the out-of-sample theta, never on the minimised one.
    th = row.get("theta_cross", np.nan)
    if not np.isfinite(th):
        th = row["theta_refined"]        # halves too short to cross-fit
    if not np.isfinite(th):
        return "complex"
    dr = row.get("drift", np.nan)
    tf = row.get("theta_fine", np.nan)
    if not (np.isfinite(dr) and np.isfinite(tf)):
        # too few cadences to split in time; fall back to the inherited
        # theta-only cuts rather than guessing
        return ("clean_periodic" if th < THETA_CLEAN else
                "quasi_periodic" if th < THETA_QUASI else "complex")
    if dr >= DRIFT_QUASI:
        return "quasi_periodic"          # the waveform does not repeat
    return "clean_periodic" if tf < THETA_COMPLEX else "complex"


# ── the stage ───────────────────────────────────────────────────────────────
def refine_one(t, m, e, P0, cls, T=None):
    """S1 for one object.  `t` is relative time from hygiene step 4."""
    n = len(t)
    if n < 2 or not (np.isfinite(P0) and P0 > 0):
        return None
    T = float(t[-1] - t[0]) if T is None else float(T)
    var_tot = float(m.var())
    if var_tot <= 0:
        return None
    mc = m - m.mean()                       # centred once, reused by every theta

    med_magerr = float(np.median(e))
    n_cycles = T / P0
    foldable = bool(np.isfinite(n_cycles) and n_cycles >= FOLD_MIN_CYCLES)

    amp, adet = multiscale_ptp(t, m, e, P0 if foldable else None,
                               return_detail=True)
    amp = float(amp)
    amp_q = q95_q5(t, m)
    # Detectability must be matched to the amplitude statistic.  `A / sigma_med`
    # compares an amplitude to the PER-CADENCE error, which was fine while A was
    # itself a noise width -- a flat star scores A/sigma_med ~ 3.3 under Q95-Q5,
    # so the SNR_DETECT = 3 cut was very nearly inert by construction and
    # excluded 0.7% of the cohort.  With a true amplitude the same threshold
    # means something else entirely: it would exclude 18% of the cohort,
    # including 88% of UV, 48% of YSO and 36% of DSCT, whose real amplitudes are
    # millimagnitudes but are resolved at high significance by folding 18,000
    # cadences.  The matched statistic is the amplitude over the standard error
    # of a single bin median at the scale the amplitude was measured on.
    snr_raw = amp / (med_magerr + 1e-9)          # reported, for continuity
    se = float(adet.get("se", np.nan))
    snr_amp = amp / se if np.isfinite(se) and se > 0 else np.nan

    base = {
        "P_table5": float(P0), "amplitude": amp, "amplitude_q95q5": float(amp_q),
        "median_magerr": med_magerr, "snr_raw": float(snr_raw),
        "snr_amp": float(snr_amp), "amp_scale_nbins": int(adet.get("nbins", 0)),
        "amp_bin_se": se,
        "n_points": int(n), "baseline": T, "n_cycles": float(n_cycles),
    }
    if not foldable:
        # PARTIAL coverage: cannot fold, so no theta.  The object is KEPT — the
        # model learns period from the partial rise — and S5 generates it via
        # the time-domain path rather than a template.
        return {**base, "P_refined": float(P0), "foldable": False,
                "theta_table5": np.nan, "theta_refined": np.nan,
                "theta_cross": np.nan, "theta_time": np.nan,
                "theta_ctl": np.nan, "drift": np.nan, "theta_fine": np.nan,
                "theta_x0.33": np.nan, "theta_x0.5": np.nan,
                "theta_x2": np.nan, "theta_x3": np.nan,
                "theta_argmin_factor": np.nan, "alias_suggest": "n/a(partial)",
                "string_len": np.nan, "folded_snr": np.nan,
                "eclipse_depth_ratio": np.nan, "dlogP_refine": 0.0}

    kw = dict(var_tot=var_tot, m_centred=mc)
    theta_t5 = pdm.theta(t, m, P0, **kw)
    theta_ref, P_ref = pdm.local_refine(t, m, P0, T, **kw)
    theta_cross = theta_crossfit(t, m, P0, T)

    # WAVEFORM STABILITY at the refined period: is the second half of the run
    # the same shape as the first?  This is what separates strictly periodic
    # from quasi-periodic, and unlike theta it is duty-cycle free.
    th_time, th_ctl, drift_x = pdm.drift(t, m, P_ref)
    theta_fine = pdm.theta(t, m, P_ref, nbins=THETA_FINE_BINS, **kw)

    # DIAGNOSTIC harmonic scan, locally snapped.  Reported so the fold at other
    # periods is visible, never auto-adopted: theta is biased low at integer
    # multiples, so a blind argmin drifts to 2x/3x even when P0 is right.
    theta_harm = {}
    for fac in HARMONICS:
        Pc = P0 * fac
        theta_harm[fac] = (pdm.local_refine(t, m, Pc, T, **kw)[0]
                           if 0 < Pc <= 2.0 * T else np.nan)
    argmin_fac = min((f for f in theta_harm if np.isfinite(theta_harm[f])),
                     key=lambda f: theta_harm[f], default=1.0)

    # GUARDED de-alias SUGGESTION: physical and margin-gated, never changes P_ref
    alias, depth_ratio = "none", np.nan
    th1 = theta_harm.get(1.0, theta_ref)
    if cls in EB_CLASSES:
        depth_ratio = eclipse_depth_ratio(t, m, 2.0 * P_ref)
        th2 = theta_harm.get(2.0, np.nan)
        if (np.isfinite(depth_ratio) and depth_ratio > EB_SECONDARY_MIN
                and np.isfinite(th2) and th2 < ALIAS_MARGIN * th1):
            alias = "double(EB secondary)"
    th_half = theta_harm.get(0.5, np.nan)
    if alias == "none" and np.isfinite(th_half) and th_half < ALIAS_MARGIN * th1:
        alias = "half"

    return {
        **base, "P_refined": float(P_ref), "foldable": True,
        "theta_table5": float(theta_t5), "theta_refined": float(theta_ref),
        "theta_cross": float(theta_cross),
        "theta_x0.33": float(theta_harm.get(1 / 3, np.nan)),
        "theta_x0.5": float(theta_harm.get(0.5, np.nan)),
        "theta_x2": float(theta_harm.get(2.0, np.nan)),
        "theta_x3": float(theta_harm.get(3.0, np.nan)),
        "theta_argmin_factor": float(argmin_fac), "alias_suggest": alias,
        "theta_time": float(th_time), "theta_ctl": float(th_ctl),
        "drift": float(drift_x), "theta_fine": float(theta_fine),
        "string_len": string_length(t, m, P_ref),
        "folded_snr": folded_snr(t, m, P_ref),
        "eclipse_depth_ratio": float(depth_ratio),
        "dlogP_refine": float(np.log10(P_ref / P0)),
    }
