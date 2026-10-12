"""Invariants for S2 characterization.

The char table is a description, not a filter, and every number in it is
consumed blindly by S5 or matched blindly by S4.  A silent error here does not
crash anything downstream -- it produces a synthetic population that is subtly
the wrong shape.  So the estimators are pinned against closed forms where one
exists, and the population rules are pinned against the cases they were written
for.

Run: python final_pipeline/tests/test_char.py
"""
import os, sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from final_pipeline import char                                     # noqa: E402


def _frame(**over):
    base = dict(cls="ROT", foldable=True, snr_amp=50.0, snr_raw=50.0,
                P_refined=3.0, alias_suggest="none")
    base.update(over)
    return pd.DataFrame([base])


# ── population rules (spec step 1) ──────────────────────────────────────────
def t_eclipsers_keep_half_but_never_double():
    """A half-period fold of an eclipsing binary is the correct double-humped
    morphology; a `double` suggestion is a genuinely doubled period.  The rule
    must distinguish them, and must not extend `half` to non-eclipsers."""
    keep = lambda **kw: bool(char.prior_mask(_frame(**kw)).iloc[0])
    assert keep(cls="EA", alias_suggest="half")
    assert keep(cls="EW", alias_suggest="half")
    assert not keep(cls="EA", alias_suggest="double(EB secondary)")
    assert not keep(cls="ROT", alias_suggest="half")
    assert not keep(cls="RRab", alias_suggest="half")
    return "EA/EB/EW keep 'half'; ROT and RRab do not; nobody keeps 'double'"


def t_population_rules_reject_what_they_should():
    keep = lambda **kw: bool(char.prior_mask(_frame(**kw)).iloc[0])
    assert not keep(foldable=False), "unfoldable object entered the prior"
    assert not keep(cls="UV"), "UV is not resynthesised"
    assert not keep(P_refined=0.0) and not keep(P_refined=27.5)
    assert keep(P_refined=27.0), "the cap is inclusive"
    assert not keep(snr_amp=2.99) and keep(snr_amp=3.0)
    return "unfoldable, UV, P outside (0,27], and undetected are all excluded"


def t_the_detection_gate_is_the_documented_one():
    """The gate is `snr_amp`, and switching to the spec's `snr_raw` must be a
    live option rather than a rewrite -- the deviation is only defensible while
    the parity number stays computable."""
    d = _frame(snr_amp=50.0, snr_raw=1.0)
    assert bool(char.prior_mask(d, "snr_amp").iloc[0])
    assert not bool(char.prior_mask(d, "snr_raw").iloc[0])
    return "snr_amp keeps an object snr_raw drops; both columns are selectable"


# ── step 2: the period prior ────────────────────────────────────────────────
def t_period_prior_stores_a_sample_not_an_estimator():
    rng = np.random.default_rng(0)
    P = 10 ** rng.normal(0.3, 0.4, 500)
    pr = char.period_prior(P)
    assert pr.kind == "kde" and pr.n == 500
    assert np.allclose(pr.logP, np.log10(P))
    # Scott's factor widened by exactly the documented amount.
    from scipy.stats import gaussian_kde
    assert abs(pr.bandwidth
               - gaussian_kde(np.log10(P)).factor * char.KDE_BW_WIDEN) < 1e-12
    return (f"{pr.n} samples stored verbatim; bandwidth "
            f"{pr.bandwidth:.4f} = {char.KDE_BW_WIDEN}x Scott")


def t_tiny_class_falls_back_instead_of_fitting_noise():
    pr = char.period_prior([1.0, 2.0, 3.0])
    assert pr.kind == "uniform" and not np.isfinite(pr.bandwidth)
    rng = np.random.default_rng(0)
    y = char.sample_period(pr, 10_000, rng)
    assert y.min() >= np.log10(1.0) - 1e-9 and y.max() <= np.log10(3.0) + 1e-9
    return f"n=3 (<{char.MIN_KDE}) gives a uniform prior confined to the observed range"


def t_drawn_periods_reproduce_the_real_distribution():
    """The prior exists to be sampled, so the round trip is the real test."""
    rng = np.random.default_rng(1)
    P = 10 ** rng.normal(0.3, 0.45, 3000)
    pr = char.period_prior(P)
    y = char.sample_period(pr, 200_000, rng)
    dm = abs(np.median(y) - np.median(np.log10(P)))
    ds = np.std(y) / np.std(np.log10(P))
    assert dm < 0.02, dm
    assert 1.0 < ds < 1.20, ds
    return (f"median reproduced to {dm:.4f} dex; spread {ds:.3f}x the real one "
            "-- wider, which is what the widened bandwidth is for")


def t_widening_the_bandwidth_does_not_fill_in_a_gap():
    """The cost of `KDE_BW_WIDEN`, bounded.

    Widening Scott's rule is what lets a draw sit off the catalogue pile-up, but
    over-widening would smear a genuinely bimodal class into one broad hump and
    invent periods no real object of that class has.  ROT and GCAS have decade-
    wide, structured log-P distributions, so this is not a hypothetical.  The
    planted valley must survive.
    """
    rng = np.random.default_rng(7)
    P = 10 ** np.concatenate([rng.normal(-0.5, 0.12, 1500),
                              rng.normal(0.8, 0.12, 1500)])
    y = char.sample_period(char.period_prior(P), 200_000, rng)
    h, edges = np.histogram(y, bins=60, range=(-1.2, 1.5), density=True)
    mid = 0.5 * (edges[:-1] + edges[1:])
    peak_lo = h[np.argmin(np.abs(mid + 0.5))]
    peak_hi = h[np.argmin(np.abs(mid - 0.8))]
    valley = h[np.argmin(np.abs(mid - 0.15))]
    assert valley < 0.5 * min(peak_lo, peak_hi), (valley, peak_lo, peak_hi)
    return (f"two modes 1.3 dex apart stay separated: valley density "
            f"{valley:.3f} against peaks {peak_lo:.3f} / {peak_hi:.3f}")


# ── step 3: A|P ─────────────────────────────────────────────────────────────
def t_ap_intercept_is_median_anchored_not_least_squares():
    """The whole point of the anchoring: on a skewed-residual class the LS
    intercept under-predicts the amplitude median, and synthesis would then
    generate a class systematically too faint."""
    rng = np.random.default_rng(2)
    y = rng.uniform(-1, 1, 4000)
    a = 0.5 * y - 1.0 + rng.exponential(1.5, 4000)     # strongly skewed residuals
    rel = char.ap_relation(10 ** y, 10 ** a)
    pred = rel.slope * np.median(y) + rel.intercept
    ls_c = np.polyfit(y, a, 1)[1]
    assert abs(pred - np.median(a)) < 1e-9, (pred, np.median(a))
    assert abs(ls_c - np.median(a)) > 0.1, "test is vacuous: LS was already centred"
    return (f"anchored intercept reproduces the amplitude median exactly; the "
            f"least-squares intercept misses it by {abs(ls_c-np.median(a)):.3f} dex")


def t_ap_recovers_a_known_slope():
    rng = np.random.default_rng(3)
    y = rng.uniform(-1.5, 1.0, 3000)
    a = -0.43 * y - 0.8 + rng.normal(0, 0.2, 3000)
    rel = char.ap_relation(10 ** y, 10 ** a)
    assert abs(rel.slope + 0.43) < 0.02, rel.slope
    assert abs(rel.scatter - 0.2) < 0.02, rel.scatter
    return f"slope {rel.slope:+.4f} of a planted -0.43; scatter {rel.scatter:.4f} of 0.20"


def t_degenerate_class_gets_a_flat_relation_not_a_crash():
    rel = char.ap_relation([2.0] * 20, [0.1] * 20)     # no period range at all
    assert rel.slope == 0.0 and np.isfinite(rel.intercept)
    return f"zero period range gives slope 0 at the median amplitude ({rel.intercept:.3f} dex)"


# ── step 7: the outlier rate ────────────────────────────────────────────────
def t_outlier_rate_counts_glitches_and_ignores_eclipses():
    """The load-bearing property: an eclipser must not be charged an
    instrumental glitch rate for its own eclipses, or S5 will sprinkle spurious
    single-point kicks into every synthetic EA in proportion to its eclipse."""
    rng = np.random.default_rng(4)
    n = 12000
    t = np.arange(n) * (2.0 / 1440.0)
    quiet = -11.0 + rng.normal(0, 0.002, n)

    ecl = quiet.copy()
    ph = (t / 2.5) % 1.0
    ecl[(ph < 0.02) | (ph > 0.98)] += 0.30            # a run of cadences

    spiked = quiet.copy()
    idx = rng.choice(n, 120, replace=False)           # 1.0%, isolated
    spiked[idx] += 0.30

    f_quiet = char.outlier_frac(t, quiet)
    f_ecl = char.outlier_frac(t, ecl)
    f_spike = char.outlier_frac(t, spiked)
    assert f_ecl < 3 * max(f_quiet, 1e-4), (f_quiet, f_ecl)
    assert f_spike > 0.005, f_spike
    return (f"quiet {100*f_quiet:.3f}%, same star with a 4%-duty eclipse "
            f"{100*f_ecl:.3f}% (not charged), same star with 1% isolated "
            f"spikes {100*f_spike:.3f}% (charged)")


# ── step 6: skew, held ready for S3 ─────────────────────────────────────────
def t_template_skew_is_zero_for_a_symmetric_shape():
    grid = (np.arange(400) + 0.5) / 400
    sym = np.cos(2 * np.pi * grid)                    # even about its peak
    saw = -((grid + 0.5) % 1.0)                       # hard sawtooth
    s_sym, s_saw = char.template_skew(sym, grid), char.template_skew(saw, grid)
    assert s_sym < 0.01, s_sym
    assert s_saw > 0.10, s_saw
    return f"symmetric shape gives {s_sym:.4f}, a sawtooth {s_saw:.4f}"


def t_unfilled_columns_are_declared_not_omitted():
    """Every column S4 or S5 will read must be present, and each must either
    carry a value or say what it is waiting for.  A missing column reads as an
    oversight; a silently back-filled one is worse.

    `asym_med` was NaN until S3 existed and is now filled from THIS pipeline's
    templates -- never from the frozen pipeline's, which were fitted on
    5-sigma-MAD-clipped photometry that empties the eclipse window of 12% of EA
    and 16% of EB.  The four paint knobs are NaN by design until S5 runs, so the
    check is that they move together: all unset, or all set to a value in range.
    Asserting they stay NaN -- which this test used to do -- turns a successful
    calibration into a test failure."""
    from final_pipeline.config import OUTPUT_ROOT
    from final_pipeline.calibrate import ETA_GRID, RED_GRID
    C_ETA_MAX, C_RED_MAX = ETA_GRID[-1], RED_GRID[-1]
    f = OUTPUT_ROOT / "char_table.parquet"
    if not f.exists():
        return "SKIP (run stages/s2_characterize.py first)"
    ct = pd.read_parquet(f)
    knobs = ["drift_amp", "red_frac", "phase_drift", "beat_scale",
             "red_tau_frac", "knob_het"]
    assert {"asym_med", "asym_iqr", "asym_source"} <= set(ct.columns)
    assert set(knobs) <= set(ct.columns), sorted(set(knobs) - set(ct.columns))
    set_ = {k: int(ct[k].notna().sum()) for k in knobs}
    assert len(set(set_.values())) == 1, set_          # all, or none
    if set_["red_frac"]:
        assert set_["red_frac"] == len(ct), set_
        b = ct.set_index("cls")
        assert (b.drift_amp.between(0.0, C_ETA_MAX).all()
                and b.red_frac.between(0.0, C_RED_MAX).all()), b[knobs].to_dict()
        # tau is a FRACTION of the baseline: 1.0 would be a single slow ramp
        assert b.red_tau_frac.between(1e-4, 1.0).all(), b.red_tau_frac.to_dict()
    assert len(ct) == 11 and "UV" not in set(ct.cls)
    filled = int(ct.asym_med.notna().sum())
    a = ct.set_index("cls").asym_med
    if filled:
        assert ct.loc[ct.asym_med.notna(), "asym_source"].str.contains("S3").all()
        # Pulsators are lopsided, eclipsers are not.  A sign error here would
        # warp every synthetic fold of every class the wrong way.
        assert a["RRcd"] > 0.10 and a["Cepheids"] > 0.10, a.to_dict()
        assert a["EW"] < 0.03 and a["EA"] < 0.03, a.to_dict()
    return (f"{len(ct)} classes, UV dropped; asym filled for {filled} from S3 "
            f"(RRcd {a.get('RRcd'):.3f} lopsided vs EW {a.get('EW'):.3f} even); "
            "drift_amp/red_frac still NaN for S4")


if __name__ == "__main__":
    fails = 0
    for name, fn in sorted(globals().items()):
        if not name.startswith("t_"):
            continue
        try:
            print(f"PASS  {name[2:]:46s}  {fn()}")
        except AssertionError as exc:
            fails += 1
            print(f"FAIL  {name[2:]:46s}  {exc}")
    print("\nall passed" if not fails else f"\n{fails} FAILED")
    sys.exit(1 if fails else 0)
