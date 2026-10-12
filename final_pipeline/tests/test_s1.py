"""Invariants for S1: PDM theta, the local snap, and the raw amplitude.

Run: python final_pipeline/tests/test_s1.py
"""
import os, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from final_pipeline import pdm, s1                                  # noqa: E402
from final_pipeline.amplitude import (multiscale_ptp, q95_q5,       # noqa: E402
                                      binned_ptp, peak_to_peak)

CAD = 2.0 / 1440.0


def _lc(n=18000, P=2.3, shape="sine", amp=0.20, duty=0.05, noise=0.003, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n) * CAD
    ph = np.mod(t, P) / P
    if shape == "sine":
        sig = 0.5 * amp * np.sin(2 * np.pi * ph)
    elif shape == "flat":
        sig = np.zeros(n)
    else:
        d = np.abs(((ph - 0.5 + 0.5) % 1.0) - 0.5)
        sig = amp * (d <= duty / 2.0 if shape == "box"
                     else np.clip(1.0 - 2.0 * d / duty, 0.0, None))
    return t, -11.0 + sig + rng.normal(0, noise, n), np.full(n, noise)


# ── PDM ─────────────────────────────────────────────────────────────────────
def t_theta_matches_reference():
    """The bincount form must equal the reference's per-bin loop."""
    if os.environ.get("TESS_REPRO_CODE"):            # frozen reference tree
        sys.path.insert(0, os.environ["TESS_REPRO_CODE"])
    try:
        from tess_repro.datasets.period_refine import theta_pdm
    except ImportError:
        return "skipped: set TESS_REPRO_CODE to the frozen reference tree"
    worst = 0.0
    for seed in range(6):
        t, m, e = _lc(n=6000, seed=seed)
        V = float(m.var())
        for P in (2.3, 1.15, 4.6, 0.77):
            worst = max(worst, abs(pdm.theta(t, m, P, var_tot=V,
                                             nbins=10, align=1)
                                   - theta_pdm(t, m, P, var_tot=V)))
    assert worst < 1e-10, worst
    # The PRODUCTION defaults deliberately differ on two axes: n_b = 15 rather
    # than the spec's 10, and theta averaged over 1440/n_b bin origins rather
    # than the single arbitrary origin the reference uses.  `nbins=10, align=1`
    # must still reproduce the reference exactly, and it does.
    drift = abs(pdm.theta(t, m, 2.3, var_tot=V)
                - pdm.theta(t, m, 2.3, var_tot=V, nbins=10, align=1))
    assert pdm.N_BINS == 15 and pdm.n_align(15) == 96
    return (f"max |theta - theta_ref| = {worst:.2e} over 24 evaluations at "
            f"nbins=10, align=1; production (n_b=15, 96 origins) differs "
            f"by {drift:.2e}")


def t_theta_is_low_at_the_true_period():
    t, m, e = _lc()
    V = float(m.var())
    good = pdm.theta(t, m, 2.3, var_tot=V)
    bad = pdm.theta(t, m, 2.3 * 1.317, var_tot=V)
    assert good < 0.05 and bad > 0.5, (good, bad)
    return f"theta = {good:.4f} at P, {bad:.4f} at a wrong period"


def t_refine_grid_matches_the_spec():
    """f_j = 1/P0 + j/(5T), j = -40..+40, non-positive frequencies dropped."""
    P0, T = 2.3, 27.0
    Ps = pdm.refine_grid(P0, T)
    f = 1.0 / Ps
    assert len(Ps) == 81
    assert abs(np.median(np.diff(np.sort(f))) - 1.0 / (5 * T)) < 1e-12
    assert abs(f.mean() - 1.0 / P0) < 1e-12
    half_width = (f.max() - 1.0 / P0)
    assert abs(half_width - 8.0 / T) < 1e-12
    return f"81 trial frequencies, spacing 1/(5T), half-width 8/T"


def t_refine_finds_a_displaced_period():
    """Snap a period offset by grid steps back onto the truth."""
    P_true = 2.3
    t, m, e = _lc(P=P_true, shape="vee", duty=0.30, seed=2)
    T = float(t[-1] - t[0])
    P0 = 1.0 / (1.0 / P_true + 6.0 / (5 * T))       # 6 grid steps off
    th, P_ref = pdm.local_refine(t, m, P0, T)
    assert abs(np.log10(P_ref / P_true)) < 1e-9, P_ref
    return (f"P0 off by {1e2*abs(P0/P_true-1):.3f}% -> exact, theta {th:.4f}")


def t_averaging_bin_origins_rescues_ten_bins():
    """Most of the "n_b = 10 is too coarse" failure was bin ALIGNMENT, not
    resolution.

    A 6%-duty V eclipse at n_b = 10 was the pipeline's standing counter-example:
    theta ~ 0.81 at the true period, routed "complex", and the snap locking onto
    ~2P.  But theta at fixed n_b depends on where the bin edges fall, and an
    eclipse straddling an edge is split across two bins and inflates both.
    Averaging theta over 1440/n_b origins removes that free parameter.  With it,
    the same curve snaps exactly at n_b = 10, and the single-origin statistic is
    what fails.  See bench/alignment.py.
    """
    P_true = 2.3
    t, m, e = _lc(P=P_true, shape="vee", duty=0.06, seed=2)
    T = float(t[-1] - t[0])
    P0 = 1.0 / (1.0 / P_true + 6.0 / (5 * T))
    th1, P1 = pdm.local_refine(t, m, P0, T, nbins=10, align=1)
    tha, Pa = pdm.local_refine(t, m, P0, T, nbins=10)
    assert abs(np.log10(P1 / P_true)) > 0.2, "the single-origin failure has changed"
    assert abs(np.log10(Pa / P_true)) < 1e-9, f"averaged snap still wrong: {Pa}"
    return (f"n_b=10 single origin: theta {th1:.3f}, P off by "
            f"{1e2*abs(P1/P_true-1):.1f}%  |  averaged over 144 origins: "
            f"theta {tha:.3f}, exact")


def t_alignment_average_is_exact_and_free():
    """The averaged theta must equal the literal shift-the-origin loop, and the
    regroup trick must not cost anything."""
    t, m, e = _lc(P=2.3, shape="vee", duty=0.03, seed=5)
    nb, P = 10, 2.3
    S = pdm.n_align(nb)
    mc, V = m - m.mean(), float(m.var())
    naive = []
    for k in range(S):
        ph = np.mod(np.mod(t, P) / P - k / (nb * S), 1.0)
        b = np.minimum((ph * nb).astype(np.int64), nb - 1)
        n = np.bincount(b, minlength=nb).astype(float)
        s1 = np.bincount(b, weights=mc, minlength=nb)
        s2 = np.bincount(b, weights=mc * mc, minlength=nb)
        u = n >= 2
        naive.append((s2[u] - s1[u] ** 2 / n[u]).sum() / (n[u] - 1).sum() / V)
    fast = pdm.theta(t, m, P, nbins=nb, var_tot=V, m_centred=mc)
    d = abs(fast - float(np.mean(naive)))
    assert d < 1e-12, d
    assert S == 144 and pdm.n_align(50) == 29 and pdm.n_align(200) == 7
    return (f"{S} origins, |fast - naive| = {d:.1e}; "
            f"n_align: 10->144, 50->29, 200->7")


def t_no_subsample_and_deterministic():
    """S1 must be a pure function of the cleaned curve: no RNG anywhere."""
    t, m, e = _lc(shape="vee", seed=4)
    a = s1.refine_one(t, m, e, 2.3, "EA")
    b = s1.refine_one(t, m, e, 2.3, "EA")
    assert a["n_points"] == len(t), "the full curve must be used"
    assert all(np.isclose(a[k], b[k], equal_nan=True) for k in a
               if isinstance(a[k], float))
    return f"identical on repeat, all {len(t):,} cadences used"


# ── amplitude ───────────────────────────────────────────────────────────────
def t_incumbent_is_blind_to_low_duty():
    """Documents the motivation as an executable fact, not a claim.

    The precise claim is not "Q95-Q5 understates" but "Q95-Q5 does not measure
    the eclipse at all": on a 1%-duty eclipse it returns the out-of-eclipse
    noise width, the same number it returns with no eclipse present.
    """
    t, m, e = _lc(shape="box", amp=0.20, duty=0.01, noise=0.003, seed=1)
    t0, m0, _ = _lc(shape="flat", noise=0.003, seed=1)
    got, null = q95_q5(t, m), q95_q5(t0, m0)
    assert abs(got - null) < 0.05 * null, (got, null)
    assert got < 0.06 * 0.20, got
    return (f"Q95-Q5 returns {got:.5f} on a 0.2000 mag 1%-duty eclipse and "
            f"{null:.5f} on no eclipse at all — within "
            f"{100*abs(got-null)/null:.1f}% of each other")


def t_multiscale_recovers_low_duty():
    out = []
    for duty in (0.002, 0.01, 0.05, 0.30):
        t, m, e = _lc(shape="box", amp=0.20, duty=duty, noise=0.003, seed=1)
        r = multiscale_ptp(t, m, e, 2.3) / 0.20
        assert 0.85 < r < 1.20, (duty, r)
        out.append(f"{duty:g}:{r:.3f}")
    return "recovered/true at duty " + " ".join(out)


def t_flat_star_returns_zero():
    """The null. Q95-Q5 reports the noise width; the estimator must not."""
    for seed in range(4):
        t, m, e = _lc(shape="flat", noise=0.003, seed=seed)
        a = multiscale_ptp(t, m, e, 2.3)
        assert a < 0.1 * 0.003, a
    t, m, e = _lc(shape="flat", noise=0.003, seed=0)
    return (f"multiscale = {multiscale_ptp(t,m,e,2.3):.2e} mag where "
            f"Q95-Q5 = {q95_q5(t,m):.5f} ({q95_q5(t,m)/0.003:.2f} sigma)")


def t_single_outlier_cannot_set_the_amplitude():
    t, m, e = _lc(shape="box", amp=0.20, duty=0.05, seed=6)
    m2 = m.copy()
    m2[len(m) // 3] += 5.0                       # one absurd cadence
    a, b = multiscale_ptp(t, m, e, 2.3), multiscale_ptp(t, m2, e, 2.3)
    assert abs(b - a) < 0.02 * a, (a, b)
    ptp = peak_to_peak(t, m2)
    return (f"a +5 mag outlier moves multiscale by {100*abs(b-a)/a:.3f}%; "
            f"max-min reports {ptp:.3f}")


def t_amplitude_needs_no_period_when_unfoldable():
    t, m, e = _lc(shape="vee", duty=0.08, seed=7)
    a, d = multiscale_ptp(t, m, e, None, return_detail=True)
    assert d["used"].startswith("time") and a > 0
    return f"falls back to the time model, A = {a:.4f} mag"


def t_detection_statistic_is_matched():
    """A flat star must not be detectable, a millimag pulsator must be.
    `snr_raw = A/sigma_med` fails the second; `snr_amp` is what characterize
    uses."""
    t, m, e = _lc(shape="flat", noise=0.003, seed=3)
    flat = s1.refine_one(t, m, e, 2.3, "ROT")
    t, m, e = _lc(shape="sine", amp=0.0015, noise=0.003, seed=3)
    faint = s1.refine_one(t, m, e, 2.3, "DSCT")
    assert s1.characterize(flat) == "low_snr", flat["snr_amp"]
    assert s1.characterize(faint) != "low_snr", faint["snr_amp"]
    return (f"flat star snr_amp {flat['snr_amp']:.2f} -> low_snr; "
            f"0.0015 mag sinusoid under 0.003 mag noise snr_amp "
            f"{faint['snr_amp']:.1f} -> detected "
            f"(its snr_raw is only {faint['snr_raw']:.2f})")


def t_routing_is_not_graded_by_its_own_objective():
    """`characterize` must route on the cross-fitted theta, not the minimised
    one, and the cross-fit must be honest: on a curve with NO signal it must
    not inherit the winner's curse of the 81-point argmin."""
    t, m, e = _lc(shape="sine", amp=0.05, noise=0.004, seed=11)
    r = s1.refine_one(t, m, e, 2.3, "ROT")
    assert np.isfinite(r["theta_cross"]), "cross-fit did not run"
    # real signal: the held-out theta must agree with the in-sample one
    assert abs(r["theta_cross"] - r["theta_refined"]) < 0.05, (
        f"{r['theta_cross']:.4f} vs {r['theta_refined']:.4f}")
    # pure noise: the argmin of 81 must not manufacture periodicity out of sample
    rng = np.random.default_rng(0)
    tn = t
    mn = rng.normal(0.0, 0.004, len(t))
    thc = s1.theta_crossfit(tn, mn, 2.3, float(tn[-1] - tn[0]))
    thr = pdm.local_refine(tn, mn, 2.3, float(tn[-1] - tn[0]))[0]
    assert thc > thr, f"cross-fit {thc:.4f} not above in-sample {thr:.4f}"
    assert thc > 0.95, f"noise scored theta_cross {thc:.4f}, should be ~1"
    # and characterize must never read the MINIMISED theta: a row whose
    # out-of-sample statistics both say "no coherent fold" must route complex
    # however good theta_refined looks
    forced = dict(r, theta_refined=0.001, theta_cross=0.95, theta_fine=0.95,
                  drift=0.0)
    assert s1.characterize(forced) == "complex", "routing still uses theta_refined"
    return (f"signal: cross {r['theta_cross']:.4f} ~ refined "
            f"{r['theta_refined']:.4f}; noise: refined {thr:.4f} -> cross "
            f"{thc:.4f} (curse removed); routing reads theta_cross")


def t_drift_measures_shape_change_not_duty_cycle():
    """`pdm.drift` must fire on a waveform that CHANGES over the run and stay
    silent on one that is merely narrow.

    This is the property `characterize` names and theta cannot measure: on the
    real cohort theta correlates with EA amplitude at Spearman -0.42, because a
    detached eclipser spends most of its phase flat.  drift differences the
    time-split against an interleaved control, so noise, amplitude and duty
    cycle cancel and only non-repetition survives.
    """
    rng = np.random.default_rng(3)
    T, P = 27.0, 2.3
    t = np.sort(rng.uniform(0, T, 8000))
    n = rng.normal(0, 0.01, t.size)
    stable = 0.1 * np.sin(2 * np.pi * t / P)
    narrow = np.where(np.mod(t, P) / P < 0.03, 0.3, 0.0)
    modulated = 0.1 * (1 - 0.9 * t / T) * np.sin(2 * np.pi * t / P)
    deepening = np.where(np.mod(t, P) / P < 0.03, 0.3 * (0.3 + t / T), 0.0)
    d = {k: pdm.drift(t, v + n, P)[2] for k, v in
         dict(stable=stable, narrow=narrow, modulated=modulated,
              deepening=deepening).items()}
    assert d["stable"] < 0.01, d
    assert d["narrow"] < 0.01, d          # narrow but strictly repeating
    assert d["modulated"] > s1.DRIFT_QUASI, d
    assert d["deepening"] > s1.DRIFT_QUASI, d
    th_narrow = pdm.theta(t, narrow + n, P)
    return (f"stable {d['stable']:+.4f}, narrow {d['narrow']:+.4f} (its theta "
            f"is {th_narrow:.3f}), amplitude-modulated {d['modulated']:+.4f}, "
            f"deepening eclipse {d['deepening']:+.4f}")


def t_routing_rescues_the_narrow_eclipser():
    """A narrow eclipser is strictly periodic and must route clean_periodic,
    even though its theta at the snap's bin count says otherwise."""
    rng = np.random.default_rng(0)
    T, P = 27.0, 2.3
    t = np.sort(rng.uniform(0, T, 8000))
    e = np.full(t.size, 0.01)
    m = -11.0 + np.where(np.mod(t, P) / P < 0.03, 0.3, 0.0) + rng.normal(0, .01, t.size)
    r = s1.refine_one(t, m, e, P, "EA", T=T)
    assert s1.characterize(r) == "clean_periodic", r
    assert r["theta_cross"] > s1.THETA_COMPLEX, "the coarse theta no longer fails"
    assert r["theta_fine"] < s1.THETA_COMPLEX, r["theta_fine"]
    return (f"theta at n_b={pdm.N_BINS} is {r['theta_cross']:.3f} (would route "
            f"complex); theta at fine bins is {r['theta_fine']:.3f} and drift "
            f"is {r['drift']:+.4f} -> clean_periodic")


if __name__ == "__main__":
    fails = 0
    for name, fn in sorted(globals().items()):
        if not name.startswith("t_"):
            continue
        try:
            print(f"PASS  {name[2:]:34s}  {fn()}")
        except AssertionError as exc:
            fails += 1
            print(f"FAIL  {name[2:]:34s}  {exc}")
    print("\nall passed" if not fails else f"\n{fails} FAILED")
    sys.exit(1 if fails else 0)
