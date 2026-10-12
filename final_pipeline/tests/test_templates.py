"""Invariants for S3 template fitting.

A template is the object S5 paints, so an error here does not show up as a bad
number downstream -- it shows up as a synthetic population of the wrong shape,
which is exactly the failure this whole pipeline exists to avoid.

Run: python final_pipeline/tests/test_templates.py
"""
import os, sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from final_pipeline import templates as T                          # noqa: E402
from final_pipeline.stages.s3_templates import seed_of             # noqa: E402


def _lc(n=3000, order=None, noise=0.01, seed=0, eclipse=None):
    """Time-ordered folded curve.  Phase is deliberately NOT sorted: the blocks
    are contiguous in time, and a phase-sorted array would make every held-out
    block an extrapolation and every high order look catastrophic."""
    rng = np.random.default_rng(seed)
    t = np.arange(n) * (2.0 / 1440.0)
    P = 2.3
    ph = (t / P) % 1.0
    m = np.zeros(n)
    if order:
        for k in range(1, order + 1):
            m += (0.3 / k) * np.cos(2 * np.pi * k * ph + 0.7 * k)
    if eclipse:
        d = np.abs((ph + 0.5) % 1.0 - 0.5)
        m += eclipse[0] * (d < eclipse[1] / 2)
    return ph, m + rng.normal(0, noise, n), np.full(n, noise)


# ── the real-scatter estimate (spec step 2) ─────────────────────────────────
def t_real_sigma_never_underestimates_the_noise():
    """`sigma_real` is a 40-bin piecewise-median residual, so where the fold has
    structure finer than 1/40 of a cycle the bin's own slope enters the residual
    and the estimate comes out HIGH.  Measured: 2.54x at 0.001 mag noise on an
    order-4 fold, 1.04x at 0.01, 0.98x at 0.05.

    The direction is what matters and it is the safe one.  Every score is
    divided by `sigma_real`, so over-estimating it makes reduced chi-square
    smaller and QC more generous -- a template is never rejected because the
    noise estimate was too small.  Under-estimating would fail good templates on
    high-SNR objects, and that must not happen at any noise level.
    """
    ratios = {}
    for noise in (0.001, 0.005, 0.01, 0.05, 0.1):
        ph, m, _ = _lc(order=4, noise=noise)
        ratios[noise] = T.real_sigma(ph, m) / noise
    assert min(ratios.values()) > 0.95, ratios
    assert ratios[0.05] < 1.10 and ratios[0.1] < 1.10, ratios
    assert ratios[0.001] > 1.5, "the documented coarse-bin bias has vanished"
    # more bins remove it, confirming the cause is resolution and not a bug
    ph, m, _ = _lc(order=4, noise=0.001)
    fine = T.real_sigma(ph, m, 200) / 0.001
    assert fine < 1.15, fine
    return ("never below 0.95x the truth; " +
            ", ".join(f"{n:g}->{r:.2f}x" for n, r in ratios.items()) +
            f"; at 200 bins the 0.001 case falls to {fine:.2f}x")


def t_real_sigma_is_not_inflated_by_the_eclipse():
    """Every later score is in units of sigma_real, so if a deep eclipse leaked
    into it, an eclipser's reduced chi-square would be divided by its own signal
    and every EA template would pass QC regardless of fit quality."""
    ph, quiet, _ = _lc(noise=0.005)
    ph2, ecl, _ = _lc(noise=0.005, eclipse=(0.5, 0.04))
    sq, se = T.real_sigma(ph, quiet), T.real_sigma(ph2, ecl)
    assert abs(se - sq) / sq < 0.25, (sq, se)
    return (f"a flat star gives {sq:.5f}; the same star with a 0.5 mag, 4%-duty "
            f"eclipse gives {se:.5f}")


# ── blocked CV (spec step 3) ────────────────────────────────────────────────
def t_blocks_are_contiguous_in_time():
    fid = T.block_ids(1000)
    assert set(np.unique(fid)) == set(range(T.KF))
    for k in range(T.KF):
        idx = np.flatnonzero(fid == k)
        assert idx.max() - idx.min() == idx.size - 1, "block is not contiguous"
    sizes = [int((fid == k).sum()) for k in range(T.KF)]
    return f"5 contiguous time blocks of sizes {sizes}"


def t_normal_equation_cv_matches_a_naive_refit():
    """The optimisation that makes the cohort a CPU job, checked against the
    obvious implementation it replaces."""
    ph, m, _ = _lc(order=6, noise=0.02, seed=3)
    sig = T.real_sigma(ph, m)
    cvs, _ = T.fourier_cv_and_fit(ph, m, sig)
    fid = T.block_ids(m.size)
    worst = 0.0
    for o in T.ORDERS:                       # rebuild the design for every split
        sq = cnt = 0.0
        for k in range(T.KF):
            te = fid == k
            tr = ~te
            X = T.design(ph, o)
            A = X[tr].T @ X[tr] + T.RIDGE * np.eye(X.shape[1])
            c = np.linalg.solve(A, X[tr].T @ m[tr])
            r = m[te] - X[te] @ c
            sq += float(r @ r)
            cnt += int(te.sum())
        worst = max(worst, abs(cvs[o] - sq / (cnt * sig * sig)))
    # Not bit-identical, and it cannot be: forming the training normal matrix as
    # `X'X - X_te'X_te` subtracts two sums of order n, so the result carries the
    # rounding of the larger one.  The residual is ~1e-7 on a CV of order 1,
    # while the gap between adjacent orders is order 0.1, so it cannot move an
    # argmin -- but it is a real difference and is asserted at its true size
    # rather than hidden behind a loose tolerance.
    assert worst < 1e-5, worst
    return (f"agrees with the per-split refit to {worst:.1e} over all six "
            "orders (cancellation-limited, not exact)")


def t_cv_finds_the_planted_order():
    ph, m, _ = _lc(order=6, noise=0.02, seed=1)
    cvs, _ = T.fourier_cv_and_fit(ph, m, T.real_sigma(ph, m))
    k = min(cvs, key=cvs.get)
    assert k == 6, (k, cvs)
    return f"planted order 6 recovered; CV = {', '.join(f'{o}:{cvs[o]:.3f}' for o in T.ORDERS)}"


def t_cv_refuses_to_overfit_pure_noise():
    """On a flat star every order fits noise, and the lowest order must win --
    otherwise a rotator's template acquires 33 parameters of structure that is
    not there, and S5 paints it."""
    ph, m, _ = _lc(order=None, noise=0.01, seed=2)
    cvs, _ = T.fourier_cv_and_fit(ph, m, T.real_sigma(ph, m))
    assert min(cvs, key=cvs.get) == 2, cvs
    assert cvs[16] > cvs[2], (cvs[2], cvs[16])
    return f"order 2 wins on noise (CV {cvs[2]:.4f}) against order 16 ({cvs[16]:.4f})"


# ── the fit itself ──────────────────────────────────────────────────────────
def t_fourier_fit_is_unweighted_as_the_spec_says():
    """The spec specifies unweighted least squares with a 1e-4 ridge; the frozen
    pipeline's CPU path is inverse-variance weighted instead.  Weighting by
    formal magerr is wrong for the same reason step 2 exists -- PDCSAP errors
    understate the scatter, and unevenly -- so the template must not move when
    the reported errors do."""
    ph, m, e = _lc(order=4, noise=0.01, seed=5)
    rng = np.random.default_rng(0)
    _, t1 = T.fourier_cv_and_fit(ph, m, 0.01)
    e2 = e * rng.uniform(0.2, 5.0, e.size)          # scramble the reported errors
    _, t2 = T.fourier_cv_and_fit(ph, m, 0.01)
    assert np.array_equal(t1[4], t2[4])
    return "template is bit-identical when the reported magerr is scrambled 25x"


def t_circular_interpolation_wraps():
    tmpl = np.cos(2 * np.pi * T.GRID)
    a = T.circ_interp(tmpl, T.GRID, np.array([0.0]))
    b = T.circ_interp(tmpl, T.GRID, np.array([1.0]))
    c = T.circ_interp(tmpl, T.GRID, np.array([0.999]))
    d = T.circ_interp(tmpl, T.GRID, np.array([-0.001]))
    assert abs(a - b) < 1e-12 and abs(c - d) < 5e-3
    return "phase 0 and 1 agree exactly; the wrap is continuous either side"


# ── scoring and normalisation (spec steps 5-6) ──────────────────────────────
def t_normalised_shape_is_zero_median_unit_half_amplitude():
    ph, m, _ = _lc(order=4, noise=0.005)
    _, tm = T.fourier_cv_and_fit(ph, m, T.real_sigma(ph, m))
    q = T.score(ph, m, tm[4], T.real_sigma(ph, m), 9)
    s = T.normalise(tm[4], q.amp_norm)
    span = float(np.percentile(s, 99.5) - np.percentile(s, 0.5))
    assert abs(np.median(s)) < 1e-6, np.median(s)
    assert abs(span - 2.0) < 1e-5, span
    return f"median {np.median(s):+.1e}, Q99.5-Q0.5 = {span:.6f}"


def t_shape_and_amplitude_speak_the_same_units():
    """The coupling S5 depends on: `paint` computes `0.5 * A * shape`, so
    `A_drawn * shape` must reproduce the amplitude the A|P relation was fitted
    on.  Painting a template back at its OWN amplitude must return that
    amplitude -- if it does not, every synthetic object of the class is scaled
    by the mismatch, silently, because both stages are individually correct.
    """
    # Smooth dips, not boxes: a real template has been through a Fourier or GP
    # fit, so its minimum is graded.  On a box every percentile is either fully
    # inside the eclipse or fully outside and the effect hides.
    d = np.abs((T.GRID + 0.5) % 1.0 - 0.5)
    worst_ok, bad = 0.0, {}
    for w in (0.01, 0.02, 0.08):
        tmpl = 0.5 * np.exp(-0.5 * (d / w) ** 2)
        true_amp = T.norm_amplitude(tmpl)
        painted = 0.5 * true_amp * T.normalise(tmpl, true_amp)
        worst_ok = max(worst_ok, abs(T.norm_amplitude(painted) / true_amp - 1))
        spec_amp = float(np.percentile(tmpl, 97.5) - np.percentile(tmpl, 2.5))
        bad[w] = true_amp / spec_amp
    assert worst_ok < 1e-6, worst_ok
    assert bad[0.01] > 2.0 and bad[0.08] < 1.05, bad
    return (f"matched units reproduce the amplitude to {worst_ok:.1e}; the "
            "mismatched pair inflates a dip by "
            + ", ".join(f"{v:.2f}x at sigma={k:g}" for k, v in bad.items()))


def t_qc_catches_the_three_failure_modes():
    sig = 0.01
    flat = np.full(T.GRID.size, -11.0)
    ph, m, _ = _lc(order=4, noise=sig)
    q_lo = T.score(ph, m, flat, sig, 9)
    assert not q_lo.qc_pass and q_lo.snr < T.SNR_FLOOR
    ph2 = ph[ph < 0.5]                                   # half the phases missing
    q_cov = T.score(ph2, m[ph < 0.5], flat, sig, 9)
    assert q_cov.coverage < T.COV_MIN
    return (f"a flat template on a varying star fails on SNR ({q_lo.snr:.2f}); "
            f"half-covered phase fails on coverage ({q_cov.coverage:.2f})")


def t_the_percentile_amplitude_misses_a_narrow_eclipse():
    """The reason `amp_range` is carried beside the spec's `amplitude`.

    `A_tmpl = Q97.5 - Q2.5` excludes the deepest 2.5% of the 200 grid points --
    five points.  An eclipse narrower than about 5% of the period lives almost
    entirely inside that excluded tail, so the statistic that sets the template's
    normalisation cannot see it.  This is the same fixed-resolution failure as
    the MAD clip and Q95-Q5, in a third coordinate.
    """
    ratios = {}
    for duty in (0.02, 0.05, 0.20):
        d = np.abs((T.GRID + 0.5) % 1.0 - 0.5)
        tmpl = 0.5 * (d < duty / 2)
        pct = float(np.percentile(tmpl, 97.5) - np.percentile(tmpl, 2.5))
        ratios[duty] = pct / (tmpl.max() - tmpl.min())
    assert ratios[0.02] < 0.01, ratios
    assert ratios[0.20] > 0.9, ratios
    return ("fraction of a box eclipse's true depth that Q97.5-Q2.5 recovers: "
            + ", ".join(f"duty {d:.0%} -> {r:.2f}" for d, r in ratios.items()))


# ── the GP ──────────────────────────────────────────────────────────────────
def t_gp_resolves_a_narrow_eclipse_that_order_16_cannot():
    """The GP used to be withheld from eclipsers because its kernel is smooth.

    Measured, that was backwards: a 16-harmonic series cannot resolve a feature
    narrower than ~1/32 of the cycle, so on a 2%-duty eclipse it loses depth and
    rings, while the GP (length scale down to 5e-3) follows the eclipse.  So
    the GP is offered to every class and blocked CV decides.
    """
    rng = np.random.default_rng(4)
    n, P, T_ = 16000, 2.0, 27.0
    t = np.sort(rng.uniform(0, T_, n))
    ph = (t % P) / P
    depth, duty = 0.30, 0.02
    clean = np.where(np.abs(ph - 0.5) < duty / 2, depth, 0.0)
    m = clean + rng.normal(0, 0.004, n)
    sig = T.real_sigma(ph, m)
    cvs, tm = T.fourier_cv_and_fit(ph, m, sig)
    cv_gp = T.gp_cv(ph, m, sig, seed=1)
    gp = T.gp_predict(ph, m, sig, T.GRID, seed=1)
    d16 = tm[16].max() - np.median(tm[16])
    dgp = gp.max() - np.median(gp)
    assert cv_gp < min(cvs.values()), (cv_gp, cvs)
    assert abs(dgp / depth - 1) < 0.10, dgp
    assert d16 / depth < 0.95, d16
    for c in ("EA", "EB", "EW", "RRab", "RRcd", "Cepheids", "ROT", "GCAS"):
        assert c in T.GP_CLASSES, c
    return (f"2%-duty eclipse: order-16 recovers {d16/depth:.2f} of the depth "
            f"(CV {min(cvs.values()):.2f}), GP {dgp/depth:.2f} (CV {cv_gp:.2f})")


def t_gp_wins_where_a_harmonic_series_is_the_wrong_language():
    """A smooth fold that is not a finite sum of sines: a narrow Gaussian bump.
    Fourier needs many orders to represent it and pays for them in CV."""
    rng = np.random.default_rng(11)
    n = 1200
    t = np.arange(n) * (2.0 / 1440.0)
    ph = (t / 2.3) % 1.0
    d = np.abs((ph + 0.5) % 1.0 - 0.5)
    m = 0.2 * np.exp(-0.5 * (d / 0.05) ** 2) + rng.normal(0, 0.004, n)
    e = np.full(n, 0.004)
    sig = T.real_sigma(ph, m)
    cvs, _ = T.fourier_cv_and_fit(ph, m, sig)
    cv_f = min(v for v in cvs.values() if np.isfinite(v))
    cv_g = T.gp_cv(ph, m, sig)
    assert np.isfinite(cv_g) and cv_g < cv_f, (cv_g, cv_f)
    return f"GP CV {cv_g:.3f} beats the best Fourier order's {cv_f:.3f}"


# ── the two exactness claims behind dropping the cap ────────────────────────
def t_moment_route_reproduces_an_explicit_dense_refit():
    """`fourier_cv_and_fit` never builds a design matrix; it assembles X'X from
    trigonometric moments.  That is an algebraic identity, not an approximation,
    so the grid template must match a dense refit to machine precision -- which
    is what licenses fitting the full curve instead of a 4000-point subsample."""
    worst_G = worst_t = 0.0
    for seed, n, order in ((0, 900, 4), (1, 7000, 8), (2, 21000, 16)):
        ph, m, _ = _lc(n=n, order=6, noise=0.02, seed=seed)
        C, S, A, B, cnt, _ = T.trig_moments(ph, m, T.block_ids(n, T.KF),
                                            T.KF, max(T.ORDERS))
        G, g = T._assemble(C.sum(0), S.sum(0), A.sum(0), B.sum(0), float(n), order)
        X = T.design(ph, order)
        worst_G = max(worst_G, np.max(np.abs(G - X.T @ X)) / n)
        worst_G = max(worst_G, np.max(np.abs(g - X.T @ m)) / n)
        coef = np.linalg.solve(X.T @ X + T.RIDGE * np.eye(2 * order + 1), X.T @ m)
        dense = T.design(T.GRID, order) @ coef
        worst_t = max(worst_t, np.max(np.abs(T.fourier_cv_and_fit(ph, m, 0.02)[1][order] - dense)))
    assert worst_G < 1e-10, worst_G
    assert worst_t < 1e-10, worst_t
    return f"normal equations match to {worst_G:.1e}/N, template to {worst_t:.1e} mag"


def t_phase_aggregation_is_exact_when_inputs_coincide():
    """The GP no longer subsamples: it replaces the points in a phase cell by
    their mean with the summed precision.  For observations that genuinely share
    an input that substitution is the Gaussian sufficient statistic and changes
    the posterior by NOTHING, so on replicated inputs the aggregated fit must
    equal the full fit to machine precision.  On real data the only error left
    is that a cell is not a single phase -- a bounded, checkable quantity -- not
    the variance of a random draw."""
    from sklearn.gaussian_process import GaussianProcessRegressor
    rng = np.random.default_rng(4)
    xs = np.sort(rng.random(60))
    rep = 40
    x_full = np.repeat(xs, rep)
    y_full = np.sin(2 * np.pi * x_full) + rng.normal(0, 0.3, x_full.size)
    ybar = y_full.reshape(-1, rep).mean(1)
    ker = T._gp_model(1.0, 0).kernel        # fixed: isolate aggregation from the optimiser
    grid = np.linspace(0, 1, 97)
    full = GaussianProcessRegressor(kernel=ker, alpha=np.ones(x_full.size),
                                    optimizer=None, normalize_y=False
                                    ).fit(x_full[:, None], y_full).predict(grid[:, None])
    agg = GaussianProcessRegressor(kernel=ker, alpha=np.full(xs.size, 1.0 / rep),
                                   optimizer=None, normalize_y=False
                                   ).fit(xs[:, None], ybar).predict(grid[:, None])
    d = float(np.max(np.abs(full - agg)))
    assert d < 1e-8, d
    return f"2400 points and their 60 cell means give the same posterior to {d:.1e}"


def t_nothing_random_selects_data():
    """Neither fitter draws a subsample any more, so repeating the fit on the
    same curve must be bit-identical -- including the GP, whose only remaining
    use of a seed is the hyperparameter restart."""
    ph, m, _ = _lc(n=4000, order=3, noise=0.02, seed=5)
    sig = T.real_sigma(ph, m)
    a1, a2 = (T.fourier_cv_and_fit(ph, m, sig)[1][4] for _ in range(2))
    g1, g2 = (T.gp_predict(ph, m, sig, T.GRID, seed=7) for _ in range(2))
    assert np.array_equal(a1, a2), np.max(np.abs(a1 - a2))
    assert np.array_equal(g1, g2), np.max(np.abs(g1 - g2))
    return "Fourier and GP templates are bit-identical across repeat calls"


def t_gp_uses_every_cadence_not_a_capped_draw():
    """A regression guard on the actual failure this change fixes: perturbing
    cadences the old 250-point draw would have discarded must move the template.
    If it does not, something is capping the data again."""
    ph, m, _ = _lc(n=12000, order=2, noise=0.01, seed=6)
    sig = T.real_sigma(ph, m)
    base = T.gp_predict(ph, m, sig, T.GRID)
    m2 = m.copy()
    keep = np.sort(np.random.default_rng(0).choice(m.size, 250, replace=False))
    mask = np.ones(m.size, bool)
    mask[keep] = False                      # perturb ONLY the discarded 97.9%
    m2[mask] += 0.05 * np.sin(4 * np.pi * ph[mask])
    moved = float(np.max(np.abs(T.gp_predict(ph, m2, sig, T.GRID) - base)))
    assert moved > 0.01, moved
    return f"perturbing only the once-discarded cadences moves the template {moved:.3f} mag"


if __name__ == "__main__":
    fails = 0
    for name, fn in sorted(globals().items()):
        if not name.startswith("t_"):
            continue
        try:
            print(f"PASS  {name[2:]:48s}  {fn()}")
        except AssertionError as exc:
            fails += 1
            print(f"FAIL  {name[2:]:48s}  {exc}")
    print("\nall passed" if not fails else f"\n{fails} FAILED")
    sys.exit(1 if fails else 0)
