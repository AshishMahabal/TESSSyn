"""S3 template fitting: the folded morphology of each real light curve.

`ztf_procedure.tex` §Templates.  A template is what S5 actually paints, so an
error here does not produce a wrong number -- it produces synthetic objects of
the wrong shape.

The pipeline per object is: fold at `P_refined`, estimate the real residual
scatter (formal PDCSAP errors understate it), pick a Fourier order by blocked
time cross-validation, let a periodic GP contest that choice on the classes
whose folds are smooth but not harmonic, score the winner, allow a binned
fallback, and store a zero-median unit-half-amplitude shape.

Three things deserve saying about the fitters.

**Neither of them subsamples.**  The spec caps the fit at 4000 cadences and the
frozen GPU path at 2048, padded to a fixed width with a validity mask -- a
batched-tensor constraint rather than a statistical one, and one that discarded
76% of the median light curve here because every object is above it.  Both
fitters are O(N) instead: `fourier_cv_and_fit` assembles every normal equation
the order ladder and the blocked CV need from a single pass of trigonometric
moments, and `gp_predict` replaces the cadences in a phase cell by their weighted
mean, which is the Gaussian sufficient statistic rather than an approximation.
Measured, the cap cost the Fourier fit 0.4-0.9% of a template's amplitude and the
GP -- which then subsampled again, to 250 points -- several times that.  Removing
it also removes the last RNG that touched data, so a template is now reproducible.

**The Fourier fit is unweighted with a ridge, not inverse-variance weighted.**
The spec says so, and the frozen pipeline's GPU path does it, but its CPU
`m_fourier` is inverse-variance weighted with no ridge.  Weighting by formal
magerr is wrong here for exactly the reason step 2 exists: PDCSAP errors
understate the point-to-point scatter, and they understate it *unevenly*, so
weighting by them tilts the fit toward whichever cadences the SPOC pipeline
happened to be optimistic about.  Everything downstream is scored in units of
the measured scatter for the same reason.

**The GP is offered to every class, and the cross-validation decides.**  It
used to be withheld from eclipsers and RR Lyrae on an a-priori argument -- the
exponential-sine-squared kernel is infinitely differentiable, so surely it
cannot represent an eclipse contact -- and that argument was never measured.
Measured (`bench/template_cv_ladder.py`, 150 objects per class, both scored on
the same held-out cadences), it is backwards: the GP beats the best Fourier
order on 67% of EA and 69% of RRab, by more than 10% of held-out error on 35%
of EA and by more than 2x on 16%.  The reason is the ladder's ceiling, not the
kernel's smoothness.  Order 16 cannot resolve a feature narrower than ~1/32 of
the cycle, and order 16 is the best Fourier order for 76% of EA: on 2-6%-duty
eclipses it recovers only 60-90% of the depth and rings at ~10% of it, while
the GP, with length scale down to 5e-3, matches a 400-bin phase median to 0.1%
of the depth.  The class list was protecting exactly the feature it claimed to
protect -- from the fitter that resolves it.  `GP_CLASSES` is kept as a name so
a restricted routing stays one edit away, and now holds every class.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np

GRID_N = 200
GRID = np.arange(GRID_N) / GRID_N          # spec: gamma_g = g/200, left edges
ORDERS = (2, 4, 6, 8, 12, 16)
KF = 5                                     # contiguous TIME blocks, not phase
RIDGE = 1e-4
SPARSE_N = 120                             # below this, SuperSmoother instead
GP_FIT_CELLS = 200                         # phase cells for the hyperparameter fit
GP_PRED_CELLS = 600                        # phase cells for the posterior mean
GP_RESTARTS = 2
SIGMA_BINS = 40                            # floor for the real-scatter estimate
SIGMA_PTS_PER_BIN = 100                    # ...which otherwise tracks the data
SIGMA_BINS_MAX = 200
AMP_NORM_Q = 0.5           # per side, i.e. Q99.5 - Q0.5 of the template
COV_BINS = 25
COV_MIN = 0.80
SNR_FLOOR = 3.0
CHI2_MAX = 5.0
FALLBACK_BINS = 40
GP_CLASSES = frozenset({"ROT", "GCAS", "DSCT", "YSO", "UV", "HADS",
                        "EA", "EB", "EW", "RRab", "RRcd", "Cepheids"})


# ── primitives ──────────────────────────────────────────────────────────────
def circ_interp(vals, grid, ph):
    """Periodic linear interpolation: phase 0 and phase 1 are the same point."""
    xg = np.concatenate(([grid[-1] - 1.0], grid, [grid[0] + 1.0]))
    yg = np.concatenate(([vals[-1]], vals, [vals[0]]))
    return np.interp(np.asarray(ph) % 1.0, xg, yg)


def bin_curve(ph, m, nbins):
    """Phase-binned median over occupied bins.  Returns (centres, medians)."""
    idx = np.minimum((np.asarray(ph) * nbins).astype(np.int64), nbins - 1)
    centres = (np.arange(nbins) + 0.5) / nbins
    s = np.bincount(idx, minlength=nbins)
    med = np.full(nbins, np.nan)
    order = np.argsort(idx, kind="stable")
    bs, ms = idx[order], np.asarray(m)[order]
    edges = np.searchsorted(bs, np.arange(nbins + 1))
    for b in range(nbins):
        if edges[b + 1] > edges[b]:
            med[b] = np.median(ms[edges[b]:edges[b + 1]])
    occ = np.isfinite(med)
    return centres[occ], med[occ], int(s.astype(bool).sum())


def sigma_bins(n):
    """Bins for `real_sigma`, holding ~`SIGMA_PTS_PER_BIN` cadences per bin.

    A fixed 40 bins was calibrated when the fit was capped at 4000 cadences, so
    it saw ~100 points per bin.  With the cap gone the median object brings
    ~16,000 and 40 bins would put 400 in each -- a piecewise-median far coarser
    than the data supports, which biases the scatter UPWARD because real fold
    structure inside a bin is counted as noise.  Measured over 400 real objects,
    going to ~100 points per bin lowers `sigma_real` by 1-2% on a typical star
    and by 10% on EA, where it is the eclipse that stops being mistaken for
    scatter.  `sigma_real` is the denominator of both `chi2_red` and the SNR that
    93% of QC rejections turn on, so this is a bias in the direction of throwing
    good templates away.

    Capped at `SIGMA_BINS_MAX`: past ~200 bins the per-bin median starts
    following the noise and the estimate would begin to run low instead.
    """
    return int(np.clip(n // SIGMA_PTS_PER_BIN, SIGMA_BINS, SIGMA_BINS_MAX))


def real_sigma(ph, m, nbins=None):
    """Robust point-to-point scatter about a piecewise-median fold (spec step 2).

    This replaces the catalogue magerr as the unit for every later score.  TESS
    PDCSAP uncertainties understate the true scatter -- measured on this cohort
    the median `sigma_real` is several times the median magerr -- so a reduced
    chi-square computed against magerr would reject every template.
    """
    m = np.asarray(m, float)
    if nbins is None:
        nbins = sigma_bins(m.size)
    c, med, _ = bin_curve(ph, m, nbins)
    if c.size < 6:
        return float(np.std(m))
    r = m - circ_interp(med, c, ph)
    s = 1.4826 * np.median(np.abs(r - np.median(r)))
    return float(s) if s > 0 else float(np.std(m))


def design(ph, order):
    ph = np.asarray(ph, float)
    k = np.arange(1, order + 1)
    ang = 2.0 * np.pi * ph[:, None] * k
    return np.concatenate([np.ones((ph.size, 1)), np.cos(ang), np.sin(ang)], 1)


def block_ids(n, kf=KF):
    """Spec step 3: contiguous TIME blocks.  The points arrive time-sorted, so
    block j is a continuous stretch of the observing run rather than every kth
    phase point -- which is the difference between asking a template to predict
    an unseen part of the light curve and asking it to interpolate between two
    cadences it already saw."""
    return np.clip((np.arange(n) * kf) // max(n, 1), 0, kf - 1)


# ── Fourier: CV over orders and the full-data fit, in one pass ──────────────
def trig_moments(ph, m, fid, kf=KF, omax=max(ORDERS)):
    """Per-fold trigonometric sufficient statistics for the whole order ladder.

    Every entry of `X'X` and `X'y` for a Fourier design of ANY order up to
    `omax` is a sum of `cos(2*pi*j*phi)` or `sin(2*pi*j*phi)` weighted by 1 or
    by `m`, with `j <= 2*omax`.  So one pass over the light curve, accumulating
    those `2*(2*omax+1)` sums per fold, is enough to assemble every normal
    equation the cross-validation needs -- including each held-out block's,
    because a fold's statistics are just its own partial sums.

    This is why the fit no longer subsamples.  The dense route builds an
    `N x (2o+1)` design matrix per order per object; this route never
    materialises `X` at all, so cost is O(N * omax) time and O(omax) memory and
    the number of cadences stops being a design parameter.

    Returns `(C, S, A, B, n, yy)` with `C[k, j] = sum_{i in fold k} cos(2 pi j
    phi_i)`, `A[k, j]` the same weighted by `m`, `n[k]` the fold's count and
    `yy[k]` its sum of squares.
    """
    ph = np.asarray(ph, float)
    m = np.asarray(m, float)
    fid = np.asarray(fid, np.int64)
    jmax = 2 * omax
    C = np.empty((kf, jmax + 1))
    S = np.empty((kf, jmax + 1))
    A = np.empty((kf, omax + 1))
    B = np.empty((kf, omax + 1))
    # z^j by repeated multiplication: one transcendental pass, then `jmax`
    # complex multiplies.  Relative error grows like j*eps, i.e. ~7e-15 at j=32.
    z = np.exp(2j * np.pi * ph)
    zp = np.ones(ph.size, complex)
    for j in range(jmax + 1):
        if j:
            zp = zp * z
        C[:, j] = np.bincount(fid, zp.real, minlength=kf)
        S[:, j] = np.bincount(fid, zp.imag, minlength=kf)
        if j <= omax:
            A[:, j] = np.bincount(fid, m * zp.real, minlength=kf)
            B[:, j] = np.bincount(fid, m * zp.imag, minlength=kf)
    n = np.bincount(fid, minlength=kf).astype(float)
    yy = np.bincount(fid, m * m, minlength=kf)
    return C, S, A, B, n, yy


def _assemble(c, s, a, b, nn, order):
    """Normal equations `(X'X, X'y)` for one order from summed moments.

    `c[j] = sum cos(2 pi j phi)`, `s[j] = sum sin(2 pi j phi)`, with the
    identities `cos u cos v = (cos(u-v) + cos(u+v))/2`, `sin u sin v =
    (cos(u-v) - cos(u+v))/2` and `cos u sin v = (sin(u+v) - sin(u-v))/2`.
    Negative indices fold back by parity: `c[-j] = c[j]`, `s[-j] = -s[j]`.
    """
    o = order
    P = 2 * o + 1
    G = np.empty((P, P))
    cj = lambda j: c[abs(j)]
    sj = lambda j: s[abs(j)] * (1.0 if j >= 0 else -1.0)
    G[0, 0] = nn
    for j in range(1, o + 1):
        G[0, j] = G[j, 0] = cj(j)
        G[0, o + j] = G[o + j, 0] = sj(j)
    for j in range(1, o + 1):
        for k in range(1, o + 1):
            G[j, k] = 0.5 * (cj(j - k) + cj(j + k))              # cos, cos
            G[o + j, o + k] = 0.5 * (cj(j - k) - cj(j + k))      # sin, sin
            G[j, o + k] = 0.5 * (sj(j + k) - sj(j - k))          # cos, sin
            G[o + k, j] = G[j, o + k]
    g = np.empty(P)
    g[0] = a[0]
    g[1:o + 1] = a[1:o + 1]
    g[o + 1:] = b[1:o + 1]
    return G, g


def fourier_cv_and_fit(ph, m, sig, orders=ORDERS, grid=GRID, kf=KF, ridge=RIDGE):
    """Blocked-CV score and full-data grid template for every order at once.

    Everything -- each fold's training normal equations, each fold's held-out
    residual sum of squares, and the full-data fit -- is assembled from one
    `trig_moments` pass, so the light curve is read once no matter how long the
    order ladder is and no `N x (2o+1)` design is ever built.  This is what makes
    the cap unnecessary: cost is O(N * omax) with O(omax) working memory, so the
    number of cadences stops being a design parameter.

    On precision.  The grid template is reproduced to 2e-16 against an explicit
    dense refit -- it is the same arithmetic.  The CV *score* agrees to 3e-15 at
    order 2 and ~1e-8 at order 16, where the normal equations are genuinely
    ill-conditioned; an explicit dense refit disagrees with a from-scratch
    training-design refit by the same 5e-9, so this is the conditioning of the
    order-16 system, not the moment route.  It cannot move the argmin: on this
    cohort the CV scores of adjacent orders differ by O(1e-2) relative and
    order 16 loses to order 2 by a factor of 300 whenever it is overfitting.
    """
    ph = np.asarray(ph, float)
    m = np.asarray(m, float)
    n = m.size
    omax = max(orders)
    fid = block_ids(n, kf)
    C, S, A, B, cnt_k, yy = trig_moments(ph, m, fid, kf, omax)
    cvs, tmpls = {}, {}
    for o in orders:
        P = 2 * o + 1
        eye = ridge * np.eye(P)
        sq = cnt = 0.0
        for k in range(kf):
            keep = [j for j in range(kf) if j != k]
            n_te = float(cnt_k[k])
            n_tr = float(cnt_k[keep].sum())
            if n_tr < 20 or n_te < 2:
                continue
            G_tr, g_tr = _assemble(C[keep].sum(0), S[keep].sum(0),
                                   A[keep].sum(0), B[keep].sum(0), n_tr, o)
            try:
                coef = np.linalg.solve(G_tr + eye, g_tr)
            except np.linalg.LinAlgError:
                continue
            # r'r on the held-out block, again from its own moments:
            #   |y - X b|^2 = y'y - 2 b'(X'y) + b'(X'X) b
            G_te, g_te = _assemble(C[k], S[k], A[k], B[k], n_te, o)
            sq += float(yy[k] - 2.0 * coef @ g_te + coef @ G_te @ coef)
            cnt += n_te
        cvs[o] = sq / (cnt * sig * sig) if cnt else np.nan
        G, g = _assemble(C.sum(0), S.sum(0), A.sum(0), B.sum(0), float(n), o)
        try:
            coef = np.linalg.solve(G + eye, g)
            tmpls[o] = design(grid, o) @ coef
        except np.linalg.LinAlgError:
            tmpls[o] = np.full(grid.size, np.median(m))
    return cvs, tmpls


# ── GP ──────────────────────────────────────────────────────────────────────
def phase_aggregate(ph, y, nb):
    """Collapse a folded curve onto `nb` phase cells, exactly.

    A GP posterior is unchanged if several observations sharing one input are
    replaced by their weighted mean with the summed precision -- that is the
    Gaussian sufficient statistic, not an approximation.  Observations here do
    not share a phase exactly, so the cell is the approximation, and it is a
    controlled one: each cell is represented at the CENTROID of its own points,
    so the residual input error is the within-cell spread, `<= 1/(2 nb)` and in
    practice far less.  With `nb = GP_PRED_CELLS` that is 8e-4 in phase against
    a kernel whose length scale cannot go below 5e-3 -- six times finer than the
    shortest feature the kernel is allowed to represent.

    Returns `(centroid_phase, cell_mean, count)` over occupied cells only.
    """
    ph = np.asarray(ph, float)
    y = np.asarray(y, float)
    idx = np.minimum((ph * nb).astype(np.int64), nb - 1)
    cnt = np.bincount(idx, minlength=nb)
    occ = cnt > 0
    c = cnt[occ].astype(float)
    xs = np.bincount(idx, ph, minlength=nb)[occ] / c
    ys = np.bincount(idx, y, minlength=nb)[occ] / c
    return xs, ys, c


def _gp_model(alpha, seed=0, restarts=GP_RESTARTS, optimizer="fmin_l_bfgs_b"):
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import ConstantKernel, ExpSineSquared
    # NO WhiteKernel.  sklearn treats it as part of the kernel, so it adds
    # `noise_level` once per input ROW -- under phase aggregation it would not
    # get the 1/n reduction that `alpha` does, and the sufficient-statistic
    # identity that licenses aggregating at all would fail.  It is also
    # redundant here: `sig` is the measured point-to-point scatter, so a cell of
    # n cadences has noise variance exactly 1/n in those units.  What is left in
    # the kernel is the prior on the signal, whose hyperparameters mean the same
    # thing at any cell count -- which is what makes freezing them across the
    # two stages of `gp_predict` legitimate.
    kernel = (ConstantKernel(1.0, (1e-3, 1e3))
              * ExpSineSquared(0.3, 1.0, length_scale_bounds=(5e-3, 5.0),
                               periodicity_bounds="fixed"))
    return GaussianProcessRegressor(kernel=kernel, alpha=alpha,
                                    normalize_y=False, optimizer=optimizer,
                                    n_restarts_optimizer=restarts,
                                    random_state=seed)


def gp_predict(ph_tr, m_tr, sig, ph_te, seed=0):
    """Periodic GP on ALL the training cadences, via phase-cell aggregation.

    Two stages, because the two things the GP has to do have very different
    costs.  Choosing the hyperparameters needs many Cholesky factorisations and
    only needs to resolve the kernel's length scale, so it runs on
    `GP_FIT_CELLS` cells; evaluating the posterior mean needs one factorisation
    and wants all the phase resolution it can get, so it re-solves on
    `GP_PRED_CELLS` cells with the hyperparameters frozen.

    The curve is carried in units of the measured scatter `sig` about its own
    median, so a cell holding `n` points has noise variance `1/n` exactly and
    `normalize_y` -- which does not rescale `alpha` and so would silently
    mis-state the noise -- is off.  Nothing is subsampled and nothing is random:
    this function contains no RNG.
    """
    ph_tr = np.asarray(ph_tr, float)
    m_tr = np.asarray(m_tr, float)
    m0 = float(np.median(m_tr))
    y = (m_tr - m0) / sig

    xf, yf, nf = phase_aggregate(ph_tr, y, GP_FIT_CELLS)
    gp = _gp_model(1.0 / nf, seed)
    gp.fit(xf[:, None], yf)

    xp, yp, npc = phase_aggregate(ph_tr, y, GP_PRED_CELLS)
    if xp.size > xf.size:
        frozen = _gp_model(1.0 / npc, seed, restarts=0, optimizer=None)
        frozen.kernel = gp.kernel_
        frozen.fit(xp[:, None], yp)
        gp = frozen
    return gp.predict((np.asarray(ph_te, float) % 1.0)[:, None]) * sig + m0


def gp_cv(ph, m, sig, kf=KF, seed=0):
    """Blocked-time CV for the GP, scored on the SAME points as the Fourier CV.

    Only the training block is aggregated.  The held-out residuals are evaluated
    at the raw cadences of the held-out block, because this score is compared
    directly against `fourier_cv_and_fit`'s and the two must be sums over the
    same observations or the comparison silently prefers whichever fitter was
    scored on the smaller, easier set.
    """
    ph = np.asarray(ph, float)
    m = np.asarray(m, float)
    fid = block_ids(m.size, kf)
    sq = cnt = 0.0
    for k in range(kf):
        te = fid == k
        tr = ~te
        if int(tr.sum()) < 20 or int(te.sum()) < 2:
            continue
        try:
            pred = gp_predict(ph[tr], m[tr], sig, ph[te], seed)
        except Exception:
            continue
        r = m[te] - pred
        sq += float(r @ r)
        cnt += int(te.sum())
    return sq / (cnt * sig * sig) if cnt else np.nan


# ── scoring ─────────────────────────────────────────────────────────────────
def norm_amplitude(tmpl, q=AMP_NORM_Q):
    """The amplitude the stored shape is divided by: `Q99.5 - Q0.5`.

    This is NOT the spec's `A_tmpl = Q97.5 - Q2.5`, and the reason is a units
    argument rather than a taste one.  S5 paints `0.5 * A * shape`, so the
    amplitude S2's A|P relation was fitted on and the amplitude the template was
    normalised by must be the same statistic, or every synthetic object of a
    class is scaled by the ratio between them.  The spec pairs `Q95 - Q5` with
    `Q97.5 - Q2.5` and is self-consistent; S2 here fits on the multiscale
    amplitude, whose noiseless analogue on a template is the full peak-to-peak.

    Measured on 35,260 qc-pass templates, `Q97.5 - Q2.5` misses 11.9% of an EA
    template's peak-to-peak (p90: 30%) because a 2.5% tail is five grid points
    and a detached eclipse lives inside it, while it misses only 0.9% of a ROT
    template's.  Full peak-to-peak would recover all of that, but it also picks
    up single-point Gibbs ringing from the order-16 fits and one GP artifact at
    4.0x.  Dropping the single most extreme grid point per side keeps 92.5% of
    the correction and halves the number of templates inflated beyond 2x.
    """
    t = np.asarray(tmpl, float)
    return float(np.percentile(t, 100.0 - q) - np.percentile(t, q))


class QC(NamedTuple):
    chi2_red: float
    coverage: float
    amplitude: float        # Q97.5 - Q2.5 of the template, the spec's A_tmpl
    amp_range: float        # full peak-to-peak, for the narrow-feature audit
    amp_norm: float         # Q99.5 - Q0.5: what the stored shape is divided by
    snr: float
    m0: float               # median of the folded OBSERVATIONS, not of T
    qc_pass: bool


def score(ph, m, tmpl, sig, n_params, grid=GRID):
    ph = np.asarray(ph, float)
    m = np.asarray(m, float)
    r = m - circ_interp(tmpl, grid, ph)
    dof = max(m.size - n_params, 1)
    chi2 = float(np.sum((r / sig) ** 2) / dof)
    idx = np.minimum((ph * COV_BINS).astype(np.int64), COV_BINS - 1)
    cov = float(np.bincount(idx, minlength=COV_BINS).astype(bool).sum() / COV_BINS)
    amp = float(np.percentile(tmpl, 97.5) - np.percentile(tmpl, 2.5))
    rng = float(np.max(tmpl) - np.min(tmpl))
    anorm = norm_amplitude(tmpl)
    # QC still scores the SPEC's amplitude, deliberately: `qc_pass` is a
    # diagnostic whose cohort rate is one of the parity checks against the
    # frozen pipeline, and moving its definition would break that comparison
    # for no gain.  Only the normalisation changes.
    snr = amp / (sig + 1e-9)
    ok = bool(cov >= COV_MIN and snr >= SNR_FLOOR and chi2 <= CHI2_MAX and amp > 0)
    return QC(chi2, cov, amp, rng, anorm, snr, float(np.median(m)), ok)


def binned_template(ph, m, grid=GRID, nbins=FALLBACK_BINS):
    c, med, _ = bin_curve(ph, m, nbins)
    if c.size < 3:
        return np.full(grid.size, float(np.median(m)))
    return circ_interp(med, c, grid)


def normalise(tmpl, amp):
    """Zero-median, unit half-amplitude: what S5 paints is a dimensionless shape.

    NOTE the unit this divides by.  `amp` must be the SAME amplitude statistic
    that S2's A|P relation was fitted on, or synthesis multiplies a shape
    measured in one unit by a scale drawn in another -- pass `norm_amplitude`,
    not the spec's `QC.amplitude`.  See S3_TEMPLATES.md.
    """
    t = np.asarray(tmpl, float)
    if not (amp > 0):
        return np.zeros_like(t, dtype=np.float32)
    return ((t - np.median(t)) / (amp / 2.0)).astype(np.float32)
