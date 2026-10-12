# Numerical methods

This note records how the code computes quantities that the paper defines in
its appendices. The paper gives the definitions. This file gives the
implementation, with the checks that show it matches the definition.

Paper references are to `paper_synth/synth_paper.tex`.

## 1. Cleaning (paper Appendix B.1)

Code: `pace_tess.py`, called through `hygiene_switch.clean_lc`.

Inputs are `(t_i, m_i, sigma_i, F_i)` for one light curve and an optional
catalogue period `P_cat`. Output is a keep-mask.

1. If `P_cat` exists, fit the phase model `M_Pcat` (Eq. B2) and compute the
   gain `G(P_cat)` (Eq. B1).
2. If `P_cat` exists and `G(P_cat) >= 0.2`, use `M = M_Pcat` and `k = 4.5`.
   Otherwise use the local-linear time model (bandwidth 0.15 d), `k = 6`, and
   drop the recurrence witness.
3. Compute `z` (Eq. B4). Nominate every `i` with `|z_i| > k`.
4. For each nominated `i`, evaluate the contiguity and recurrence witnesses
   (Eq. B5). In the code the recurrence witness is called `W3`.
5. Remove `i` if it is nominated and the witnesses do not all hold.
6. Forced removal, independent of the witnesses (`pace_tess.py`, step 5).
   - Remove `i` if its flux is not finite or `F_i <= 0`.
   - Remove `i` if it is nominated and
     `sigma_i > max(4 * median(sigma), Q99(sigma))`.

Errors below `1e-6` are raised to `1e-6` before the percentiles are taken.
Production runs pass `flux` and do not pass `bad_cadences`.
`detect_level_shift` is off for TESS.

## 2. One-pass fold quality (paper Appendix B.2)

Code: `pdm.theta`, `pdm._pooled_within_bin`, `pdm.n_align`.

Let the bin origins be `eps_j = j / (J n_b)`. The phase is split into `J n_b`
sub-bins with counts `c_l` and sums `S1_l`, `S2_l`. Origin `j` groups sub-bins
`{j + J k, ..., j + J k + J - 1}` into bin `k`. All `J` values of theta then
follow from one cumulative sum over the sub-bins. The pooled numerator is

    sum_k (n_k - 1) s_k^2 = sum_k ( S2_k - S1_k^2 / n_k ).

Magnitudes are centred first. TESS instrumental magnitudes are about -11 with
variance about 1e-4. The uncentred form would subtract two numbers near 2e6
(Welford 1962, Chan et al. 1983).

Check: the cumulative-sum form and direct averaging over origins agree to
2.6e-15.

With `n_b = 15`, `J = 1440 / 15 = 96`. The `n_b` sweep that backs this choice
is in `S1_REFINE.md` and in the comment above `OVERSAMPLE` in `pdm.py`.

## 3. Correlated noise on an irregular cadence (paper Appendix C.2)

Code: `paint.ar1_red`.

With `w_i = rho (A/2) sqrt(1 - varrho_i^2) eps_i`, the recursion of paper
Eq. (11), label `eq:ou`, has the closed form

    C_i = prod_{k <= i} varrho_k,     r_i = C_i * sum_{k <= i} w_k / C_k.

`C_i` is about `exp(-(t_i - t_0) / tau)`. It underflows once `T` exceeds about
`700 tau`, or `tau / T` below about `1.4e-3`. The code therefore evaluates the
recursion in segments that span at most 500 e-folding times (`LIM = 500`).
Each segment starts from the state at the measurement just before its first
point. The recursion is Markov, so the segmented and unsegmented forms are the
same. Where the whole window decays by less than 500 e-folds, the one-shot
form is used.

Check: over 40 combinations of `(n, dt, tau)` with `tau / T` from 1 to 1e-9,
the largest deviation from a long-double scalar recursion is 2e-13. The
stationary variance is correct in every combination.

## 4. Template fitting in one pass (paper Appendix D.2)

Code: `templates.trig_moments`, `templates._assemble`,
`templates.fourier_cv_and_fit`, `templates.gp_cv`, `templates.gp_predict`,
`stages/s3_templates.py`.

### Sufficient sums

Per contiguous time block, accumulate

    C_j = sum_i cos(2 pi j phi_i),     S_j = sum_i sin(2 pi j phi_i),
    A_j = sum_i m_i cos(2 pi j phi_i), B_j = sum_i m_i sin(2 pi j phi_i),

for `j <= 32` in `(C, S)` and `j <= 16` in `(A, B)`, together with `m_k^T m_k`.

### Normal equations from the sums

For `1 <= j, k <= o`,

    sum_i cos(2 pi j phi_i) cos(2 pi k phi_i) = (C_{j-k} + C_{j+k}) / 2
    sum_i sin(2 pi j phi_i) sin(2 pi k phi_i) = (C_{j-k} - C_{j+k}) / 2
    sum_i cos(2 pi j phi_i) sin(2 pi k phi_i) = (S_{j+k} - S_{k-j}) / 2

with `C_{-j} = C_j` and `S_{-j} = -S_j`. The constant column contributes
`C_j`, `S_j` and `N`. The right-hand side is
`X_o^T m = (A_0, A_1, ..., A_o, B_1, ..., B_o)`.

### Held-out residual

Let `G_k = X_k^T X_k` and `g_k = X_k^T m_k` for block `k`, and let `beta_{-k}`
be fitted on the other four blocks. Then

    || m_k - X_k beta_{-k} ||^2
        = m_k^T m_k - 2 beta_{-k}^T g_k + beta_{-k}^T G_k beta_{-k}.

Check: the moment form reproduces direct matrix evaluation to 3.8e-12 mag.

### Procedure for one light curve

Inputs are cleaned `(t_i, m_i)` in time order and the period `P`. Outputs are
the shape on 200 phase points and the CV score of every candidate.

1. `phi_i = ((t_i - t_0) / P) mod 1`. Compute `sigma_real` (paper Eq. B7, label `eq:sigmareal`).
2. Block index `b_i = floor(5 (i - 1) / N)`. Blocks are contiguous in time.
3. Accumulate the sufficient sums and `m_k^T m_k` in each block.
4. For each order `o` and block `k`, solve
   `beta_{-k} = (G_{-k} + lambda I)^{-1} g_{-k}` and add the held-out
   residual divided by `N sigma_real^2` to `CV(T_o)`.
5. For classes in `GP_CLASSES`, for each block `k`, fit the GP
   hyperparameters on 200 phase cells of the other blocks, re-solve on 600
   cells with the hyperparameters frozen, predict at the held-out
   measurements, and add their squared residual divided by `N sigma_real^2` to
   `CV(GP)`.
6. Take the candidate with the lowest CV and refit it on all points.
7. If the winner leaves `chi2_red > 5` or covers less than 80% of the phase,
   test the 40-bin median and keep it if it does better.
8. Normalise the shape (paper Eq. 6, label `eq:shape`).

Each curve therefore runs five GP fits, plus one more on all points when the
GP wins. The `GPlenHi` and `GPlenLo` counts in `paper_synth/numbers.tex` come
from `outputs/s3_gp_all.log` and count fits, not curves.
