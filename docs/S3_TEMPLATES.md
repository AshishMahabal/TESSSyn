# S3 — Templates

`ztf_procedure.tex` §Templates. One template per template-source curve: the
phase-folded morphology at `P_refined`, stored as a dimensionless 200-point
shape. It is the object S5 paints, so an error here does not surface as a bad
number downstream — it surfaces as a synthetic population of the wrong shape.

Code: [`templates.py`](templates.py) (fitters, scoring, normalisation),
[`stages/s3_templates.py`](stages/s3_templates.py) (driver),
[`tests/test_templates.py`](tests/test_templates.py) (18 invariants),
benches [`template_amplitude_audit.py`](bench/template_amplitude_audit.py) and
[`template_eclipse_support.py`](bench/template_eclipse_support.py),
figure [`outputs/figures/templates.png`](outputs/figures/templates.png).

```bash
P=python
$P -m final_pipeline.stages.s3_templates --n-jobs 40     # 65,286 curves, 32 min
$P final_pipeline/bench/template_eclipse_support.py --n 200 --n-jobs 30
$P final_pipeline/bench/template_amplitude_audit.py
$P -m final_pipeline.bench.plot_templates
```

Writes `templates.h5` (`shape`, `template_rel`, `phase_grid`, per-object
columns), `templates_summary.parquet`, `templates_summary.json`.

## Parity with the spec

| | ours | spec |
|---|---:|---:|
| `sigma_real` median | **0.0018475** | 1.83e-3 |
| `qc_pass` | 35,477 / 65,286 = **54.3%** | 36,042 / 68,202 = 52.8% |
| QC failures that are SNR<3 | **93.4%** | "almost every" |
| GP selected | 20,396 = **31.2%** | 19,753 = 29.0% |
| `binned` fallback | 445 = **0.68%** | 249 = 0.37% |
| SuperSmoother selected | **never** | never |

The GP share moved *toward* the spec when the GP stopped subsampling — 23.1%
before, 31.2% now, against 29.0% — which is the expected direction: the frozen
pipeline's GP is fitted on 250 points and loses cross-validation contests a
better-determined one wins.

The GP is still taken by **0.0% of EA, EB, EW, RRab, RRcd and Cepheids**,
because an exponential-sine-squared kernel is infinitely differentiable and
cannot represent an eclipse contact. Offering it to EA would smooth away the
feature the hygiene stage exists to protect.

**Per-class GP share is a mixture statistic and should be read on `qc_pass`
only.** Over all objects it is ROT 25.0%, GCAS 39.4%, DSCT 71.2%, YSO 25.1%,
HADS 17.7%; over `qc_pass` objects it is ROT 24.1%, GCAS 37.4%, DSCT **43.6%**,
YSO 30.6%, HADS 17.9%. DSCT is the warning case. Its median SNR is 1.66 and its
median CV is ~1.01 for *every* fitter on the ladder — residuals equal to the
noise, i.e. no detectable folded signal — so the spread of median CV across
fitters within the class is **0.020**, against 15.0 for ROT, 26.7 for GCAS and
33.5 for EA. Where the spread is 0.020 the argmin is a coin flip and a 0.005
edge flips the majority; the 2.0% → 71.2% swing measures that, not a change in
template quality, and 89% of DSCT fail QC regardless. Reporting the share over
all objects mixes the signal-bearing and signal-free halves of the class into
one number that describes neither.

The run takes **31.7 min** on 40 workers (was 53.5 with a quarter of the data)
and is reproducible: re-running 500 objects independently of the full cohort
reproduces `shape`, `template_rel`, `sigma_real`, `chi2_red`, `block_cv`,
`amp_norm`, `n_points` and `fitter` **bit for bit**.

## Five departures, each forced by something measured

### 1. Nothing is subsampled, and nothing random selects data

The spec caps the fit at 4,000 cadences — 2,048 on its GPU path, padded to a
fixed width with a validity mask — and draws them with `|hash(id)| mod 2^16`.
Two problems, which dissolve together.

The cap is a batched-tensor constraint, not a statistical one, and neither
fitter here is batched. **Every** object in this cohort hit it: the median
post-hygiene curve has 16,782 cadences, so 76% of the median light curve was
being discarded. The seed is worse than it looks — Python's `hash` is salted per
process, so the same id gives 48174 and 64670 on consecutive runs, and since
every object is above the cap, **no template in the frozen pipeline is
reproducible run to run.**

Both fitters are now O(N), so there is nothing to cap:

* **Fourier.** Every entry of `X'X` and `X'y`, for any order up to 16, is a sum
  of `cos(2*pi*j*phi)` or `sin(2*pi*j*phi)` with `j <= 32`. `trig_moments` takes
  those `2*(2*omax+1)` sums per fold in one pass, and every normal equation the
  order ladder and the blocked CV need is assembled from them — including each
  held-out block's, which is just that block's own partial sums. No `N x (2o+1)`
  design is ever built, so cost is O(N·omax) time in O(omax) memory. A test
  asserts the assembled normal equations match an explicit dense `X'X` to
  3.8e-16/N and the grid template to 3.8e-12 mag.
* **GP.** A folded curve lives on a circle, and if observations shared an input
  exactly, the exact GP posterior would depend on them only through their
  weighted mean and summed precision — the Gaussian sufficient statistic, not an
  approximation. `phase_aggregate` makes that substitution on `GP_PRED_CELLS`
  cells, representing each at the centroid of its own points. A test asserts
  2,400 replicated points and their 60 cell means give the same posterior to
  1.0e-14.

This is the same decision S1 already made, for the same reason.

**The `WhiteKernel` had to go for the GP identity to hold.** sklearn treats it
as part of the kernel, so it adds `noise_level` once per input *row* — under
aggregation it would not get the `1/n` reduction that `alpha` does, and the
sufficient-statistic identity would fail (measured: 6e-3, against 1e-14 without
it). It is also redundant: `sigma_real` is the measured point-to-point scatter,
so a cell of `n` cadences has noise variance exactly `1/n` in those units.
Removing it has a second benefit — the surviving hyperparameters describe the
signal, not the aggregation, so they mean the same thing at any cell count, and
freezing them between `gp_predict`'s two stages is exactly right rather than
merely convenient. Before removal the templates drifted with cell count
(2.2% → 4.1% from B=150 to B=1200 on one object); after, they are flat to 0.1%.

#### What this actually bought, measured

Held-out MSE says almost nothing — it improves for 48.2% of objects, median
ratio 1.002 — and that is expected rather than disappointing: held-out MSE is
dominated by the irreducible per-point noise, which no template can reduce. The
quantity that moves is the template's own estimation error, measured by drawing
the cap's subsample four independent times and watching where the fits land:

| | scatter between capped draws | capped mean vs full-data fit |
|---|---|---|
| Fourier (orders 2–16) | 0.4 – 0.9% of amplitude | 0.2 – 0.5% |
| GP | 1.3% | 2.2% |

So the cap was cheap for Fourier: a 5-to-33 parameter harmonic model is already
determined by 4,000 points, and removing the cap is justified by exactness,
reproducibility and cost rather than by a large accuracy gain. **The GP is where
the loss was**, and the cap was the smaller half of it — the fitter then
subsampled *again*, to 250 points, i.e. 1.5% of the curve. Against an exact
unaggregated GP on 4,000 points, the old fit sits 6.1% of amplitude away and the
new one 2.4x closer at 2.5% (8 objects; 7 improve, 1 regresses to 13.6% but is
stable in cell count, so it is a genuine disagreement with the reference rather
than instability). The old fit routinely railed `noise_level` against its upper bound — sklearn's
way of saying "this is all noise". The new fit has no `noise_level`, so the same
diagnosis surfaces differently: on the full cohort 1,596 of the warnings are
`length_scale` at its upper bound of 5.0, which with unit periodicity makes
`exp(-2 sin^2(pi d) / 25)` flat to within 8% across the whole cycle — the GP
reporting that the fold carries no coherent signal. Those objects fail QC on SNR
regardless, so this is a diagnosis rather than a failure. Only **5** fits in the
cohort hit the *lower* length-scale bound of 5e-3, which is the tail where phase
resolution could bind at all, and confirms that `GP_FIT_CELLS = 200` (cell width
5e-3) is not the limiting quantity anywhere that matters.

Consequences on 800 objects, against the shipped run: `qc_pass` 55.1% → 55.2%
and median `sigma_real` 0.00182 → 0.00180, so the parity checks hold; the GP
wins more often on CV (23.4% → 32.5%, mostly from fourier2), and 10% of
templates move by more than 0.3 in unit-half-amplitude shape. The run is also
*faster* — 35 min against 53 — because the moment route beats a dense refit 2x
at full N and the aggregated GP beats a 250-point sklearn fit.

`seed_of` survives only to give the GP's hyperparameter restarts a stable
starting point. It no longer selects any data, and a test asserts both fitters
are bit-identical across repeat calls.

### 2. `real_sigma` bins track the data instead of being fixed at 40

40 bins was calibrated when the fit was capped at 4,000 cadences — about 100
points per bin. At 16,000 it would put 400 in each, a piecewise median far
coarser than the data supports, which biases the scatter *upward* because real
fold structure inside a bin is counted as noise. `sigma_bins` holds ~100 points
per bin between a floor of 40 and a cap of 200 (past ~200 the per-bin median
starts following the noise and the estimate runs low instead). Measured on 400
real objects, this lowers `sigma_real` by 1–2% on a typical star and by **10% on
EA**, where it is the eclipse that stops being mistaken for scatter. It is the
denominator of `chi2_red` and of the SNR that 93% of QC rejections turn on, so
the old bias was in the direction of discarding good templates.

### 3. The Fourier fit is unweighted with a 1e-4 ridge

This is what the spec says and what the frozen GPU path does; the frozen CPU
`m_fourier` is inverse-variance weighted with no ridge. Weighting by formal
magerr is wrong for exactly the reason step 2 of the spec exists — PDCSAP errors
understate the point-to-point scatter, and understate it *unevenly*, so
weighting by them tilts the fit toward whichever cadences SPOC was optimistic
about. A test asserts the template is bit-identical when magerr is scrambled 25×.

### 4. `template_rel` is stored relative to `m0`

TESS magnitudes here are instrumental (≈ −11) while a template amplitude is
≈ 6e-3 mag. float32 resolves 9.5e-7 at 11, so storing the absolute template and
differencing it later loses **1.6e-4 of relative precision on a median object
and 1.1e-3 on the faintest** — measured by recomputing the shape from the stored
array and comparing it against a fresh float64 fit, and confirmed by the error
scaling inversely with template amplitude. Storing `T − m0` puts the values at
the amplitude scale, where float32 is exact to ~1e-9. Recomputing the shape from
the artifact now differs by 1.2e-6 instead of 5.9e-3. Absolute magnitudes are
`template_rel + m0`.

### 5. The shape is normalised by `Q99.5 − Q0.5`, not `Q97.5 − Q2.5`

A units argument, not a taste one. S5 paints `0.5 · A · shape`
(`generators.paint`), so the amplitude S2's A|P relation was fitted on and the
amplitude the template was normalised by must be the **same statistic**, or every
synthetic object of a class is silently scaled by the ratio between them. The
spec is self-consistent — `Q95 − Q5` of the curve with `Q97.5 − Q2.5` of the
template — but S2 here fits on the multiscale amplitude, whose noiseless
analogue on a template is the peak-to-peak.

Measured on 35,260 qc-pass templates, keeping the spec's normaliser with S2's
amplitude would inflate **EA by 1.118× (p90 1.300×)** and everything else by
≤1.03×. Full peak-to-peak would recover all of that, but it also picks up
single-point Gibbs ringing from the order-16 fits — at the same order, EA gains
1.143× and ROT 1.072× — and one GP template reaches 4.0×. Dropping the single
most extreme grid point per side keeps **92.5%** of the correction and halves the
number of templates inflated past 2× (7 → 3).

`qc_pass` deliberately still scores the spec's `Q97.5 − Q2.5`: its cohort rate is
one of the parity checks above, and moving its definition would break the
comparison for no gain. Only the normalisation changed.

## What the old clip actually did to eclipse templates

The natural comparison — v1 template depth against v2 — is the wrong one, and
finding out why produced the clearest result in this stage.

Under the 5σ-MAD clip a detached eclipser can lose **every cadence inside its own
eclipse**: the clip's σ is estimated from the out-of-eclipse level, so in-eclipse
points are outliers by construction. An order-16 Fourier series is then fitted
through a hole, and what it puts there is an extrapolation — which overshoots as
readily as it collapses. Over 40 EA refitted under both hygienes, 70% come out
shallower under v1 and **15% come out deeper**. Three worked examples: v1 leaves
0, 47 and 0 of the ~400 expected cadences in the eclipse window, and produces
templates 0.63×, 1.80× and 22.65× the PACE-T depth.

So "v1 makes eclipse templates shallow" understates it. The templates are not
shallow, they are **unconstrained**, and a depth read off one is not a
measurement of anything. Phase support says so directly
(`bench/template_eclipse_support.py`, 200 per class):

| class | eclipse window surviving, v1 | v2 | objects with <5% left, v1 | v2 |
|---|---:|---:|---:|---:|
| **EA** | **0.475** | **1.000** | **12.0%** | **0.0%** |
| **EB** | 1.000 | 1.000 | **16.0%** | **0.0%** |
| EW | 1.000 | 1.000 | 0.0% | 0.0% |
| ROT | 1.000 | 1.000 | 0.0% | 0.0% |
| RRab | 1.000 | 1.000 | 0.0% | 0.0% |

**EB is the row that matters most methodologically.** Its median support is
1.000 — by the median, the class is undamaged — while 16% of it is destroyed
outright. A class is a mixture: EB holds both contact systems the clip never
reaches and detached ones it empties. Reporting the per-class median is exactly
what the superseded `template_damage.py` did, and it is how this went unnoticed.

## Known limits

* **`sigma_real` is still biased upward where the fold is finer than the bins
  can follow** — 2.54× at 0.001 mag noise on an order-4 fold at 40 bins, falling
  to 1.01× at 200. `sigma_bins` now tracks the data (~100 cadences per bin, floor
  40, cap 200), which removes most of this at the cohort's cadence counts, but
  the cap is real: past ~200 bins the per-bin median starts following the noise
  and the estimate would run *low* instead, which is the dangerous direction.
  Within the cap the residual bias is upward, so it makes reduced chi-square
  smaller and QC more generous — a template is never rejected because the noise
  estimate was too small.
* **The blocked-CV score is cancellation-limited, not exact.** Assembling `X'X`
  from trigonometric moments differences `O(N)` sums, as does forming
  `|y − Xb|^2` as `y'y − 2b'X'y + b'X'Xb`, leaving ~1e-7 on a CV of order 1 at
  order 16 — where the normal equations are genuinely ill-conditioned. This is
  not the moment route's fault: an explicit dense refit disagrees with a
  from-scratch training-design refit by the same 5e-9, and routing the residual
  through an explicit test design (measured) does not reduce it while costing 2×.
  Adjacent orders differ by ~1e-2 relative and a losing order 16 loses by a
  factor of 300, so it cannot move an argmin; asserted at its true size rather
  than behind a loose tolerance. The grid template itself is exact to 3.8e-12.
* **What now limits the fold is `P_refined`, and only for the short-period
  classes.** With sampling gone, the remaining way to blur a template is to fold
  at the wrong period, which drifts phase by `(T_span/P)*(dP/P)` cycles. The
  cohort is protected by an accident of its own periods: the median object
  completes only **4 cycles** in a sector, so even `dP/P = 1e-3` moves its
  template by 0.7% — comparable to the sampling error just removed. The tail is
  where it bites, because the drift scales with cycle count:

  | `dP/P` | median template change | p90 |
  |---|---:|---:|
  | 1e-5 | 0.0% | 0.1% |
  | 1e-4 | 0.1% | 1.1% |
  | 1e-3 | 0.7% | 10.3% |
  | 3e-3 | 2.0% | 20.9% |

  By class at `dP/P = 1e-4`: EW 2.0% (90 cycles), EA 0.5% (15), GCAS and ROT
  0.1% (3). So S1's period precision is worth roughly 20x more on an EW than on
  a ROT, and any future work on period accuracy should be scored on the
  short-period classes rather than on the cohort median, which cannot see it.
  Measured on 150 qc-pass objects by refolding at a perturbed period.
* **A 200-point grid cannot resolve a feature below ~1% of the period**, and the
  `Q99.5 − Q0.5` normaliser drops one grid point per side. Real EA eclipse
  durations sit well above this (S2 anchor: median 46 cadences on the floor), but
  it is a floor the spec's grid choice imposes, not one this stage can lift.
* **Re-running S3 obliges a re-run of S2.** `char.template_skew` reads
  `template_rel` / `cls` / `qc_pass` out of `templates.h5` to fill `asym_med` /
  `asym_iqr`, so those columns in `char_table.parquet` describe whichever
  templates were on disk when S2 last ran. They are not recomputed automatically
  and nothing checks the two artifacts agree.
