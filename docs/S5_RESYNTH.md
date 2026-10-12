# S5 — resynthesis

Spec: `ztf_procedure.tex` sec. Resynthesis.
Code: [`stages/s5_resynth.py`](stages/s5_resynth.py), painted by
[`paint.py`](paint.py) with the knobs [`stages/s5_calibrate.py`](stages/s5_calibrate.py)
chose.
Tests: [`tests/test_resynth.py`](tests/test_resynth.py) (9 invariants).

One synthetic curve is a **real template** painted onto a **real observing
window** at a period and amplitude **drawn from the class prior**. Nothing about
the label comes from the source object: not from the morphology (S3 stored the
shape in phase, with the period divided out) and not from the window (S4 threw
the magnitudes away). That is the property everything else rests on, and it is
the first test in the file.

This stage is the product. A defect here is not a crash — it is a training set
that teaches the wrong thing, and every downstream number stays plausible.

---

## Departures from the spec

Each is deliberate, each is measured, and each has a flag that restores the
frozen behaviour so the size of the difference stays visible.

### 1. The template gate is on depth-over-noise, not `qc_pass`

The spec paints every non-alias, non-hold-out, foldable template and says
explicitly that `qc_pass` is *not* in the predicate — 58,060 shapes, of which
54.5% pass QC. Measured, the QC-fail half is not one population:

| class | QC-fail templates, `amp_range / 2 sigma_real` |
|---|---|
| DSCT | 0.80 |
| RRcd | 0.93 |
| GCAS | 1.00 |
| YSO | 1.02 |
| EW | 1.16 |
| **EA** | **29.5** (vs 12.2 for its QC-*pass* templates) |

For most classes a QC-fail shape has peak-to-peak *below its own fit residual*:
the "morphology" is a noise realisation, and painting it teaches a shape no star
has. EA fails the other way — those are real deep eclipses the Fourier fitter
could not model, failing on `chi2_red = 15.1`, and dropping them would remove
the deepest eclipses in the set.

A blanket keep and a blanket drop are therefore both wrong. The gate is on the
quantity that actually matters, `amp_range / (2 sigma_real) >= 2.0`, and
`qc_pass` is not used. It keeps 26,830 of 58,060 shapes (41.1%), including 903
EA shapes `qc_pass` would have rejected.

`--template-gate {depth,qc,none}`.

### 2. The knobs are not all class constants

The spec draws only the phase warp per curve, and says phase drift "is always
the small route default and is never overwritten". Both are departures here:
the drift is calibrated, and `knob_het` spreads `(amod, red_frac, phase_drift)`
per curve by a unit-median log-normal.

Without it the synthetic population is far too homogeneous — the synthetic
theta IQR was 8% of the real one for Cepheids and 19% for HADS. A model trained
on that never meets the hard quarter of the population it is deployed on. See
[S5_CALIBRATE.md](S5_CALIBRATE.md).

### 3. `theta` is reported on two rulers

`theta_synth` is `theta` at the exact drawn period — the honest per-curve
difficulty, and the right label for anything downstream, because for a synthetic
curve the period really is known.

`theta_snap` is `calibrate.theta_refined_like`, the minimum over the 81-point
local snap grid. That is the ruler `char_table.theta_med` was measured with on
real data, so **`theta_snap` is the only one comparable to the real target** and
it is what the floor check uses. Comparing `theta_synth` against `theta_med`
compares an unminimised number against a minimised one and reads high, which is
the dangerous direction: it can make a population that is actually too easy look
like it clears the floor.

Both use this pipeline's 15-bin origin-averaged PDM, not the spec's 10-bin
single-origin copy.

### 4. The donor is drawn noise-matched, not uniformly

**This is the defect this stage was built to find.** The spec picks a donor
window at random. But the donor sets `donor_white / (0.5 A)`, the
noise-to-amplitude ratio, and for every low-amplitude class *that ratio is the
difficulty*. `s5_calibrate` already draws its donor to reproduce the class's
real distribution of it — so painting the product with uniform donors applies
knobs fitted on one population to a different one.

Measured on a 400/class run, uniform donors gave:

| class | real `w` | painted `w` | ratio |
|---|---|---|---|
| YSO | 0.369 | 0.023 | **0.06x** |
| RRab | 0.0115 | 0.0036 | 0.31x |
| HADS | 0.0270 | 0.0093 | 0.34x |
| RRcd | 0.0200 | 0.0071 | 0.36x |
| EB | 0.0147 | 0.0055 | 0.38x |
| EW | 0.0199 | 0.0075 | 0.38x |
| EA | 0.0322 | 0.0171 | 0.53x |
| ROT | 0.4333 | 0.2386 | 0.55x |
| DSCT | 0.6207 | 0.4445 | 0.72x |
| Cepheids | 0.0048 | 0.0050 | 1.06x |
| GCAS | 0.2993 | 0.6538 | **2.18x** |

Synthetic YSOs were painted onto windows sixteen times quieter than the ones
real YSOs live in. Six classes then landed **below** the theta floor the
calibration had just cleared — RRcd 0.91x, EA 0.95x, EB 0.96x, EW 0.96x, DSCT
0.97x, HADS 0.97x — while GCAS overshot to 1.43x.

The failure mode is worth naming, because it is the third instance of it in this
pipeline: **the difficulty was still roughly right, but delivered by the wrong
mechanism.** Injected red noise took over the job the photometry was supposed to
do. Nothing crashed and no aggregate looked absurd; only checking the
noise-to-amplitude ratio *itself*, against the real one, exposed it.

With the donor matched, the same 400/class run puts every class on or above its
floor:

| class | uniform | noise-matched |
|---|---|---|
| RRcd | 0.91x | **1.00x** |
| EA | 0.95x | 1.02x |
| EB | 0.96x | 1.11x |
| EW | 0.96x | 1.00x |
| DSCT | 0.97x | 1.00x |
| HADS | 0.97x | 1.03x |
| Cepheids | 1.06x | 1.08x |
| RRab | 1.02x | 1.04x |
| ROT | 1.01x | 1.17x |
| GCAS | 1.43x | 1.21x |
| YSO | 0.99x | 1.23x |

Median SNR moves with it, to values the survey actually produces: GCAS 1.5 ->
3.6, EB 181 -> 62, RRab 279 -> 89.

`--donor-match {noise,uniform}`.

### 5. The paint carries the S5 fixes

Log-normal amplitude envelope, amplitude-sharing beat, additive envelope for
eclipsers, calibrated red-noise correlation time, per-curve glitch rate. See
[`paint.py`](paint.py) and [S5_CALIBRATE.md](S5_CALIBRATE.md).

---

## Safety checks carried in the product

Every curve stores `p_ratio` (`P_hat / P` from the frequency-resolved PDM
search) and `recovered` (`p_ratio` within 10% of `1/3, 1/2, 1, 2, 3`). The
calibration's bar is `R_synth >= 0.9 R_real`; carrying it per curve means any
consumer can filter on findability without re-deriving an 80 ms period search,
and means the stage verifies itself against `calibration_report_*.parquet`
rather than being trusted. `--no-recovery` turns it off.

## Storage

Times and `magerr` are **not** duplicated. Each curve stores `donor_index` (into
the compacted eligible pool) and `donor_sample_row` (into `donors.h5`), and the
window is read back from `donors.h5` — the same decision S4 made when it stored
`t0` plus a float32 offset instead of an absolute float64 time. Duplicating them
would add ~21 GB and buy nothing.

`mag` is float32 in one ragged array with `offsets`, lzf-compressed.

## Splits

Train/val/test at 80/10/10, **partitioned by `template_id` within each class**,
so a morphology never appears on both sides of the split. Donors are *not*
split-restricted: a window is not a label, and restricting them would shrink the
window pool by 10x for the rare classes without removing any leak.

## Open policy questions

Both are the user's calls, not the code's:

### 1. The class prior is a period prior

15,000 curves per class looks neutral and is not. ROT and GCAS are 84% of the
real prior-eligible cohort and both are long-period, so an equal split squeezes
them to 18% and takes the period marginal with it:

| scheme | KL(synth‖real) | P>8 d coverage | P~0.3 d | RRcd | YSO |
|---|---|---|---|---|---|
| balanced | 0.262 | 0.39x | 4.37x | 15,000 | 15,000 |
| **sqrt(N)** | **0.041** | **0.73x** | **2.01x** | **3,080** | **4,649** |
| N^0.75 | 0.007 | 0.89x | 1.33x | 1,001 | 1,856 |
| real prior | 0.000 | 1.00x | 1.00x | 289 | 658 |

Balancing trains the model at 0.39x the long-period rate it is deployed at,
which is the band it is already weakest in, and over-samples P~0.3 d by 4.4x.
`sqrt` also cuts the morphology reuse where it is worst — RRcd 158x -> 32x,
Cepheids 114x -> 27x — at the cost of DSCT going 51x -> 69x, since sqrt weights
by real cohort size while the shapes are gated separately and only 6% of DSCT
templates clear the depth gate.

`--class-weight {balanced,sqrt,real}`; the default stays `balanced`.

### 2. Donors are not split-restricted, and the measurement says that is fine

The concern is that a window shared between train and test leaks the label.
Measured, it does not: the largest correlation between log P and any window
property in the synthetic product is |r| = 0.09 (DSCT, n_points, ~1.8 sigma at
n=400), against 0.19 in real data. The synthetic window is *less* period-
predictive than the real one, which is what the design intends — the donor is
drawn independently of the period, and the only channel that exists is
noise-matching -> amplitude -> period through the real A|P relation.

Splitting would also be free (2.64x donor reuse either way). The reason not to
bother is that a random donor split does not test anything a shared pool
doesn't: train and test windows would be statistically identical.

The version that *would* buy something is a **sector-held-out** evaluation set.
The pool spans 103 sectors, sectors 1-67 with hundreds to thousands of donors
each, and new TESS sectors keep arriving — so "windows from cameras and epochs
the model has never seen" is the actual deployment condition. It belongs as an
**additional** diagnostic set, not as the primary split, because sector also
carries duration and noise and would confound test difficulty with it.
