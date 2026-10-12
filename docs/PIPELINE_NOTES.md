# TESS final pipeline

Rebuild of the TESS synthetic-generator pipeline, one frozen stage at a time.
Reference implementation: `generalization_tess/code/tess_repro/datasets/`.
Spec: `../ztf_procedure.tex`. Open decisions: `../PROGRESS.md`.

    config.py              paths + frozen constants
    bank.py                read-only access to tess_combined.h5
    hygiene.py             S0 hygiene, steps 1-2
    pace_tess.py           S0b outlier policy (PACE_TESS.md)
    s1.py                  S1 period refinement (S1_REFINE.md)
    char.py                S2 characterization (S2_CHARACTERIZE.md)
    templates.py           S3 templates (S3_TEMPLATES.md)
    donors.py, holdout.py  S4 donors + hold-out (S4_DONORS.md)
    stages/                one cohort driver per stage
    tests/test_s0_parity.py  parity against the live reference function
    outputs/               artifacts

## Stages

### S0 hygiene, steps 1-2 — done

    1. retain a point iff t, m and sigma are finite and 0 < sigma < 0.5 mag
    2. sort the survivors by time

`hygiene.clean` is bit-identical to the opening of
`period_refine.clean_lc_tess`, verified by `tests/test_s0_parity.py`, which
imports that function from the release tree rather than transcribing it. The
iterative 5-sigma-MAD clip that follows in the reference is deliberately not
part of this stage; it is the contested step and is resolved separately.

Artifacts are a manifest, not a rewritten bank: the cut removes 2,794 of
1.09e9 points, so the exact rejected positions are kilobytes where a copy of
the surviving photometry would be ~17 GB. Downstream stages reapply the mask
on read.

    outputs/s0_hygiene.parquet          one row per object, rejection by cause
    outputs/s0_hygiene_drops.parquet    (sample_id, raw_index) of every rejection
    outputs/s0_hygiene_summary.json     cohort totals + per-class table

Result on the full cohort (69,295 objects, 471 s, 32 workers):

| | |
|---|---:|
| raw points | 1,092,226,800 |
| dropped | 2,794 (0.000256%) |
| — non-finite | 0 |
| — sigma <= 0 | 0 |
| — sigma >= 0.5 | 2,794 |
| objects touched | 54 |
| objects needing the sort | 0 |
| objects with duplicate timestamps | 0 |
| objects below N >= 50 | 0 (min kept 2,485) |

Every rejection is the upper sigma bound; the finiteness and positivity tests
never fire, the sort is a no-op on every object in the cohort, and the
`MIN_POINTS = 50` floor is three orders of magnitude below the smallest curve.
The step is a safety rail, not a filter. It is kept for exactly that reason,
and because it costs one masked pass over arrays that are being read anyway.

## Run

    python -m final_pipeline.stages.s0_hygiene --n-jobs 32
    python final_pipeline/tests/test_s0_parity.py

---

## Stage S0b — outlier rejection (PACE-T)

`hygiene.py` stops before the frozen reference's 5σ-MAD clip. That clip is
replaced, not restored, by **PACE-T** in [`pace_tess.py`](pace_tess.py) — the
TESS retuning of the ZTF PACE method in `data_refine/lc_hygiene_v2.py`.

The full measurement is in [`PACE_TESS.md`](PACE_TESS.md). Headline, all on
real SPOC 2-min photometry with Gao+2025 ground truth:

| | status quo 5σ MAD ×3 | PACE-T |
|---|---:|---:|
| signal retention (1,761 LCs, injected artifacts) | 92.6% | **99.9%** |
| — EA only | 48.1% | **99.8%** |
| cosmic ray / dump / ramp / aperture recall | 60 / 19 / 13 / 67 | **89 / 54 / 49 / 79** |
| EA cadences deleted on real data | 8.091% | **0.180%** |
| EA deletions enriched at eclipse phase | 6.06× | **1.86×** |
| injected eclipses ≥0.05 mag **erased entirely** | **83.5%** | **0.28%** |
| — depth recovered / true depth, median | **0.000** | **1.000** |
| out-of-eclipse cadences falsely deleted | 0.073% | **0.032%** |

The last three rows come from [`bench/dip_recovery.py`](bench/dip_recovery.py),
which injects geometric eclipses of **known** depth, duration and shape into real
TESS light curves — so "did the clip eat the eclipse" is an exact per-cadence
count rather than a ratio against an uncleaned reference that is itself full of
artifacts. It supersedes `bench/template_damage.py`, which had no ground truth
in it. Figure: [`outputs/figures/dip_recovery.png`](outputs/figures/dip_recovery.png).

The one honest caveat: PACE-T does have a failure boundary, at about **7
cadences on the floor of a single eclipse** (~15 min), below which an eclipse is
genuinely indistinguishable from a momentum dump. **1.0%** of real EA/EB/EW fall
below it; the median sits at 46 cadences, seven times clear. Both production
paths are covered: PACE-T's no-period tier (15.7% of the cohort, 4.9% of EA)
gives identical eclipse preservation and deletes 4× less clean photometry. The
5σ-MAD clip has no such boundary — it erases a 275-cadence, 0.8 mag eclipse exactly as
completely as a 2-cadence one, because duration was never what it tested.

PACE-T dominates the status quo on every axis at once. Two deliberate
departures from ZTF PACE, both forced by 2-min cadence and both benchmarked:
witnesses are combined **conjunctively** (a contiguous run is not evidence of
signal on TESS — a scattered-light ramp is also contiguous), and the
**level-shift test is off by default** (on TESS a contiguous offset run is what
an eclipse looks like).

### Entry point

```python
from final_pipeline.hygiene_switch import clean_lc     # TESS_HYGIENE=none|v1|v2, default v2
t, m, e = clean_lc(time, mag, magerr, periods=[P], flux=flux)
```

`TESS_HYGIENE=v1` reproduces `period_refine.clean_lc_tess` bit for bit.

### Reproducing

```bash
P=python
$P final_pipeline/tests/test_pace_tess.py                              # 8 invariants
$P final_pipeline/bench/bakeoff.py         --per-class 150 --n-jobs 30 # ~6 min
$P final_pipeline/bench/cost.py            --per-class 150 --n-jobs 30
$P final_pipeline/bench/robustness.py      --per-class  60 --n-jobs 30
$P final_pipeline/tests/test_dip.py                                   # 11 invariants
$P final_pipeline/bench/dip_recovery.py --hosts 150 --n-jobs 30       # ~5 min
$P final_pipeline/bench/dip_recovery.py --hosts 150 --sweep npe --skip-anchor \
     --out final_pipeline/outputs/dip_recovery_npe.parquet            # the boundary
$P -m final_pipeline.bench.plot_dip_recovery
$P final_pipeline/bench/template_damage.py --per-class 200 --n-jobs 30 # SUPERSEDED
```

Outputs land in `final_pipeline/outputs/` as `.parquet` plus the console report
in the matching `.log`.

---

## Hygiene steps 4–6

Step 4 reduces time to the first remaining epoch, `t' = t − t₁`, in float64.
Step 5 marks an object not foldable below `MIN_POINTS = 50`. Step 6 is the
*absence* of two filters — no absolute-time window, no magnitude-zero-point
window — so it is written as named constants and an executable test rather than
left as silence, because it is the one place this pipeline deliberately differs
from `data_refine/lc_hygiene.py` (which applies `HJD_MIN/HJD_MAX` and
`MAG_MIN/MAG_MAX`). TESS magnitudes here are instrumental, `mag_mean ≈ −11`, so
the ZTF window of 8–23 would delete the entire cohort.

Two implementation notes:

* **`t₁` is returned, not discarded.** It is the object's absolute BTJD origin
  and nothing else downstream records it once the curve is in relative time.
* **Step 4 runs where §Hygiene puts it, immediately after cleaning.** The frozen
  reference applies `t - t[0]` at `tess_repro/datasets/period_refine.py:207`, *after* the
  optional subsample to `max_points`, while computing the baseline `T` from the
  full cleaned curve — so there `t₁` and `T` refer to different curves. Here they
  refer to the same one, and the origin does not move when a later stage
  subsamples. For folding the two differ only by a constant phase offset.

### Entry point — the whole section in one call

```python
from final_pipeline.hygiene_switch import prepare_lc
p = prepare_lc(time, mag, magerr, periods=[P], flux=flux)
p.t          # relative time, float64, p.t[0] == 0.0 exactly
p.t1         # absolute BTJD origin removed by step 4
p.folded     # step 5
p.detail     # policy diagnostics + reject_index
```

### Stage driver

`stages/s0b_hygiene_full.py` runs steps 1–6 over the cohort and writes
`hygiene.parquet` (one row per object), `hygiene_rejects.parquet` (the position
in the step-1/2-cleaned array of every cadence step 3 removed — manifest, not
copy) and `hygiene_summary.json`.

```bash
$P -m final_pipeline.stages.s0b_hygiene_full --n-jobs 30 --block 16
$P -m final_pipeline.stages.s0b_hygiene_full --hygiene v1 ...   # frozen clip, for comparison
```

Smoke run on the first 400 objects, 24 workers, 4.3 s:

| policy | convicted | of 6,543,001 | objects touched | EA fraction |
|---|---:|---:|---:|---:|
| `v2` PACE-T | 3,633 | 0.0555% | 171 | 3.84e-03 |
| `v1` frozen MAD clip | 12,084 | 0.1847% | 139 | **6.15e-02** |

The v1 figure reproduces `test_s0_parity.py`'s independently computed
12,084/6,543,001 exactly — two code paths, same number. The EA column is the
whole argument: the frozen clip removes 6.2% of EA cadences on these ten
objects, PACE-T removes 0.38%.

Tests: `tests/test_hygiene_steps.py` (9 invariants — origin exactness, float64
necessity, the gate boundary, both step-6 absences, and a round-trip proving the
reject manifest reproduces the returned curve for all three policies).

---

## S1 — period refinement

See [`S1_REFINE.md`](S1_REFINE.md). Two requested changes, both done and
benchmarked; one referee-proofing change adopted after measuring it; and one
problem found while measuring them and left switched off.

**No subsample.** Every statistic uses every surviving cadence. θ is vectorised
via `bincount`, so a full 81-point local refine on an 18,922-cadence curve takes
11.2 ms — faster than the reference's loop over its 5,000-point subsample
(15.9 ms). θ agrees with the reference to 8.2e-15. Full S1 is 86 ms/object,
≈ 21 min for the cohort. Removing the subsample also removes a seeded RNG, so S1
is now a pure function of the cleaned curve.

**`A_raw` is `multiscale_ptp`, not Q95−Q5.** Q95−Q5 returns 0.01005 mag on a
0.20 mag 1%-duty eclipse and 0.00977 mag on no eclipse at all — it does not
measure the eclipse, it measures the noise. The replacement takes the folded
peak-to-peak at every resolution on a ladder, subtracts the peak-to-peak noise
would have produced at that resolution in quadrature, and keeps the largest
survivor. Recovery is 0.96–1.05 of truth from duty 0.002 to 0.5, and **exactly
0.000 on a flat star**. On real EAs it is **2.196×** the incumbent — PROGRESS
#10's predicted ~2× understatement, measured and removed.

That fix forced a matched one: `snr_raw = A/σ_med` with `SNR_DETECT = 3` was
calibrated against a statistic worth ≈3.3σ on a flat star, so it was nearly
inert. With a true amplitude it would exclude 18% of the cohort (UV 88%, YSO
48%, DSCT 36%). S1 now gates on `snr_amp` — amplitude over the standard error of
a bin median at the scale it was measured on — which excludes 0.00%. Both are
written to the parquet.

**Routing is cross-fitted, so θ never grades its own optimisation.** `P_ref` is
the argmin of θ over the 81-point snap grid, so routing on that same θ would be
circular. Measured (`bench/theta_optimism.py`, 229 objects, all 12 classes):
the minimum-of-81 selection bias is **0.0008** in θ under a magnitude-permuted
null, against a 0.40 routing threshold — the 81 trials span ±8/T and are
strongly correlated, not 81 independent looks. The snap moves `P` at all for
only **14.4%** of objects; among those the gain is median **0.0735** and reaches
0.553, two orders above the null, concentrated in GCAS/ROT/YSO/EA. So the
refinement earns its keep and is not the curse.

`s1.theta_crossfit` removes the objection anyway: interleaved halves (so both
keep the full baseline and the identical 1/(5T) resolution), snap on one, score
θ on the other, average both directions. `characterize` routes on `theta_cross`
and falls back to `theta_refined` only when a half is under 50 cadences;
`P_ref`, the folds and the templates are unchanged. It reroutes **0.44%** of
objects, agrees with the in-sample θ to a median 0.0019 among movers, and
returns 0.9994 on pure noise where the in-sample minimum returns 0.9990. Cost is
one extra snap on half-length data (86 → ~140 ms/object). All three θ's
(`theta_table5`, `theta_refined`, `theta_cross`) are written to the parquet, and
`s1_refine_summary.json` records `routing_statistic` explicitly.

**θ is averaged over bin origins, which closed the `n_b` question.** θ at fixed
`n_b` depends on where the bin edges fall — a feature straddling an edge is
split across two bins and inflates both. On a 15%-duty V eclipse at `n_b = 10`
the spread over origins is 0.355, larger than θ itself, and the origin alone
decides the routing category in 5 of 15 benchmark cells. θ is now averaged over
`1440/n_b` origins (144 at `n_b = 10`), which is exact to 2.6e-15 against the
literal shift-the-origin loop and **free** — 17.1 ms vs 17.8 ms for an 81-point
grid — because all alignments are a regroup of one sub-binning via a single
cumsum. `align=1` restores the single-origin definition and still matches the
frozen `theta_pdm` to 1.3e-15.

Matched control over 31,200 refines: at `n_b = 10` recovery goes 50.0% → **69.7%**
overall and 18.0% → **53.4%** on narrow duty, with wide unchanged (86.2 → 87.1).
Most of the apparent resolution problem was alignment noise: the averaged
ladder is smooth (10→69.7, 12→69.2, 15→67.1, 20→65.8, 30→64.8, 50→64.6) where
the single-origin one is not (50.0, 59.7, 68.6, 57.9, 60.4, 59.8).

**`N_BINS = 15`**, a deliberate deviation from the spec's 10. It is not the
benchmark argmax — it costs 2.6pt overall against 10, all of it in wide duty,
and ties on narrow — but it sits on the flat part of the averaged curve and
1440/15 = 96 divides the alignment sweep exactly. `nbins=10, align=1`
reproduces the spec definition to 1.3e-15.

**Routing no longer runs on θ at all.** θ falls with `n_b`, so the inherited
`THETA_CLEAN = 0.40` / `THETA_QUASI = 0.70` cuts stopped meaning what they meant
at 10 — but recalibrating them was the wrong repair, because θ conflates
*narrow* with *incoherent*: a detached eclipser is strictly periodic and spends
most of its phase flat, and on the real cohort θ correlates with EA amplitude at
Spearman −0.42. The best achievable pure-θ rule scores macro-F1 0.636. What
ships instead is

```python
quasi_periodic   if drift >= 0.06                 # pdm.drift: waveform changes over the run
clean_periodic   elif theta_fine < 0.41           # theta at occupancy-chosen bins
complex          otherwise
```

macro-F1 **0.747** against **0.603** for the inherited pair — periodic 0.834,
quasi 0.670, complex 0.736. `drift` is a time-split minus interleaved-split
prediction error, so noise, amplitude and duty cycle cancel and only waveform
non-repetition survives; `theta_fine` then rescues narrow eclipsers (EA
0.405 → 0.040) without rescuing genuinely incoherent classes (DSCT 0.757 →
0.755). Split-half over 20 repeats holds 0.744 out of sample, and the optimum is
a plateau over `drift ∈ [0.04, 0.10] × theta ∈ [0.30, 0.60]`.

The fitting objective assigns **one type per class**, which real classes do not
have — EA holds both strictly repeating and genuinely drifting systems. So 0.747
is a floor, the per-class spread in the summary is signal rather than
miscalibration, and these two constants are not to be retuned toward per-class
purity. See S1_REFINE.md and `bench/threshold_calibration.py`.

---

## S2 — Characterization

The per-class description synthesis draws from: log-P prior, A|P relation, θ
target, partial-coverage rate, glitch rate, class flags. Eleven rows, UV
dropped. Full writeup in [`S2_CHARACTERIZE.md`](S2_CHARACTERIZE.md).

```bash
$P -m final_pipeline.stages.s2_characterize --n-jobs 30      # 4.4 s
$P final_pipeline/bench/char_theta_provenance.py --n-jobs 30
$P -m final_pipeline.bench.plot_char
$P final_pipeline/tests/test_char.py                         # 13 invariants
```

Two parity checks say the port is faithful: the per-class **outlier rate
reproduces the spec to three decimals** (RRcd 0.075 vs 0.0745, ROT 0.001 vs
0.0010), and the **A|P slope reproduces it exactly when computed on the spec's
amplitude** (DSCT +0.54 vs +0.536, EA −0.43 vs −0.480). Three deliberate
departures, each measured:

* **`snr_amp ≥ 3` rather than `snr_raw ≥ 3`.** The spec's gate drops 16,653
  objects whose median `snr_amp` is 17.2 over 16,165 points — a third of ROT and
  44% of DSCT — because their amplitude is below one exposure's error bar.
  Prior population 63,458, or 46,805 under `--snr-column snr_raw`.
* **Multiscale amplitude rather than `Q95 − Q5`** in the A|P relation. Fixed
  percentiles are the same failure the MAD clip was: they understate EA by
  **1.51×**, and overstate the noisy classes (DSCT 0.59×). Both fits stored.
* **`partial_frac` is larger** because foldability is 2.5 cycles, not 1.5 —
  3,951 partials against the spec's 712. S5 uses it as a coin, so this changes
  what the synthetic population looks like.

**The θ target moved, and the move is attributed.** Both the hygiene and the θ
estimator changed, and both push θ down.
[`char_theta_provenance.py`](bench/char_theta_provenance.py) runs the 2×2 on the
same 1,500 objects: the hygiene term is **+0.000 for DSCT, −0.000 for RRab,
−0.001 for EW, +0.002 for ROT** and **−0.099 for EA, −0.044 for EB**. Zero for
every class without a narrow eclipse — the dip experiment's result reached by a
different route. EA's total shift (−0.264) exceeds the sum of its parts because
finer bins only help once the eclipse survives to be resolved.

`asym_med`/`asym_iqr` are filled from **this** pipeline's S3 templates (never
back-filled from the frozen pipeline's, which were fitted on clipped
photometry). The pulsators reproduce the spec exactly — RRcd 0.190, Cepheids
0.165, RRab 0.155.

---

## S3 — Templates

One phase-folded template per template-source curve, stored as a dimensionless
200-point shape: the object S5 paints. Full writeup in
[`S3_TEMPLATES.md`](S3_TEMPLATES.md).

```bash
$P -m final_pipeline.stages.s3_templates --n-jobs 40   # 65,286 curves, 35 min
$P final_pipeline/bench/template_eclipse_support.py --n 200 --n-jobs 30
$P final_pipeline/bench/template_amplitude_audit.py
$P -m final_pipeline.bench.plot_templates
$P final_pipeline/tests/test_templates.py              # 18 invariants
```

Parity is close: `sigma_real` median **0.0018475** against the spec's 1.83e-3,
`qc_pass` **54.3%** against 52.8%, QC failures 93.4% SNR<3 as the spec says,
SuperSmoother never selected. The GP is taken by **31.2%** against the spec's
29.0% — it moved *toward* the spec when it stopped subsampling, from 23.1%,
which is the expected direction — and by **0.0% of EA/EB/EW/RRab/RRcd/Cepheids**,
since an ExpSineSquared kernel cannot represent an eclipse contact. Re-running
500 objects independently reproduces every stored array **bit for bit**.

Read per-class GP share on `qc_pass` only. DSCT swings 2.0% → 71.2% over all
objects but 43.6% over `qc_pass`, and the swing measures nothing: its median SNR
is 1.66 and every fitter scores CV ≈ 1.01, so the spread of median CV across the
ladder is 0.020 against 33.5 for EA. Where the spread is 0.020 the argmin is a
coin flip. A class is a mixture, and here it is a mixture of objects with a
folded signal and objects without one.

**No subsample, and no RNG selects data.** The spec caps the fit at 4,000
cadences (2,048 on its GPU path, padded with a validity mask) and draws them with
a salted `hash()` — and since the median curve here has 16,782 cadences, *every*
object is above the cap, so no frozen-pipeline template is reproducible run to
run and 76% of the median light curve was being discarded. The cap is a
batched-tensor constraint, not a statistical one, and both fitters here are now
O(N): the Fourier route assembles every normal equation the order ladder and the
blocked CV need from one pass of trigonometric moments, never building a design
matrix (exact to 3.8e-16/N against a dense `X'X`), and the GP replaces the points
in a phase cell by their weighted mean — the Gaussian sufficient statistic, exact
to 1.0e-14 on replicated inputs. Same decision S1 already made.

Measured, the cap cost the *Fourier* fit little: independent capped draws scatter
by 0.4–0.9% of amplitude, because a 5-to-33 parameter harmonic model is already
determined by 4,000 points. **The GP is where the loss was** — it subsampled
again, to 250 points, 1.5% of the curve, and sits 6.1% of amplitude from an exact
unaggregated GP where the new fit sits 2.5%. Held-out MSE cannot see any of this
(48.2% improve, median ratio 1.002): it is dominated by per-point noise, which no
template can reduce.

Four further departures, each forced by a measurement: `real_sigma`'s bins track
the data (~100 cadences per bin) instead of sitting at 40, which at 16,000
cadences was coarse enough to count fold structure as noise and inflate the
denominator of every score by 1–2%, and by 10% on EA; the Fourier fit is
unweighted with a 1e-4 ridge as the spec says, not inverse-variance weighted as
the frozen CPU path does; the template is stored relative to `m0` (absolute
instrumental magnitudes in float32 lose 1.6e-4 of relative precision, 1.1e-3 on
the faintest); and the shape is normalised by `Q99.5 − Q0.5` so its units match
S2's multiscale A|P — the spec's `Q97.5 − Q2.5` would leave EA synthetics 1.118×
too deep.

**The clearest result in the stage.** Comparing v1 and v2 template *depth* is the
wrong comparison: under the 5σ-MAD clip a detached eclipser loses every cadence
inside its own eclipse, and the order-16 fit then extrapolates through the hole —
overshooting as readily as collapsing (70% of EA come out shallower, **15%
deeper**). The templates are not shallow, they are **unconstrained**. Phase
support says it directly:

| class | eclipse window surviving, v1 → v2 | objects with <5% left, v1 → v2 |
|---|---:|---:|
| EA | 0.475 → **1.000** | 12.0% → **0.0%** |
| EB | 1.000 → 1.000 | **16.0%** → **0.0%** |
| EW / ROT / RRab | 1.000 → 1.000 | 0.0% → 0.0% |

EB is the methodological warning: its *median* says the class is undamaged while
16% of it is destroyed. A class is a mixture, and reporting the per-class median
is exactly what the superseded `template_damage.py` did.

---

**Still open: the alias blow-ups.** Cases landing >30% from the truth improve
from 34.3% to 28.4% under averaging but do not go away — alignment was not their
cause. Unexplained.

---

## S4 — Donors and hold-out

Full stage note: [`S4_DONORS.md`](S4_DONORS.md). A donor is an observing
*window*, not a light curve: the times TESS looked and how noisy each visit was.
Magnitudes are read once, reduced to a noise summary, and discarded, so a period
cannot leak from a donor into a synthetic label. The window follows the spec —
every acquired curve with `N >= 50` is a donor, partial coverage included, and
there is deliberately **no** outlier clip, because a downlink gap is a real gap
and must be available to paint onto.

**The contested step is the noise summary, and it is the MAD clip's failure
shape again.** The spec estimates the excess over the formal error envelope from
a *first difference*, `sigma_pp = 1.4826/sqrt(2) * median|dm|`. That is a
white-noise estimator only where the star is flat between adjacent cadences.
At 2-minute cadence a 72-minute HADS pulsator moves 2.8% of a cycle between one
point and the next, so `sigma_pp` measures the star — and S5 then repaints it as
white noise, on a template drawn class-blind from somewhere else.

The replacement is an order-2 finite difference. Both orders are exactly
unbiased on white noise (`Var(d_k) = sigma^2 C(2k,k)`), but a smooth signal's
leak falls from `|2 sin(pi dt/P)|` to its square.

| | EW | HADS | EB | RRcd | RRab | Cepheids | EA | DSCT | GCAS | ROT / YSO / UV |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| painted-noise inflation, spec / k=2 | **2.14×** | **2.02×** | 1.37× | 1.25× | 1.22× | 1.11× | 1.06× | 1.05× | 1.03× | 1.00× |

For **3,392 donors the production excess is exactly zero while the spec's is
positive**: all of their "excess over the formal envelope" was the star. RRab and
RRcd have a median excess of zero under k=2 and 2.1e-3 mag under the spec.

The cohort median moves only 1.15×, and that is the point — 85% of the cohort is
ROT and GCAS, the classes the estimator was always right about. **5.2%** of
donors carry an excess more than twice too large, and donors are drawn
class-blind, so that is 5.2% of *every* class's training set. Same lesson as EB's
undamaged median in S3: the summary statistic is what hid it.

**The proof is a subtraction, not a correlation.** Remove each object's own S3
template from its photometry and recompute both estimators on the residual: the
fold accounts for **97.1%** of the gap's variance on `clean_periodic` objects
(EW 99.9%, HADS 98.7%, EB 98.5%), and cohort-wide **the two estimators agree to
0.8% once the fold is gone** (`res_d1/res_d2` = 1.008 against 1.129 raw). On
`quasi_periodic` and `complex` objects the gap is mostly *not* the fold but
smooth red power — still not white noise, so it still must not sit in
`sigma_excess`, but it belongs to `red_frac` rather than to the template.
Restricting the estimator to PACE-T-acquitted cadences moves the worst object
0.92×, so it is not the artifacts either.

**What the wrong number was propping up.** Painted white noise falls short of the
real residual scatter about the template by 30–65% for *every* class under
*both* estimators — a pre-existing, universal deficit. The spec estimator
accidentally closed it for EW (0.97 of `sigma_real`) and HADS (0.76) alone, by
the wrong mechanism. The correction does not open a new hole, it makes an
existing one uniform, which is what calibration needs — but it does make
`drift_amp` / `red_frac` load-bearing: until they land, S5 curves are cleaner
than real ones for every class.

Times are stored as float64 `t0` plus float32 offsets: a float32 *absolute* BTJD
quantises to 17 s, an eighth of a cadence, while offsets round-trip to 0.165 s
worst case over the cohort, verified against the bank with `magerr` bit-exact.
Same trick, and same reason, as `template_rel` in S3. It is a schema break from
the frozen donor library (`time` -> `t0` + `time_offset`, `class` -> `cls`) and
fails loudly, not silently.

**Hold-out.** 10% per class, seed 12345, non-UV train members with
`0 < P_ref <= 27 d`; one list removes a star from the template pool and the donor
pool at once. Each class is now seeded independently from `(12345, crc32(class))`
so one class's draw cannot be moved by another's presence. The pool is 67,534
against the spec's 66,896, and the whole difference is the hygiene fix: **291**
EAs in the frozen table refine past 27 d and leave scope, against **2** in ours,
because a period refined on a fold whose eclipse has been deleted wanders.

With `sigma_pp_spec` the stage reproduces the spec exactly — 69,295 donors,
median window 16,170 points, `med_cad` 0.001389 d, 47,866 donors with
`sigma_ex > 0`, median excess 1.910e-4 mag — so the departure is a decision, not
a discrepancy.

### Run

```bash
python -m final_pipeline.stages.s4_holdout
python -m final_pipeline.stages.s4_donors --n-jobs 30
python -m final_pipeline.bench.noise_estimators  --per-class 300 --n-jobs 30
python -m final_pipeline.bench.excess_provenance --per-class 120 --n-jobs 30
python final_pipeline/tests/test_donors.py
```

## S5 — Calibration of the paint knobs

    python -m final_pipeline.stages.s5_calibrate --protocol joint \
        --n-cal 800 --n-real 1200 --n-donor 62542 --n-jobs 30 \
        --donor-match noise --outliers --write-char --tag global_tau

Picks one setting of (`drift_amp`, `red_frac`, `phase_drift`, `beat_scale`,
`red_tau_frac`) per class and writes them into `char_table.parquet`.  Selection
is a **floor, not a centre**: the synthetic class may be harder than the real
one, never easier, subject to `R_synth >= 0.9 R_real`.

Full stage notes, the eight defects found in the frozen calibration, and the
list of mechanisms still not modelled: **`S5_CALIBRATE.md`**.

Two things to know before changing anything here:

- `theta` is measured with `final_pipeline.pdm` (15 bins, origins averaged), the
  same ruler that produced the `theta_med` targets.  The frozen generator
  carried its own 10-bin single-origin copy; comparing a synthetic theta from
  one ruler against a real target from another is not a calibration.
- The recovery search grid is uniform in **frequency**, `df = 1/(4T)`.  A
  relative *period* step -- what the spec used -- is the wrong yardstick and was
  7x too coarse at short P, which is why the frozen run measured real EW
  recovery as 0.24 when it is 1.00.
- The pick keeps a **2% margin** above both floors (`UNDER_MARGIN`).  "As close
  above 1.00x as possible" placed three classes within 1% of the floor, which is
  narrower than the 0.6-2.4% bootstrap SE of the measurement that set it.
  `stages/s5_reselect.py --margin` re-applies any margin to a saved grid at zero
  compute cost.

## S5 — Resynthesis

    python -m final_pipeline.stages.s5_resynth \
        --per-class 15000 --n-jobs 30 --out outputs/synth.h5
    python -m final_pipeline.bench.verify_synth --synth outputs/synth.h5 \
        --report outputs/calibration_report_<tag>.parquet

Paints the calibrated population: a real template on a real observing window at
a period and amplitude drawn from the class prior.  ~35 min for 165,000 curves.
**Never ship a run that has not passed `verify_synth`** -- it is the only thing
that checks the product against the numbers the calibration was pinned to.

The donor policy and the template gate must be the same in both stages, and were
not: see **`S5_RESYNTH.md`**.
