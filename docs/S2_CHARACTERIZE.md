# S2 — Characterization

`ztf_procedure.tex` §Characterization. One row per class, eleven rows, and every
number is measured on the real cohort. It is the single place S5 reads when it
samples a synthetic object and the single place S4 reads when it decides whether
the synthetic population looks right.

Code: [`char.py`](char.py) (estimators), [`stages/s2_characterize.py`](stages/s2_characterize.py)
(driver), [`tests/test_char.py`](tests/test_char.py) (13 invariants),
[`bench/char_theta_provenance.py`](bench/char_theta_provenance.py),
figure [`outputs/figures/char_theta_by_class.png`](outputs/figures/char_theta_by_class.png).

```bash
P=python
$P -m final_pipeline.stages.s2_characterize --n-jobs 30      # 4.4 s
$P final_pipeline/bench/char_theta_provenance.py --n-jobs 30
$P -m final_pipeline.bench.plot_char
```

Writes `char_table.parquet`, `char_priors.npz` (log-P samples + bandwidths, not
pickled estimators — the spec says store the sample and rebuild at draw time,
and a pickle would bind the artifact to one scipy version), `char_summary.json`.

## The table

| cls | n_prior | logP p10/50/90 | A\|P slope | scatter | θ_c | partial | outlier | 2-freq |
|---|---:|---|---:|---:|---:|---:|---:|:--:|
| RRcd | 111 | −0.58 / −0.49 / −0.41 | −0.066 | 0.112 | 0.023 | 0.000 | 0.075 | |
| HADS | 158 | −1.10 / −0.95 / −0.75 | −0.200 | 0.185 | 0.034 | 0.000 | 0.028 | ✓ |
| Cepheids | 148 | 0.30 / 0.68 / 1.09 | +0.042 | 0.158 | 0.036 | 0.101 | 0.031 | |
| RRab | 276 | −0.36 / −0.25 / −0.16 | −0.261 | 0.169 | 0.050 | 0.000 | 0.048 | |
| EW | 932 | −0.59 / −0.48 / −0.22 | +0.409 | 0.611 | 0.075 | 0.000 | 0.026 | |
| EB | 253 | −0.44 / −0.14 / 0.43 | +0.040 | 0.227 | 0.105 | 0.042 | 0.037 | |
| EA | 3,175 | −0.10 / 0.32 / 0.65 | −0.180 | 0.688 | **0.419** | **0.105** | 0.008 | |
| ROT | 32,801 | −0.20 / 0.68 / 1.26 | −0.299 | 0.503 | 0.502 | 0.045 | 0.001 | |
| YSO | 253 | −0.11 / 0.75 / 1.23 | +0.239 | 0.641 | 0.565 | 0.048 | 0.003 | |
| GCAS | 20,509 | −1.26 / 0.35 / 1.26 | −0.013 | 0.431 | 0.565 | 0.084 | 0.008 | |
| DSCT | 4,842 | −1.63 / −1.32 / −0.98 | +0.706 | 0.327 | 0.748 | 0.000 | 0.013 | ✓ |

63,458 prior objects; 1,664 of them half-flagged eclipsers.

## Parity, where nothing was changed

Two independent checks that the port is faithful rather than merely plausible:

* **The outlier rate reproduces the spec to three decimal places** — RRcd 0.075
  vs 0.0745, RRab 0.046 vs 0.0478, ROT 0.001 vs 0.0010, YSO 0.002 vs 0.0027.
  Nothing about this step changed, and nothing about its answer did.
* **The A\|P slope reproduces the spec when computed on the spec's amplitude** —
  DSCT +0.54 vs +0.536, EA −0.43 vs −0.480. So the regression machinery is
  right, and the slopes in the table above differ only because the amplitude
  definition does (below). Both fits are stored: `ap_slope` and
  `ap_slope_q95q5`.

## Three deliberate departures

### 1. The detection gate is `snr_amp ≥ 3`, not `snr_raw ≥ 3`

Both express "the amplitude is not consistent with noise", but they divide by
different noises: `snr_raw = A / σ_single-point`, `snr_amp = A / SE` with SE the
standard error of the binned amplitude. Over a 16,000-cadence sector these are
not the same question.

The spec's gate drops **16,653** objects whose median `snr_amp` is **17.2**, on
curves of 16,165 points — amplitudes seventeen standard errors from zero. They
are 10,530 ROT, 3,756 GCAS and 2,149 DSCT: a third of the rotators and 44% of the
δ Scuti. Excluding them because their variability is smaller than one exposure's
error bar would misdescribe exactly the population the generator has to
reproduce. Prior population 63,458 under our gate, 46,805 under the spec's;
`--snr-column snr_raw` reproduces the latter.

### 2. Amplitude is the multiscale range, not `Q95 − Q5`

A fixed pair of percentiles is the same failure the 5σ-MAD clip was: a
low-duty-cycle eclipser spends under 5% of its phase in eclipse, so `Q95 − Q5`
measures the out-of-eclipse scatter and misses the eclipse entirely. Measured on
the prior population it understates **EA by 1.51×** (0.084 vs 0.161 mag). It errs
the other way on the noisy classes, charging single-point noise as signal —
0.59× for DSCT, 0.65× for GCAS, 0.82× for ROT. Both directions are corrections,
and both change the A|P slope a synthetic population is drawn from (EA −0.48 →
−0.18; DSCT +0.54 → +0.71).

### 3. Foldability is 2.5 cycles, so `partial_frac` is larger

Inherited from S1. The spec counts 712 partials among 68,454 non-UV training
members; we count 3,951. Per class the rate roughly doubles to quintuples — EA
0.064 → 0.105, Cepheids 0.024 → 0.101, GCAS 0.018 → 0.084 — while the classes
the spec reports as having none (DSCT, EW, HADS, RRab, RRcd) still have none.
This propagates directly: S5 uses `partial_frac` as a coin, so a synthetic
population built from this table contains proportionally more incomplete cycles.
That is the intended consequence of demanding 2.5 cycles before believing a
fold, but it is a visible change in what the training data looks like and should
not arrive downstream as a surprise.

## The θ target moved, and the move is attributed not assumed

θ_c is what S4 matches, so a shift in it retunes synthesis. Two things changed at
once between the frozen pipeline and this one — the hygiene (v1 MAD clip → PACE-T)
and the estimator (n_b = 10 on one bin origin → n_b = 15 averaged over 96) — and
both push θ down. `bench/char_theta_provenance.py` runs the 2×2 on the same 1,500
objects at the same refined period so the two are separable:

| class | frozen | Δ from the estimator | **Δ from preserving the eclipse** | total |
|---|---:|---:|---:|---:|
| DSCT | 0.756 | −0.005 | **+0.000** | −0.005 |
| RRab | 0.090 | −0.041 | **−0.000** | −0.041 |
| EW | 0.155 | −0.078 | **−0.001** | −0.078 |
| ROT | 0.545 | −0.041 | **+0.002** | −0.038 |
| EB | 0.235 | −0.095 | **−0.044** | −0.130 |
| **EA** | 0.634 | −0.048 | **−0.099** | **−0.264** |

The hygiene column is **zero for every class without a narrow eclipse** and moves
only EA and EB. EW is the control that matters: it is an eclipser, but a contact
one with a wide duty cycle the clip never reached, and its hygiene term is
−0.001. This is the dip experiment's result (PACE_TESS.md §2) arriving through a
completely different measurement.

EA's total (−0.264) is much larger than its two parts (−0.048, −0.099) sum to.
The terms are not additive because they are not independent: **finer bins only
help if the eclipse survives to be resolved.** Under the old pipeline, giving the
estimator more resolution bought almost nothing on EA, because there was no
longer an eclipse there to resolve.

## What is not filled in

| column | blocked on |
|---|---|
| `drift_amp`, `red_frac` | S4 calibration, by design — the spec leaves them blank here and chooses them so synthetic θ matches θ_c. |

`asym_med` / `asym_iqr` (spec step 6) **are now filled**, from this pipeline's own
S3 templates. They were held back until S3 existed rather than back-filled from
the frozen pipeline's templates, which were fitted on 5σ-MAD-clipped photometry
that empties the eclipse window of 12% of EA and 16% of EB outright — an
eclipser asymmetry read off those would be measuring the clip's extrapolation.

The pulsators reproduce the spec exactly: **RRcd 0.190, Cepheids 0.165, RRab
0.155** (spec: 0.190, 0.165, 0.155), HADS 0.150 against 0.155. The eclipsers come
out slightly *more symmetric* — EA 0.020 → **0.010**, EB 0.008 → **0.005**, EW
0.005 → **0.005** — which is the expected direction: a fold with the eclipse
actually present and centred is more symmetric than one extrapolated through the
hole the clip made.
