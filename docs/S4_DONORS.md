# S4 — Donors and hold-out

Spec: `ztf_procedure.tex` sec. Donors and sec. Hold-out.
Code: [`donors.py`](donors.py), [`holdout.py`](holdout.py),
[`stages/s4_donors.py`](stages/s4_donors.py),
[`stages/s4_holdout.py`](stages/s4_holdout.py).
Benchmarks: [`bench/noise_estimators.py`](bench/noise_estimators.py),
[`bench/excess_provenance.py`](bench/excess_provenance.py).
Tests: [`tests/test_donors.py`](tests/test_donors.py) (58 invariants).

A donor is an observing **window**, not a light curve. Morphology was already
taken as the S3 template; what is left is the survey — when TESS looked, and how
noisy each visit was. Magnitudes are read once, reduced to a noise summary, and
thrown away, so a period cannot leak from a donor into a synthetic label.

The window itself is uncontested and the spec is followed: every acquired curve
with `N >= 50` is a donor, including partial-coverage and low-SNR objects, and
**there is no outlier clip** — a TESS downlink gap is a real gap and must be
available to paint onto. Cadences PACE-T convicts stay in the window, which is
correct: PACE-T convicts *artifacts*, and their timestamps are real observing
times.

The contested step is the **noise summary**, and it is the same failure shape as
the 5σ MAD clip: a statistic that is right for the median star, silently wrong
for the classes the model is built to find, and reported as one cohort median
that hides it.

---

## 1. The spec's `sigma_pp` does not measure white noise

The spec summarises the excess over the formal error envelope as

    sigma_pp = 1.4826 / sqrt(2) * median |m_{i+1} - m_i|
    sigma_ex = sqrt(max(0, sigma_pp^2 - sigma_med^2))

and S5 paints every point with `sqrt(magerr^2 + sigma_ex^2)`.

A first difference is a white-noise estimator **only if the star does not move
between adjacent cadences**. At the 2-minute TESS cadence that is true for a
10-day rotator and false for a 72-minute HADS pulsator, which advances 2.8% of a
cycle from one cadence to the next. Whatever smooth power survives the
difference is then handed to S5 and repainted as **white noise on an unrelated
template** — donors are drawn class-blind, so one star's variability becomes
scatter on somebody else's.

The replacement is an order-`k` finite difference,

    d_i = sum_j (-1)^j C(k,j) m_{i+j}
    sigma_k = 1.4826 * median|d| / sqrt(C(2k,k))

with `k = 2`. Every order is unbiased on white noise, exactly — iid noise gives
`Var(d_k) = sigma^2 C(2k,k)` — while a polynomial of degree `< k` in the signal
is annihilated identically, so a smooth signal's leak falls from
`|2 sin(pi dt/P)|` to its square (`donors.signal_step`, calibrated against a
measured sinusoid to <1%).

### 1.1 What the estimator change does, per class

**3,050 real objects, 300 per class** (`bench/noise_estimators.py`). Columns are
each estimator divided by `sigma_real`, S3's scatter about the piecewise-median
fold.

| class | P (d) | spec k=1 | k=2 | k=3 | k=4 |
|---|---:|---:|---:|---:|---:|
| HADS | 0.111 | 0.851 | **0.410** | 0.409 | 0.408 |
| EW | 0.336 | 0.966 | **0.547** | 0.548 | 0.547 |
| RRab | 0.562 | 0.603 | **0.468** | 0.472 | 0.474 |
| RRcd | 0.327 | 0.493 | **0.393** | 0.393 | 0.390 |
| EB | 0.729 | 0.653 | **0.499** | 0.495 | 0.498 |
| DSCT | 0.049 | 0.603 | 0.580 | 0.579 | 0.578 |
| EA | 2.18 | 0.704 | 0.667 | 0.668 | 0.670 |
| Cepheids | 4.70 | 0.173 | 0.158 | 0.160 | 0.161 |
| YSO | 5.89 | 0.755 | 0.759 | 0.759 | 0.760 |
| GCAS | 2.47 | 0.631 | 0.614 | 0.614 | 0.616 |
| ROT | 4.61 | 0.875 | 0.874 | 0.878 | 0.882 |
| UV | 0.855 | 0.990 | 0.990 | 0.989 | 0.990 |

`sigma_real` is a *denominator for comparison only*, not a target: it is the
residual about a fold, so it contains red noise and template error that no
point-to-point statistic can see, which is why every column sits below 1. What
matters is the movement across a row, not its absolute level.

Two things in that table matter more than the numbers. **The estimator only
moves where theory says it must** — ROT, GCAS, YSO, Cepheids and UV, every class
whose period is thousands of cadences long, are unchanged to the third decimal.
That is the control: if k=2 were merely discarding information it would be lower
everywhere. And **k=2 is already the plateau** — k=2, k=3 and k=4 agree to ~1%,
so higher orders only cost efficiency. The choice is k=2, not "as high as
possible".

The **gap restriction is inert** and is not doing the work: the gap-blind k=1
column and the gap-aware k=1 column differ by less than 0.15% on every class
(EW 0.9656 vs 0.9643). It is kept because a difference taken across a 1.5-day
downlink gap is not a cadence-to-cadence difference and should not be counted as
one, not because it changes an answer.

### 1.2 What the excess actually is — the exact decomposition

Correlating the measured gap against an analytic leak is suggestive, not proof:
the exact per-object predictor (`donors.template_leak`, the object's own S3
template evaluated at the phases its cadence visits) reaches Spearman **0.803**
but with a heavy tail — 10% of objects show a gap more than 20× larger than any
template can explain. Attributing the whole excess to the periodic signal on
that evidence would be exactly the kind of overclaim this stage exists to catch.

`bench/excess_provenance.py` settles it by subtraction instead of correlation:
remove the object's own template from its photometry and recompute both
estimators on the residual. The part of the gap that disappears is the periodic
signal; the part that survives is smooth non-periodic power.

| | fraction of the gap's variance explained by the fold | median raw gap (mag) |
|---|---:|---:|
| `clean_periodic` (833) | **0.971** | 0.00183 |
| `complex` (59) | 0.468 | 0.00075 |
| `quasi_periodic` (196) | 0.190 | 0.00032 |

Per class the same split: EW **0.999**, RRcd 0.991, HADS 0.987, EB 0.985,
RRab 0.914, Cepheids 0.830, DSCT 0.781, EA 0.660 — against ROT 0.056, UV 0.079,
YSO 0.103, GCAS 0.244, whose gaps are an order of magnitude smaller to begin
with. Cohort median explained: **0.921**.

The single cleanest number: **after the fold is removed the two estimators agree
to 0.8%** (median `res_d1/res_d2` = 1.0076, against 1.1286 on the raw
photometry). Cohort-wide, essentially the entire disagreement between a first
and a second difference *is* the periodic signal.

The honest remainder: on `quasi_periodic` and `complex` objects the gap is
mostly **not** the fold — it is smooth red power, drifts and residual
systematics, which a first difference also fails to reject. That does not change
the decision (it is not white noise either, so `sigma_excess` must not carry it)
but it does change where it belongs downstream: the periodic part is already in
the template amplitude, the red part belongs to `red_frac` at calibration.

### 1.3 It is not the artifacts

The same estimator restricted to PACE-T-acquitted cadences is indistinguishable
from the unrestricted one over the 28,978 donors that have a conviction to
remove: ratio p05 / p50 / p95 = 0.996 / 0.9997 / 1.000, worst object 0.92.
Momentum dumps and scattered-light ramps are too sparse for a median-based
estimator to notice. The excess had two candidate causes and only one survived
being tested.

### 1.4 What it does to the painted noise

Median painted white noise `sqrt(magerr^2 + sigma_ex^2)`, spec estimator over
production estimator, **full cohort, 69,295 donors**:

| class | EW | HADS | EB | RRcd | RRab | Cepheids | EA | DSCT | GCAS | ROT / YSO / UV |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| inflation | **2.14×** | **2.02×** | 1.37× | 1.25× | 1.22× | 1.11× | 1.06× | 1.05× | 1.03× | 1.00× |

For **3,392 donors the production excess is exactly zero while the spec's is
positive** — the whole of their "excess noise over the formal envelope" was the
star. RRab and RRcd have a *median* excess of zero under k=2 and 2.1e-3 mag
under the spec.

**The cohort median barely moves, and that is the point.** Quantiles of
`sigma_excess` over all donors:

| quantile | p50 | p75 | p90 | p95 | p99 |
|---|---:|---:|---:|---:|---:|
| spec (mag) | 0.000191 | 0.000365 | 0.000837 | 0.001643 | 0.006720 |
| k=2 (mag) | 0.000166 | 0.000288 | 0.000599 | 0.001106 | 0.004728 |
| ratio | 1.15× | 1.27× | 1.40× | 1.49× | 1.42× |

85% of the cohort is ROT and GCAS, so any cohort-level summary is dominated by
the classes the estimator was always right about. **5.2%** of donors (3,606)
carry an excess more than twice too large, and because donors are drawn
class-blind that is 5.2% of *every* class's synthetic training set painted with
another star's variability as if it were detector noise. This is the EB-median
lesson from S3 again: the number that would have been reported is the number
that hides it.

### 1.5 What the wrong number was compensating for

Fixing an estimator downward is only safe if you know what its error was
propping up. Painted white noise against `sigma_real`, the real residual scatter
about the template:

| class | EW | HADS | EB | RRab | RRcd | EA | DSCT | ROT | GCAS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| spec / real | 0.97 | 0.76 | 0.45 | 0.50 | 0.48 | 0.55 | 0.58 | 0.72 | 0.56 |
| k=2 / real | 0.45 | 0.37 | 0.33 | 0.41 | 0.39 | 0.51 | 0.55 | 0.72 | 0.54 |
| magerr / real | 0.41 | 0.34 | 0.31 | 0.40 | 0.39 | 0.48 | 0.54 | 0.68 | 0.47 |

**The deficit is universal and pre-existing.** Painted white noise falls short of
the real residual scatter by 30–65% for *every* class under *both* estimators —
part of that shortfall is genuine red noise, part is template error inside
`sigma_real`. The spec estimator did not fix it; it accidentally closed it for
EW (0.97) and HADS (0.76) alone, by the wrong mechanism, by injecting those
stars' own signal as white noise.

So the correction does not open a new hole; it makes an existing hole
**uniform**, which is what a calibration stage needs. Under the spec, a
per-class `red_frac` fitted to match total scatter would have had to be near zero
for EW and HADS and large for everyone else — the red-noise knob silently
absorbing a white-noise attribution error. **This does mean `drift_amp` /
`red_frac` calibration is now load-bearing**: until it lands, S5's synthetic
curves are cleaner than real ones for every class, EW and HADS included.

---

## 2. Storage: float64 `t0` + float32 offsets

BTJD runs 1300–3500 d, where a float32 **absolute** timestamp quantises to
~2e-4 d = 17 s — an eighth of a cadence, corrupting the very sampling the donor
exists to reproduce. Stored as an offset from a float64 `t0` the span is at most
~30 d and the quantum is ~2e-6 d. Measured over the full cohort: worst
round-trip error **0.165 s**, p99 **0.082 s**, against a 120 s cadence. Twelve
random donors were read back and compared against the bank: timestamps agree to
0.082 s, `magerr` is bit-identical, and no magnitude column exists in the file.
Same trick and same reason as `template_rel` in S3, and it halves the file.

    time_absolute = t0[i] + time_offset[offsets[i]:offsets[i+1]]     # donors.read_window

**This is a schema break from the frozen `donor_library_tess.h5`**, which stores
`time` as absolute float64 and names the class column `class`. Anything reading
the old layout — including the frozen `resynthesize.load_donors` — must be
pointed at `t0` + `time_offset` and `cls`. It fails loudly (`KeyError`), not
silently.

---

## 3. Hold-out

10% of in-scope sources per class (non-UV, `train_member`, `0 < P_ref <= 27 d`),
seed 12345. `sample_id` is 1:1 with TIC, so one list removes a star from the
template pool and the donor pool at once.

**Determinism departure.** The frozen `make_holdout.py` draws with
`sub.sample(n, random_state=rng.integers(1<<31))` inside a `groupby` loop, so
every class consumes one shared generator in class order: adding a class or a
change in pandas' group ordering reshuffles every *other* class's draw. Here each
class is seeded from `(12345, crc32(class))` over a `sample_id`-sorted list, so a
class's hold-out depends on that class alone — tested by dropping a class and
checking the others are untouched.

**The pool moved, and the cause is the hygiene fix.** Ours is 67,534 against the
spec's 66,896. The gate is on `P_refined`, and **291** EAs in the frozen table
refine to `P > 27 d` and fall out of scope; in ours, **2** do. Refining a period
on a fold whose eclipse has been deleted is what pushed them out.

| class | pool | held |
|---|---:|---:|
| Cepheids | 164 | 16 |
| DSCT | 4,842 | 484 |
| EA | 3,499 | 350 |
| EB | 264 | 26 |
| EW | 932 | 93 |
| GCAS | 22,404 | 2,240 |
| HADS | 158 | 16 |
| ROT | 34,616 | 3,462 |
| RRab | 276 | 28 |
| RRcd | 111 | 11 |
| YSO | 268 | 27 |
| **total** | **67,534** | **6,753** |

The thin classes stay thin: 11 RRcd and 16 HADS are the whole real eval set for
those classes, a hard limit on what any per-class real-data number can say.

---

## 4. Parity, and the smaller departures

With `sigma_pp_spec` the stage reproduces every published number in
`ztf_procedure.tex` sec. Donors — which is what makes the departure a decision
rather than a discrepancy:

| | spec | ours |
|---|---:|---:|
| donors | 69,295 | 69,295 |
| median window, points | 16,170 | 16,170 |
| `med_cad` (d) | 0.001389 | 0.001389 |
| donors with `sigma_ex > 0` | 47,866 | **47,866** |
| median excess (mag) | 1.91e-4 | **1.910e-4** |

Everything else that differs from the frozen `build_donor_library_tess.py`:

- **S0 validity is applied** (finite `t, m, sigma` and `0 < sigma < 0.5`); the
  frozen builder applies none, so a non-finite `magerr` could become a donor
  uncertainty. Cost: 2,794 points over 54 objects, worst object 599 points, out
  of 1.09e9. It does not move the parity numbers above.
- `foldable` is carried from S1 with `FOLD_MIN_CYCLES = 2.5`, not the spec's
  1.5, so `n_not_foldable` is 3,955 rather than 716. That is S2's departure, not
  a new one, but donors carry the flag and S5 routes on it.
- `creg` is reproduced as specified, but on TESS it is a **gap** statistic, not a
  jitter statistic — one 1.5 d downlink gap in a 27 d window dominates it (cohort
  median 11.5 at an essentially constant 2-minute cadence). `n_gaps`, `max_gap`,
  `duty` and `frac_consecutive` are stored beside it and are what should be used.
  Cohort medians: 4 gaps, largest 2.19 d, duty 0.901, 99.83% of intervals within
  25% of the median cadence. Not one donor is off the 2-minute cadence by even 1%.

---

## 5. Artifacts

    outputs/holdout.parquet            sample_id, cls, P_refined, periodicity_type, foldable
    outputs/holdout_summary.json       per-class pool/held counts
    outputs/donors.h5                  CSR windows + per-donor columns  (8.7 GB)
    outputs/donors_summary.parquet     the same columns, for analysis
    outputs/donors_summary.json        cohort accounting + deviations
    outputs/noise_estimators.parquet   estimator comparison
    outputs/excess_provenance.parquet  fold-removal decomposition of the excess

`donors.h5`: `offsets (N+1)`, `time_offset (P,) f32`, `magerr (P,) f32`, plus
per-donor `t0, baseline, n_points, med_cad, creg, n_gaps, max_gap, duty,
frac_consecutive, median_magerr, sigma_white, sigma_excess, sigma_d1..d4,
sigma_d2_paced, sigma_pp_spec, excess_pp_spec, time_err_days, n_convict, cls,
periodicity_type, foldable, train_member, held_out, eligible`.

`sigma_excess` is the production column (k=2). `excess_pp_spec` reproduces the
spec. **S5 must filter on `eligible`** — held-out sources are stored, not
deleted, so the hold-out can be audited rather than inferred from an absence.

## 6. Run

```bash
P=python
$P -m final_pipeline.stages.s4_holdout
$P -m final_pipeline.stages.s4_donors --n-jobs 30            # ~19 min
$P -m final_pipeline.bench.noise_estimators   --per-class 300 --n-jobs 30
$P -m final_pipeline.bench.excess_provenance  --per-class 120 --n-jobs 30
$P final_pipeline/tests/test_donors.py                       # 58 invariants
```
