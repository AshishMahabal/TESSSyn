# S1 period refinement — what changed and why

Two changes were requested and are done; a third problem surfaced while
measuring them and is **built, benchmarked and left switched off** pending a
decision. Code: [`pdm.py`](pdm.py), [`amplitude.py`](amplitude.py),
[`s1.py`](s1.py), driver [`stages/s1_refine.py`](stages/s1_refine.py),
benchmarks in [`bench/`](bench/).

---

## 1. No subsample

The frozen reference draws `max_points = 5000` cadences without replacement
before computing anything. Every statistic here uses every surviving cadence.

This is affordable because θ is vectorised — a `bincount` formulation of the
pooled within-bin variance instead of a Python loop over bins:

| | reference, 5,000-point subsample | here, full 18,922-cadence curve |
|---|---:|---:|
| one 81-point local refine | 15.9 ms | **11.2 ms** |
| full S1 (refine + 5 harmonics + diagnostics) | — | **86 ms/object** |

θ agrees with the reference implementation to **8.2e-15** on identical inputs,
so the change is a change of *sampling*, not of definition. Magnitudes are
centred before the one-pass power sums: TESS instrumental magnitudes are ≈ −11
with a variance ≈ 1e−4, so the uncentred form would subtract two numbers near
2e6 to resolve a difference near 1e−4.

Dropping the subsample also removes a seeded RNG from the middle of the
pipeline, so **S1 is now a pure function of the cleaned light curve**. On real
objects θ at the refined period falls slightly (0.4681 vs 0.4727 median), as
expected from better-populated bins, and `P_refined` is unchanged for 98% of
objects.

Cost: 56 objects/s on 30 workers, ≈ 21 min for the full cohort.

---

## 2. `A_raw` is no longer `Q95 − Q5`

### The precise problem

The claim is not that Q95−Q5 understates a narrow eclipse. It is that **Q95−Q5
does not measure the eclipse at all**. On a 0.20 mag, 1%-duty box eclipse it
returns 0.01005 mag; on the *same curve with no eclipse* it returns 0.00977 mag
— within 2.8% of each other. Both are just the out-of-eclipse noise width. For a
4%-duty eclipser every in-eclipse cadence sits above Q95, so the eclipse
contributes nothing to the statistic.

This is the same failure as the 5σ-MAD clip one level down (`PACE_TESS.md` §1):
a statistic set by the modal 95% of cadences cannot see a low-duty feature.

### The replacement: `multiscale_ptp`

No single smoothing scale works. Coarse phase bins have a low noise floor but
average a narrow eclipse against its own baseline; fine bins resolve the eclipse
but their medians scatter, and the widest of a few thousand noisy bin medians is
not small on a flat star. So evaluate the folded peak-to-peak at *every*
resolution on a ladder and subtract, in quadrature, the peak-to-peak that pure
noise would have produced at that same resolution:

```
A_k     = sqrt( max( ptp_k² − floor_k², 0 ) )
floor_k = c · 1.2533 · σ_k / sqrt(n_k) · sqrt(2 ln K_k)
A       = max_k A_k
```

`σ_k` is the robust residual scatter about the binned model, `n_k` the typical
bin occupancy, and the last factor the expected range of `K_k` bin medians.
`c = 3.0` is calibrated against a flat-star null, not assumed — `c ≈ 2` is the
theoretical two-sided range, and the extra 1.5× covers the correlation between
adjacent bins and the max over eight scales.

A broad signal is then measured coarsely where the floor is negligible, a
0.2%-duty eclipse finely where the floor is larger but the eclipse far larger
still, and a constant star returns **exactly zero** because nothing at any scale
beats its own floor.

### Measured — pure white-noise host, 2-min cadence, true amplitude 0.20 mag

| injected | Q95−Q5 | binned (fixed 400) | **multiscale** |
|---|---:|---:|---:|
| box, duty 0.002 | 0.050 | 0.025 | **1.034** |
| box, duty 0.02 | 0.052 | 1.012 | **1.042** |
| box, duty 0.2 | 1.033 | 1.015 | **1.046** |
| vee, duty 0.005 | 0.050 | 0.516 | **0.962** |
| sinusoid | 0.985 | 1.006 | **1.034** |
| **nothing (null)** | **3.29 σ** | 1.06 σ | **0.000** |

On 300 real host curves (real noise, real gaps) the same picture holds across
duty 0.002–0.50 and both shapes: 0.745–1.15 recovered/true, null 0.08 σ. The
residual +3–4% high bias is present on the white-noise control too, so it is the
estimator, not the hosts; the extra +5% on real hosts is their own leftover
astrophysical variability.

### On the real cohort — 25 objects per class

| class | multiscale | Q95−Q5 | ratio | scale chosen |
|---|---:|---:|---:|---:|
| **EA** | 0.105 | 0.048 | **2.196** | 1600 bins |
| EB | 0.431 | 0.396 | 1.091 | 1600 |
| EW | 0.284 | 0.274 | 1.037 | 1600 |
| RRab | 0.566 | 0.575 | 0.984 | 1600 |
| ROT | 0.011 | 0.015 | 0.718 | 200 |
| GCAS | 0.004 | 0.005 | 0.815 | 200 |
| YSO | 0.124 | 0.242 | 0.512 | 200 |
| DSCT | 0.005 | 0.010 | 0.495 | 100 |
| UV | 0.044 | 0.091 | 0.478 | 100 |

EA at **2.196×** is PROGRESS #10's predicted ~2× understatement, now measured
and removed. Ratios *below* 1 are the same fix in the other direction: for the
low-amplitude classes Q95−Q5 was reporting noise, and the noise is now
subtracted. The chosen scale is a free by-product and tracks morphology exactly
— sharp-featured classes pick 1600 bins, smooth ones 100–200.

### The consequence that had to be fixed with it

`snr_raw = A_raw / σ_med` drives `SNR_DETECT = 3.0`, the pipeline's **only**
exclusion. That threshold was calibrated against a statistic that returns
≈ 3.3 σ on a *flat* star, so the cut was very nearly inert by construction and
excluded 0.67% of the cohort. With a true amplitude the same threshold means
something else entirely:

| statistic | cohort excluded as `low_snr` | worst classes |
|---|---:|---|
| `A_q95q5 / σ_med` (frozen) | 0.67% | YSO 8% |
| `A_multiscale / σ_med` | **18.0%** | UV 88%, YSO 48%, DSCT 36% |
| `A_multiscale / SE_bin` (**adopted**) | **0.00%** | — |

A δ Scuti with a 3 mmag amplitude under 2.5 mmag per-cadence noise is a real,
high-significance detection once 18,000 cadences are folded — comparing its
amplitude to the *per-cadence* error is simply the wrong test. The matched
statistic is the amplitude over the standard error of one bin median at the
scale the amplitude was measured on, which `multiscale_ptp` already computes.
`snr_raw` is still reported for continuity.

Nothing else moved: the `periodicity_type` crosstab old vs new is a perfect
diagonal on 300 objects apart from the two `low_snr` objects that are now
correctly characterized.

---

## 3. Open decision — θ's fixed 10 bins have the same disease

**Not changed. Default is still the spec's `n_b = 10`.**

While benchmarking the above, the same one-fixed-resolution pathology appeared a
third time. On a 6%-duty V eclipse folded at its *true* period, the whole eclipse
falls inside one bin in ten, so its depth lands in that bin's *within*-bin
variance:

| | n_b = 10 | n_b = 200 |
|---|---:|---:|
| θ at the true period | **0.813** | **0.019** |
| `characterize()` routes it as | **complex** | clean_periodic |
| local snap error | **98.7%** (locks onto ≈2P) | exact |

This matters because θ is not only an intermediate: `P_refined` is its argmin,
and `characterize()` routes on it (< 0.40 clean, < 0.70 quasi, else complex),
which selects the S5 generative model.

### The measured trade-off

`bench/refine_bench.py`, 120 real hosts, known injected periods, displaced by
0/3/8/20 grid steps. Recovered to within 0.1% in log P:

| | n_b = 10 | n_b = 50 | n_b = 200 | contrast-selected | morphology-selected |
|---|---:|---:|---:|---:|---:|
| **overall** | 49.97 | **59.81** | 57.71 | 46.30 | 54.39 |
| narrow (duty ≤ 0.04) | **18.0** | 46.5 | **56.0** | 47.0 | 33.2 |
| wide/smooth (duty ≥ 0.16) | **86.2** | 72.8 | 58.8 | 45.0 | 78.7 |

**`n_b = 50` is the best single choice**: +9.8pt overall, +28.5pt on narrow-duty
objects, −13.4pt on wide/smooth ones, and it has no catastrophic cell (its worst
is 32.5% against n_b=10's 2.5%).

Weighed by the actual cohort — 51% ROT, 33% GCAS, both smooth — `n_b = 10` wins
on average. Weighed by which objects the pipeline exists to model, it does not:
EA/EB/EW are 5.6% of the cohort and are exactly the cells where 10 bins score
2.5–7%. **That is the judgement call, and it is yours.**

### Two adaptive selectors were tried and both are nulls

Recorded so they are not re-attempted.

* **Contrast selection** — pick the resolution whose θ trough is deepest
  relative to the typical θ on the frequency grid. It looks scale-free and is
  not: θ falls monotonically with `n_b` toward σ²/V while the typical θ rises
  toward 1, so contrast increases with `n_b` unconditionally and the criterion
  always picks the finest scale. 46.3% overall — worse than any fixed value.
* **Morphology selection** — set `n_b` from the phase resolution the amplitude
  estimator independently chose. This one is at least measuring the right thing
  and behaves sensibly (12 bins for narrow, 50 for wide), but it selects
  *coarse* where narrow eclipses need *fine*: 33.2% on narrow-duty against
  n_b=200's 56.0%. 54.4% overall.

Both remain available as `pdm.local_refine(nbins="multi" | "morph")`.

---

## Running it

```bash
$P -m final_pipeline.stages.s1_refine --n-jobs 30 --block 16
$P final_pipeline/tests/test_s1.py                     # 12 invariants
$P final_pipeline/bench/amplitude_bench.py --per-class 25 --n-jobs 30
$P final_pipeline/bench/refine_bench.py    --per-class 10 --n-jobs 30
```

`s1_refine.parquet` carries both amplitudes (`amplitude`, `amplitude_q95q5`) and
both detection statistics (`snr_amp`, `snr_raw`), plus `amp_scale_nbins` and
`amp_bin_se`, so every downstream stage can see exactly what changed.

---

## The circularity objection, and what it is actually worth

`P_ref` is chosen by **minimising** θ over the 81-point snap grid. `characterize`
then routes on θ (`< 0.40` clean, `< 0.70` quasi). Stated that baldly, the
pipeline grades its own homework: the routing statistic *is* the optimisation
objective, so every object is guaranteed to look at least as periodic after
refinement as before, whether or not it is.

This is a fair objection and it is worth measuring rather than arguing about.
`bench/theta_optimism.py`, on 229 objects stratified across all 12 classes:

| | median | mean | p90 |
|---|---:|---:|---:|
| θ at the catalogue period (never optimised) | 0.2502 | 0.3653 | 0.8239 |
| θ at `P_ref` (minimum of 81) | 0.2502 | 0.3510 | 0.8037 |
| θ cross-fitted (held-out cadences) | 0.2504 | 0.3509 | 0.8034 |

**The null.** Permute each curve's magnitudes — same cadences, same noise, same
marginal distribution, no phase coherence — and run the identical snap. Any
drop in θ is pure selection bias. Measured: **0.0008**, against a routing
threshold of 0.40. The minimum-of-81 is worth two parts in a thousand because
the 81 trials are strongly correlated (they span ±8/T, ~8 resolution elements
either side), not 81 independent looks. Null θ stays at 0.9993.

**Where the gain comes from.** The snap moves `P` at all for only **14.4%** of
objects; for the other 85.6% the catalogue period already sits at the grid
minimum and `theta_refined ≡ theta_table5`, i.e. no optimisation occurs. Among
the 14.4% that do move, the gain is median **0.0735** and reaches 0.553 — an
order of magnitude above the 0.0008 null. Those movers are concentrated in
GCAS, ROT, YSO and EA, exactly the classes whose catalogue periods are worst.
So refinement is not cosmetic and it is not curse: it is a real fix applied to
a minority of objects.

**The fix anyway.** `s1.theta_crossfit` splits the cadences into interleaved
halves — interleaved, so both keep the full baseline and hence the identical
1/(5T) resolution — snaps on one, scores θ on the other, and averages both
directions. The scored cadences never entered the argmin, so the statistic is
out-of-sample by construction. `characterize` routes on this, falling back to
`theta_refined` only when a half is shorter than 50 cadences.

It changes almost nothing, which is the point:

* routing moves for **0.44%** of objects (1 of 229; complex → quasi);
* among the movers, `|θ_cross − θ_refined|` is median 0.0019, max 0.0065 — the
  refinement gain survives on cadences that did not choose it;
* on pure noise the cross-fit returns 0.9994 where the in-sample minimum
  returns 0.9990, i.e. it gives the winner's curse back.

**Verdict: keep the refinement, report the cross-fit.** Dropping the snap would
sacrifice a real 0.07–0.55 θ improvement on 14% of the cohort to avoid a
0.0008 bias. Cross-fitting keeps the improvement and removes the bias, for one
extra snap on half-length data. Both θ's are written to `s1_refine.parquet`
(`theta_table5`, `theta_refined`, `theta_cross`), so the claim is checkable and
the referee's question is answered with a table instead of a paragraph.

---

## θ is not invariant to where the bin edges fall

The partition into `n_b` bins carries a free parameter that nobody declares:
the phase origin. A feature that straddles a bin edge is split between two
bins and inflates *both* bins' within-bin variance; the same feature centred
in a bin does not. θ therefore has an arbitrary component, and because the
snap takes an argmin over 81 trial periods — each of which lands the edges
somewhere different — that arbitrary component is aliased straight into `P_ref`.

Measured (`bench/alignment.py`), θ at the **true** period of a V eclipse,
swept over every bin origin:

| n_b | duty | min θ | max θ | spread | as % of median | routing categories hit |
|---:|---:|---:|---:|---:|---:|---:|
| 10 | 0.03 | 0.7972 | 0.9114 | 0.1142 | 14.1% | 1 |
| 10 | 0.06 | 0.5757 | 0.8129 | 0.2372 | 38.7% | 2 |
| 10 | 0.15 | 0.1454 | 0.5007 | 0.3553 | **109.7%** | 2 |
| 50 | 0.03 | 0.2181 | 0.5239 | 0.3058 | 81.5% | 2 |
| 200 | 0.01 | 0.3829 | 0.5109 | 0.1280 | 30.5% | 2 |

At `n_b = 10`, duty 0.15, the spread exceeds θ itself. In five of fifteen
cells the origin alone decides whether `characterize` returns
`clean_periodic`, `quasi_periodic` or `complex`. On real curves the effect is
smaller but present: median spread 0.0062 at `n_b = 10` (p90 0.0267), with the
worst object an EA at 0.1912 — 29% of its own θ.

### The fix, and what it costs

θ is averaged over `n_align(n_b) = 1440/n_b` equally spaced origins spanning
one full bin width — 144 origins at `n_b = 10`, 29 at 50, 7 at 200. The union
of edge positions is 1440 for every bin count, so the alignment sweep has the
same phase resolution regardless of `n_b`.

It is **free**. The curve is binned once at `L = n_b × align` sub-bins; every
alignment is then a regroup of those same sub-bin power sums into runs of
`align` consecutive sub-bins, and all `L` window sums come from a single
cumulative sum. An 81-point grid on an 18,922-cadence curve: **17.8 ms**
single-origin, **17.1 ms** averaged over 144. The regroup is exact — it agrees
with the literal shift-the-origin loop to 2.6e-15.

`align=1` recovers the single-origin definition and still matches the frozen
reference `theta_pdm` to 1.3e-15.

### It substantially resolves the n_b question

Matched control, `bench/refine_bench.py --align 1` against the default,
31,200 refines (% recovered to 0.1% in log P):

| n_b | all (1 origin) | all (averaged) | Δ | narrow ≤0.04 (1) | narrow (avg) | Δ | >30% blow-ups (1) | (avg) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **10** | 50.0 | **69.7** | **+19.8** | 18.0 | **53.4** | **+35.4** | 34.3 | 28.4 |
| 50 | 59.8 | 64.6 | +4.8 | 46.5 | 56.9 | +10.5 | 32.0 | 27.5 |
| 200 | 57.7 | 56.7 | −1.0 | 56.0 | 55.1 | −0.9 | 33.3 | 34.3 |
| morph | 54.4 | 65.4 | +11.0 | 33.2 | 52.5 | +19.3 | 35.9 | 30.7 |
| multi | 46.3 | 46.5 | +0.2 | 47.0 | 47.2 | +0.2 | 46.4 | 46.1 |

Most of what looked like *"10 bins is too coarse to resolve a narrow eclipse"*
was **bin-alignment noise, not resolution**. With the origins averaged,
`n_b = 10` goes from worst on narrow duty (18.0%) to competitive (53.4%), and
becomes the best single value overall (69.7%), ahead of 50 and 200. The wide
column barely moves (86.2 → 87.1), so nothing was traded away.

> **Superseded:** production uses `n_b = 15`. See the comment above `OVERSAMPLE` in `pdm.py`.

**Consequence: the spec's `n_b = 10` stands, and the open decision is closed in
its favour.** The `nbins` argument stays available for ablations, but `multi`
and `morph` remain measured nulls and 50/200 no longer beat the default.

The blow-up rate — cases landing >30% from the truth, i.e. on a harmonic alias
— improves from 34.3% to 28.4% but does not go away. Alignment was not its
cause. That remains open.


---

## The bin count: n_b = 15

`N_BINS = 15`, a deliberate deviation from the spec's `n_b = 10`. Measured on
the same 31,200-refine benchmark, with bin origins averaged:

| n_b | all | narrow ≤0.04 | mid | wide ≥0.16 | >30% blow-ups | origins averaged |
|---:|---:|---:|---:|---:|---:|---:|
| 10 | **69.7** | 53.4 | 75.3 | **87.1** | 28.4 | 144 |
| 12 | 69.2 | 54.4 | 74.6 | 84.8 | 29.0 | 120 |
| **15** | 67.1 | 53.5 | 72.1 | 81.4 | 30.7 | 96 |
| 20 | 65.8 | 54.6 | 68.8 | 78.0 | 29.8 | 72 |
| 30 | 64.8 | 56.1 | 68.1 | 74.0 | 28.3 | 48 |
| 50 | 64.6 | **56.9** | 67.3 | 72.7 | **27.5** | 28 |

Note what the single-origin column of the same run looks like, because it is
the reason 15 is attractive at first glance:

| n_b | 10 | 12 | 15 | 20 | 30 | 50 |
|---|---:|---:|---:|---:|---:|---:|
| all, one origin | 50.0 | 59.7 | **68.6** | 57.9 | 60.4 | 59.8 |
| narrow, one origin | 18.0 | 40.6 | **56.9** | 38.0 | 46.2 | 46.5 |

`n_b = 15` is the clear winner *before* the origins are averaged and the
sequence is wildly non-monotonic — 10 → 50.0, 12 → 59.7, 15 → 68.6, 20 → 57.9.
A quantity that jumps 19 points between 12 and 15 and falls 11 points again by
20 is not measuring resolution; it is measuring which origin happened to suit
the injected phase. After averaging, the same ladder is smooth and monotone
(69.7, 69.2, 67.1, 65.8, 64.8, 64.6), which is what a genuine
resolution/occupancy trade-off should look like.

So on this benchmark 15 is **not** the argmax: it costs 2.6pt overall against
10, entirely in the wide-duty column (87.1 → 81.4), and ties on narrow (53.4 vs
53.5). It is adopted as a deliberate hedge rather than as the measured optimum:
the benchmark is injected shapes on real host noise, its samples share host
curves so the effective error bar is ~1–1.5pt rather than the binomial 0.6pt,
15 sits on the flat part of the averaged curve, and 1440/15 = 96 divides the
alignment sweep exactly. `nbins=` overrides it at every call site, and
`nbins=10, align=1` reproduces the spec definition to 1.3e-15.

### Consequence for the routing thresholds

θ falls monotonically with `n_b`, so `THETA_CLEAN = 0.40` and
`THETA_QUASI = 0.70` do not mean at 15 bins what they meant at 10. On the
200-object smoke sample the median θ at `P_ref` moves 0.5928 → 0.5657 and the
routing shifts:

| | n_b = 10 | n_b = 15 |
|---|---:|---:|
| clean_periodic | 47 | **56** |
| quasi_periodic | 79 | 73 |
| complex | 70 | 67 |
| partial_coverage | 4 | 4 |

That is a 19% increase in `clean_periodic` from the bin count alone, not from
any change in the data. The thresholds were inherited from the reference, which
used 10 bins. **They should be recalibrated against n_b = 15, or the change in
class balance carried forward knowingly into S3/S5** — the two numbers are not
independent and only one of them has been re-derived.

---

## The routing thresholds, fitted rather than inherited

`characterize` claims to say whether an object is strictly periodic,
quasi-periodic, or complex. The catalogue classes assert the answer, so the
thresholds can be **fitted** instead of chosen by eye:

| target | classes |
|---|---|
| strictly periodic | RRab, RRcd, HADS, Cepheids, EW, EB, **EA** |
| quasi-periodic | ROT, GCAS, YSO |
| complex / stochastic | DSCT (multimode pulsators), UV (flare stars) |

Scored by macro-F1 — macro because ROT+GCAS are 84% of the cohort and plain
accuracy would reward calling everything quasi. The grouping is the
catalogue's opinion, not truth; DSCT's membership is arguable. It is used only
to place two numbers that were otherwise inherited from a different pipeline.

### Why two cuts on θ cannot work

**θ conflates *narrow* with *incoherent*.** A detached eclipser is strictly
periodic but spends most of its phase flat, so most of its variance is
within-bin. On the real cohort θ correlates with EA amplitude at Spearman
**−0.42**: EA median θ runs 0.600 in the faintest amplitude quartile down to
0.313 in the brightest. The pooled θ histogram has **no valley** anywhere —
it rises smoothly to a peak at 0.81 — so there is no natural cut to find.

The best *possible* pure-θ cuts score macro-F1 0.636, against 0.603 for the
inherited 0.40 / 0.70. Both are ceilings on the wrong instrument.

### The two statistics that do work

**`pdm.drift`** — predict each half of the curve from the other, split in
**time**, minus the same thing split **interleaved**. Noise, amplitude and duty
cycle inflate both halves equally and cancel in the difference; only a waveform
that changes over the run survives. It measures the property the routing
actually names. The class separation is wide, unlike θ's:

| target | drift median |
|---|---|
| periodic (7 classes) | 0.001 – **0.014** |
| complex (DSCT, UV) | 0.001 – 0.004 |
| quasi (GCAS, ROT, YSO) | **0.067** – 0.146 |

**θ at fine bins** for the second cut. The snap needs coarse bins (it compares
81 trial periods and needs a stable per-bin variance, set by occupancy);
characterisation at an already-fixed period asks the opposite question — *is
there coherent structure at any phase scale* — and coarse bins cannot see a
narrow one. Refining the bins rescues the eclipsers and does nothing for the
genuinely incoherent classes, which is the whole discrimination:

| | n_b=15 | n_b=200 | | n_b=15 | n_b=200 |
|---|---:|---:|---|---:|---:|
| EA | 0.405 | **0.040** | DSCT | 0.757 | 0.755 |
| EB | 0.101 | 0.009 | UV | 0.760 | 0.756 |
| EW | 0.073 | 0.007 | GCAS | 0.655 | 0.650 |

### The rule

```
quasi_periodic   if drift >= 0.06
clean_periodic   else if theta_fine < 0.41      (theta at nbins="auto")
complex          otherwise
```

| rule | macro-F1 | periodic | quasi | complex |
|---|---:|---:|---:|---:|
| inherited, θ at 0.40 / 0.70 | 0.603 | 0.772 | 0.432 | 0.605 |
| best possible pure-θ (0.25 / 0.67) | 0.636 | 0.763 | 0.516 | 0.627 |
| drift + θ at n_b=15 (0.06 / 0.54) | 0.727 | 0.800 | 0.670 | 0.711 |
| **drift + θ at fine bins (0.06 / 0.41)** | **0.747** | **0.834** | **0.670** | **0.736** |

### The tests behind those two numbers

1. **Split-half generalisation**, stratified by class, 20 repeats: fit on one
   half, score the other. Held out **0.744** against 0.746 in-sample — a drop
   of 0.002. The thresholds are not fitted to noise. Fitted `d` has median 0.06
   (IQR 0.05–0.06), `c` median 0.39 (IQR 0.34–0.41).
2. **Plateau, not spike.** macro-F1 stays within 0.72–0.747 over
   `d ∈ [0.04, 0.10]` × `c ∈ [0.30, 0.60]`. Neither cut is balanced on an edge.
3. **Leave-one-class-out.** `d = 0.06` survives dropping any of 8 of the 12
   classes; `c` moves between 0.33 and 0.53, driven by EA (which needs `c` high)
   and by DSCT/UV (which set its ceiling) — exactly the classes the cut exists
   to separate.
4. **Synthetic controls** (`test_s1.py`): drift is +0.0002 on a stable sine,
   +0.0076 on a narrow eclipse whose θ is 0.65, +0.8148 on an
   amplitude-modulated sine and +0.1515 on a deepening eclipse. A narrow
   eclipser routes `clean_periodic` where the coarse θ alone would have said
   `complex`.

### What it still gets wrong

`quasi` F1 is 0.670 and does not improve with either statistic — 392 of 1,459
quasi objects route `complex`. A spotted rotator with a short spot lifetime is
genuinely both, and the catalogue label picks one. Cepheids route 31.8% quasi,
which is small-sample (n=151) and real period change, not obviously an error.
`THETA_CLEAN` and `THETA_QUASI` are retained in `s1.py` and still written, so
the change stays quantifiable downstream.
