# Signal-preserving hygiene for TESS — PACE-T

The third step of `period_refine.clean_lc_tess` — three iterations of a 5σ-MAD
magnitude clip — is the stage `final_pipeline/hygiene.py` deliberately stopped
short of. This document is the measurement that decides what replaces it.

It is the TESS counterpart of `data_refine/HYGIENE_V2.md` (PACE, for ZTF/SCoPe),
and it is laid out so the two read side by side. Every number below is measured
on **real SPOC 2-min photometry** from `tess_combined.h5`, with the Gao+2025
Table 5 class and period as ground truth. Code: [`pace_tess.py`](pace_tess.py),
[`hygiene_switch.py`](hygiene_switch.py), benchmarks in [`bench/`](bench/).

---

## 1. What the clip costs on real TESS

1,761 real light curves, 150 per class, **no injection** — just each cleaning
run on the real photometry, reporting what it deleted and where.
(`bench/cost.py`, `outputs/cost.parquet`.)

| class | epochs deleted | objects damaged | eclipse-phase enrichment | amplitude retained | fold-depth retained |
|---|---:|---:|---:|---:|---:|
| **EA** | **8.091%** | 96.7% | **6.06×** | **0.411** | **0.305** |
| **EB** | **3.274%** | 47.3% | **8.02×** | 1.000 | 1.000 |
| YSO | 0.209% | 39.3% | 3.51× | 1.000 | 1.000 |
| Cepheids | 0.143% | 5.3% | 1.21× | 1.000 | 1.000 |
| EW | 0.079% | 2.0% | 5.02× | 1.000 | 1.000 |
| ROT | 0.048% | 34.0% | 3.69× | 1.000 | 1.000 |
| all 12 | 1.031% | 29.2% | 6.45× | 1.000 | 1.000 |

"Enrichment" is the fraction of deleted cadences falling within ±0.05 in phase
of the fold minimum, over the 0.10 expected by chance.

The failure mode is the one the ZTF work identified, and TESS does not soften
it. `σ = 1.4826·MAD` is estimated from the modal, out-of-eclipse cadences; for a
detached binary with a 4% duty cycle that modal scatter *is* the photometric
noise, so "5σ" means "5× the noise" and every in-eclipse cadence is an outlier
by construction. Three iterations shrink σ further on each pass.

**Scope it honestly.** On TESS this is an EA/EB problem, not a universal one.
EW, RRab, DSCT, HADS and RRcd come through the clip with their fold depth
untouched (1.000), because their duty cycles are wide enough that the eclipse or
pulsation sits inside the MAD. 3,907 of 69,295 objects are EA or EB — 5.6% of
the cohort. They are also the classes whose period is set by the sharp feature
the clip removes, so the 5.6% is not where the damage stops.

---

## 2. Where it propagates — measured against known truth

**This section replaced an earlier one, and the replacement matters.** The old
measurement folded real light curves at the catalogue period under each cleaning
and compared each template's depth against the *uncleaned* template. That
comparison has no ground truth in it: "uncleaned" is not the true eclipse, it is
the true eclipse plus every cosmic ray and scattered-light ramp in the sector,
so a method is debited for artifacts it correctly removed and credited for
damage it did not do. It also reported one number per class, which hides the
only thing worth knowing — *where* in eclipse-parameter space the failure lives.

The replacement is [`bench/dip_recovery.py`](bench/dip_recovery.py). Real TESS
light curves supply the noise, the 2-min cadence, the downlink gaps, the
systematics and the intrinsic stellar variability; the only synthetic thing is
the eclipse. It is generated from geometry, not drawn as a trapezoid
([`bench/eclipse_model.py`](bench/eclipse_model.py)): two limb-darkened spheres
on a Keplerian orbit, with the radius ratio solved so the requested depth is
reachable, the depth then set by third-light dilution (the physically correct
knob at 21" pixels), and `a/R₁` solved from the requested duration. Grazing
minima come out as real V shapes with no floor, eccentric secondaries land at
0.5 + (2/π)e·cos ω, and a 1-mag grazing eclipse is *refused* rather than
silently returned shallow. The injection is applied to flux and magnitude
consistently, or PACE-T's forced-conviction test would convict every in-eclipse
cadence for an inconsistency that exists only in the benchmark.

Because the injected displacement is known per cadence, "did the clip eat the
eclipse" is an exact count. 132 real hosts × 56 (duration, depth) geometries,
hosts drawn from classes with no sharp feature of their own and stratified by
their own scatter so the depth axis is also an SNR axis. Depth is measured over
a **phase window**, as a downstream fitter would, so a clip that empties the
window scores 0.000 rather than being scored on the two cadences it happened to
miss; the host's own contribution under the same keep-mask is differenced out.

Figure: [`outputs/figures/dip_recovery.png`](outputs/figures/dip_recovery.png).

### Measured depth / true depth, over duration × depth

| duration (% of P) | \| | 0.005 | 0.01 | 0.02 | 0.05 | 0.1 | 0.2 | 0.5 | 1.0 mag |
|---|---|---|---|---|---|---|---|---|---|
| **v1, 5σ MAD ×3** | | | | | | | | | |
| 0.3 % | | 1.00 | 1.00 | 0.98 | **0.00** | **0.00** | **0.00** | **0.00** | **0.00** |
| 1.2 % | | 1.00 | 1.00 | 1.00 | **0.00** | **0.00** | **0.00** | **0.00** | **0.00** |
| 5 % | | 1.00 | 1.00 | 1.00 | **0.00** | **0.00** | **0.00** | **0.00** | **0.00** |
| 20 % | | 1.00 | 1.00 | 1.00 | **0.00** | **0.00** | **0.00** | **0.00** | **0.00** |
| **v2, PACE-T** | | | | | | | | | |
| 0.3 % | | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.83 | 0.73 |
| 1.2 % | | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| 5 % | | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| 20 % | | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |

Pooled over every cell with an eclipse deeper than 0.05 mag:

| | eclipse floor kept | walls kept | secondary kept | total signal kept | depth recovered | **eclipse erased entirely** |
|---|---:|---:|---:|---:|---:|---:|
| v1 5σ MAD ×3 | **0.000** | 0.010 | 0.023 | **0.024** | **0.000** | **83.5%** |
| v2 PACE-T | **1.000** | 1.000 | 1.000 | **1.000** | **1.000** | **0.28%** |

"Erased entirely" is the fraction of (host, geometry) cases where the recovered
depth is below 2% of the true depth — the fitter finds no eclipse at all. The
clip does this to **five out of every six** eclipses deeper than 0.05 mag, and
to 18.1% of those shallower than that. The boundary in the table is a boundary
in *depth*, not in duration: a 20%-duty, 1-mag eclipse is deleted as completely
as a 0.3%-duty one, because the clip's `σ` is estimated from the out-of-eclipse
cadences and every in-eclipse cadence is an outlier by construction whatever its
duration.

### Where each method actually breaks

Duration and period are not independent controls on whether a cleaning can see
an eclipse. What a corroboration test has to work with is the number of cadences
on the floor of **one** eclipse, `duty · P / cadence`. Holding that fixed while
duration and period each move by a decade separates the two
(`--sweep npe`, 132 hosts):

| cadences on one eclipse floor | 1 | 2 | 3 | 4 | 5 | 6 | 7 | ≥8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| v1, 0.2 mag | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | **0.00** |
| v1, 0.8 mag | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | **0.00** |
| PACE-T, 0.05 mag | 0.00 | 0.00 | 0.67 | **1.00** | 1.00 | 1.00 | 1.00 | **1.00** |
| PACE-T, 0.2 mag | 0.00 | 0.00 | 0.00 | 0.38 | **1.00** | 1.00 | 1.00 | **1.00** |
| PACE-T, 0.8 mag | 0.00 | 0.00 | 0.00 | 0.00 | 0.31 | 0.72 | **1.00** | **1.00** |

Two different shapes of failure, and the difference is the whole argument.

* **v1 has no boundary.** It fails identically at 2 cadences and at 275. Nothing
  about the eclipse being better resolved helps, because resolution was never
  what it was testing.
* **PACE-T has one, at about 7 cadences** (~15 min at 2-min cadence), and it is
  depth-dependent in the direction physics requires: a deeper excursion is a
  stronger outlier and needs more corroborating points before it is acquitted.
  Below ~4 cadences an eclipse genuinely is a momentum dump as far as any
  witness can tell, and this is a limit of the information, not of the tuning.
  Splitting the same rows by period decade at fixed cadences-per-eclipse gives
  1.000/1.000/1.000 at 5 cadences and 0.14/0.50/0.49 at 4 — the boundary is in
  cadences, not in period, as claimed.

**Does the real cohort cross it?** Measured on 600 real EA/EB/EW folded at the
S1-refined period, with the same band definitions the injection uses:

| | below 5 cadences | below 7 | below 10 | median |
|---|---:|---:|---:|---:|
| all EA/EB/EW | 0.50% | **1.00%** | 2.00% | **46 cadences** |
| EA only | 0.46% | 1.14% | 2.06% | 49 |

**1.0% of real eclipsers fall below PACE-T's limit, and the median sits seven
times clear of it.** Against v1, which erases 83.5% of them.

### Robustness

* **A 2× catalogue alias changes nothing.** Handing PACE-T a period twice the
  truth — the error the S1 alias audit finds in ~1 object in 5 — leaves the
  median depth recovered at 1.000, because a 2× fold still resolves the eclipse
  coherently (it simply appears at phases 0 and 0.5). The only movement is at
  2.5% duty and ≥0.5 mag, where floor retention goes 1.000 → 0.87.
* **Shape does not matter to either verdict.** Along the grazing axis at the
  reference cell, v1 gives 0.000 at graze 0.00 / 0.60 / 0.85 and PACE-T 1.000 at
  all three. Same for eccentricity 0.0 / 0.3 / 0.6.
* **The no-period tier is equally safe, and it is not hypothetical.** 15.68% of
  the real cohort — and **4.9% of real EA** — reach PACE-T with no period that
  clears `min_gain`, so they get the time-domain model and an abstaining W3.
  Benchmarking only the tier-1 path would have tested a route one object in six
  never takes. Run with `periods=None`, tier 2 gives **identical** eclipse
  preservation (floor 1.000, depth 1.000, 0.28% erased — the same cells, the same
  weak corner) and deletes **four times less** out-of-eclipse photometry
  (0.008% against 0.032%), because `k_nom` is 6.0 there rather than 4.5. It pays
  for that conservatism in artifact recall, not in signal (§4, row E).
* **PACE-T is not winning by keeping everything.** Out-of-eclipse cadences are
  deleted at a mean rate of 0.032% by PACE-T against 0.073% by v1 — PACE-T
  removes *half* as much of the photometry that carries no signal, while keeping
  all of the photometry that does.

## 3. The structural result inverts on TESS

The ZTF writeup's central claim is an identifiability argument: ZTF's median
cadence on these objects is 0.91 d, an EA eclipse lasts hours, so **the eclipse
is sub-cadence** and an in-eclipse epoch is genuinely indistinguishable from a
cosmic ray in the time domain. That disqualified the whole smoothness-prior
family — running median, Savitzky-Golay, Hampel, AR/ARMA, CAR(1)/DRW, GPs.

**At 2-min cadence that argument does not hold.** An hours-long eclipse is
hundreds of contiguous cadences, so *duration* becomes a strong, cheap
discriminator that ZTF could not use. The bake-off shows the inversion directly:
Hampel scores 87.1% signal retention on TESS against 90.7% on ZTF but its
cosmic-ray recall goes 52.2% → 96.7%, and AR(2) — the worst method in the ZTF
bake-off at 52.5% EA retention — reaches 82.1% here. The time-domain family is
no longer disqualified; it is merely beaten.

Three consequences for the method:

* **W2 (same night) is meaningless.** "The same night" is ~700 cadences. It is
  replaced by **W1, temporal contiguity**: a real excursion occupies a run of
  consecutive cadences, a cosmic ray or a single thruster firing does not.
* **W3 (same phase, other cycle) is now well supported.** It was harmful on ZTF
  because sparse sampling made same-phase witnesses mostly coincidences. A 27 d
  sector covers tens of cycles at ~700 cadences each.
* **W6 (other filter) has no analogue.** TESS is single-band. The corresponding
  ensemble-level witness is the SPOC `QUALITY` bitmask, which has already been
  applied upstream of this bank (`num_removed_points` in the per-object attrs).

---

## 4. Bake-off

1,761 real light curves, 150 per class across all 12 Gao classes. Each has four
families of synthetic artifact injected at known indices — cosmic rays (1–2
cadences, 6–20σ), momentum dumps (3–20 cadences with a decaying tail),
scattered-light ramps (a rigidly offset contiguous 1–8 h run) and aperture
failures (nonsense mag with inflated `magerr`). *Signal* cadences are defined
independently of every method, as cadences on a genuine phase-repeating
excursion at the catalogue period. (`bench/bakeoff.py`.)

Recall is scored over **recoverable** cadences only — those whose injected
displacement exceeds 4.5× the local scatter. A momentum-dump tail displaced by
0.5σ is undetectable by any method at any threshold, and counting it would score
methods on the injection's amplitude distribution rather than on their own
behaviour.

| method | signal ret. | real ret. | cosmic ray | dump | ramp | aperture | s/obj |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 `mad_clip(5,3)` **status quo** | 92.6 | 99.0 | 60.1 | 19.0 | 13.1 | 66.9 | 0.002 |
| 2 asymmetric MAD 5/15 | 98.4 | 99.8 | 30.6 | 9.1 | 6.6 | 53.8 | 0.001 |
| 3 Hampel (time, 1 h) | 87.1 | 95.6 | 96.7 | 61.6 | 3.8 | 98.6 | 0.745 |
| 4 AR(2) innovations | 96.5 | 99.0 | 92.1 | 43.3 | 5.3 | 98.4 | 0.220 |
| 5 CAR(1)/DRW Kalman | 96.2 | 99.1 | 81.7 | 40.9 | 1.7 | 83.2 | 0.077 |
| 6 phase-binned median clip | 97.6 | 99.4 | 95.6 | 77.9 | 69.8 | 97.8 | 0.008 |
| 7 PACE-T model only | 99.8 | 99.9 | 89.8 | 66.2 | 57.3 | 79.2 | 0.577 |
| 8 PACE-T +W1 (or) | 100.0 | 100.0 | 85.7 | 9.9 | **0.0** | 77.5 | 0.582 |
| 9 PACE-T +W3 (or) | 99.9 | 99.9 | 79.5 | 52.9 | 48.6 | 69.4 | 0.582 |
| A PACE-T +W1\|W3 (any) | 100.0 | 100.0 | 75.9 | 8.0 | **0.0** | 68.1 | 0.593 |
| B PACE-T +W1&W3 (all) | 99.9 | 99.9 | 89.0 | 54.3 | 48.6 | 78.8 | 0.584 |
| **C PACE-T +W1&W3 +force — DEFAULT** | **99.9** | **99.9** | **89.0** | **54.3** | **48.6** | **79.2** | 0.602 |
| D C + level-shift test | 98.5 | 99.0 | 89.3 | 59.9 | **79.4** | 79.6 | 1.626 |
| E PACE-T no period (tier 2) | 100.0 | 100.0 | 46.9 | 3.4 | 0.0 | 52.2 | 0.005 |

Signal retention by class (%):

| method | EA | EB | EW | RRab | DSCT | ROT | GCAS | YSO |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 status quo | **48.1** | 87.6 | 99.8 | 100.0 | 100.0 | 99.8 | 99.9 | 97.3 |
| 3 Hampel | 93.4 | 90.9 | 82.8 | 84.5 | 77.1 | 99.8 | 99.8 | 99.9 |
| 4 AR(2) | 82.1 | 96.6 | 99.1 | 96.5 | 99.4 | 99.3 | 99.8 | 99.1 |
| 6 phase-binned median | 89.3 | 96.7 | 99.7 | 97.4 | 100.0 | 99.5 | 97.8 | 94.3 |
| 8 PACE-T +W1 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | **100.0** |
| **C PACE-T (default)** | **99.8** | **99.9** | 100.0 | 100.0 | 100.0 | 99.8 | 99.2 | 98.2 |

**Row C dominates the status quo on all six axes at once** — 99.9% signal
retention against 92.6%, and higher recall of every artifact family (89.0 vs
60.1, 54.3 vs 19.0, 48.6 vs 13.1, 79.2 vs 66.9). EA signal retention goes
48.1% → 99.8%. The ZTF status-quo figure for EA was 47.6%; TESS reproduces it
almost exactly, which is a useful independent check that both benchmarks are
measuring the same failure.

### What the ablations decided

* **Witnesses are combined conjunctively (`combine="all"`), not disjunctively.**
  This is the one real methodological change from ZTF PACE. On TESS, W1 alone is
  too generous: a scattered-light ramp or a momentum dump *is* a contiguous run
  of cadences, so it corroborates itself under a contiguity test — exactly as
  bad nights corroborated themselves under ZTF's W2. Rows 8 and A take ramp
  recall to **0.0%** and dump recall to ~9%. The discriminator that separates a
  ramp from a real feature is recurrence, so the TESS witness is "contiguous
  **and** recurring at the same phase". Row B recovers ramp recall to 48.6% and
  dump to 54.3% for 0.1pt of signal retention.
* **The level-shift test is OFF by default** — the second real departure from
  ZTF, where it was nearly free. On TESS a contiguous offset run is what an
  eclipse, a flare decay and a spot crossing look like, so it cannot be had for
  free. Row D buys ramp recall 48.6 → 79.4% for 1.4pt of signal retention,
  concentrated where it hurts (EA 99.8 → 97.0, YSO 98.2 → 93.4, ROT 99.8 →
  97.7), and on real uncorrupted photometry it deletes 1.13% of all cadences and
  touches 56.9% of objects — eleven times PACE-T's own deletion rate, for no
  measured gain in fold depth. Under this pipeline's asymmetric loss that trade
  is not worth taking. It remains available and benchmarked.
* **Forced conviction is free.** Rows B → C differ only in the aperture-failure
  column (78.8 → 79.2) and cost nothing. Kept.
* **Row 6 vs row 7 is the same comparison it was on ZTF**: a phase-*binned*
  median smears a narrow eclipse, so the core is still clipped (89.3% EA
  retention). Resolving the eclipse needs local-**linear** regression with a
  per-node adaptive bandwidth.

---

## 5. Result on real, uncorrupted photometry

The other half of "are we chopping anything off" — the same 1,761 curves, no
injection.

| class | deleted | eclipse-phase enrichment | amplitude retained | fold-depth retained |
|---|---:|---:|---:|---:|
| EA | 8.091% → **0.180%** | 6.06× → **1.86×** | 0.411 → **1.000** | 0.305 → **1.000** |
| EB | 3.274% → **0.096%** | 8.02× → **0.72×** | 1.000 → 1.000 | 1.000 → 1.000 |
| YSO | 0.209% → 0.196% | 3.51× → **1.60×** | 1.000 → 1.000 | 1.000 → 1.000 |
| EW | 0.079% → 0.038% | 5.02× → **0.95×** | 1.000 → 1.000 | 1.000 → 1.000 |
| **all 12** | **1.031% → 0.104%** | **6.45× → 1.29×** | 1.000 → 1.000 | 1.000 → 1.000 |

PACE-T touches slightly *more objects* (32.8% vs 29.2%) but removes **ten times
fewer cadences**, and its deletions are no longer aimed at the eclipse: cohort
enrichment falls from 6.45× to 1.29×, which is close to the 1.0 of a cleaning
that does not care where in phase it deletes.

---

## 6. Robustness

720 objects, 60 per class. (`bench/robustness.py`.)

**Wrong period.** The catalogue period is a period-finder output, and period
finders return P/2 and 2P. If a wrong fold silently produced a bad reference,
PACE-T would nominate real signal and `min_gain` would be the only thing
standing between the pipeline and a repeat of the MAD failure.

| period supplied | signal ret. | deleted | used phase model | EA signal ret. |
|---|---:|---:|---:|---:|
| true P | 99.82% | 0.112% | 88.2% | 99.54% |
| P/2 | 99.82% | 0.044% | 25.8% | 99.82% |
| 2P | 99.82% | 0.102% | 91.0% | 99.40% |
| 1.37P | 99.73% | 0.046% | 9.9% | 96.81% |
| P/3 | 99.97% | 0.006% | 1.0% | 100.00% |
| random P ∈ [0.1, 10] d | 99.54% | 0.084% | 27.8% | 96.04% |

The `min_gain` gate does its job: a fold that explains nothing drops the object
to the conservative tier (`used phase model` falls from 88% to 1–28%) rather
than clipping against a meaningless model. Even a *random* period costs 0.3pt of
signal retention. 2P is safe because folding at twice the period still fits.

**Parameter sensitivity.** Each swept one at a time, on real uncorrupted data.

| parameter | range swept | signal retention range | deletion-rate range |
|---|---|---|---|
| `k_nom` | 3.5 – 6.0 | 99.75 – 99.90% | 0.197 – 0.056% |
| `phase_err` | 0.0 – 0.020 | 99.75 – 99.89% | 0.127 – 0.077% |
| `dphi` | 0.001 – 0.016 | 99.80 – 99.84% | 0.122 – 0.102% |
| `n_wit` | 1 – 5 | 99.80 – 99.82% | 0.110 – 0.121% |
| `min_gain` | 0.05 – 0.40 | 99.80 – 99.83% | 0.134 – 0.101% |

No result here is tuned. Signal retention moves by at most 0.15pt across the
whole of any parameter's range, and the two witness parameters (`dphi`, `n_wit`)
and `min_gain` are **inert** — they should not be quoted as tuned values, and
changing them will not fix anything. `phase_err` is the only one with a directed
effect on the class that matters: EA signal retention 98.92% at 0 to 99.90% at
0.020, confirming that the gradient-inflation term is what protects ingress and
egress, exactly as on ZTF.

---

## 7. Known limits

* **EA deletions are still 1.86× enriched at eclipse phase.** Fold depth and
  amplitude are preserved to 1.000, so the residual sits on eclipse *wings*, not
  depth — but it is not zero. This is the same residual the ZTF work reported
  (1.90×), from the same cause.
* **YSO is the weakest class**, at 98.2% signal retention against W1-only's
  100.0%. YSO dippers and bursters are aperiodic, so their genuine excursions are
  contiguous but do not recur at a fixed phase — they pass W1 and fail W3, and
  the conjunction convicts them. On real uncorrupted photometry the practical
  cost is 0.196% of YSO cadences. If that matters for a downstream stage, pass
  `witnesses=("W1",)` for the quasi-periodic classes; row 8 is what that buys
  (100.0% everywhere) and what it costs (ramp recall 0.0%).
* **Momentum dumps and ramps top out near 50%.** Both are amplitude-limited more
  than method-limited — recall is already scored on the recoverable subset, but
  a ramp only 2σ deep over 8 h is a genuinely ambiguous object. The level-shift
  test is the lever if this ever becomes the binding constraint (§4).
* **Eclipses resolved by fewer than ~7 cadences are convicted** (§2). Below ~4
  cadences on the eclipse floor the excursion is genuinely indistinguishable
  from a momentum dump: it is contiguous, it is short, and at 2-3 points per
  cycle the same-phase witness has nothing to corroborate with. This is a limit
  of the information in the light curve, not of the tuning, and lowering
  `n_wit` or `dt_run` to reach it would readmit the dumps. It touches **1.0% of
  real EA/EB/EW**, whose median object sits at 46 cadences — seven times clear.
  The cases that do fall below it are short-period, very-low-duty systems, and
  they are flagged rather than fixed: their `n_convict` is anomalous relative to
  their class.
* **Correlated artifacts have no per-object fix**, here as on ZTF. The TESS
  analogue of the ensemble pass is the SPOC `QUALITY` bitmask, already applied
  upstream. `pace_tess(bad_cadences=...)` is the hook if a sharper mask is built.

## 8. Tests that did NOT discriminate

Reported so they are not re-run or mistaken for evidence.

* **`dphi`, `n_wit` and `min_gain` sweeps.** Flat to within 0.04pt across their
  whole ranges (§6). W3's phase tolerance and the witness count do not matter at
  TESS sampling density, and the `min_gain` gate's *value* does not matter over
  0.05–0.40 — only that a gate exists at all, which the wrong-period table shows.
* **EW, RRab, DSCT, HADS, RRcd template depth.** Identical to three decimal
  places under all three cleanings. These classes are not evidence for or
  against any cleaning; only EA and EB discriminate.
* **Eclipse shape.** Grazing V-minima, flat-floored total eclipses and eccentric
  displaced secondaries all give the same verdict for both cleanings (§2). Shape
  was worth building into the injection to establish that it does *not* matter —
  the failure is set by depth and by cadences-per-eclipse, and by nothing else
  the geometry can vary.
* **Period given to the cleaning.** A 2× alias moves nothing (§2). The `min_gain`
  gate means a period that does not explain the variance is simply not used, and
  a 2× period still explains it.

---

## 9. The method

`pace_tess.pace_tess`. Same six-step skeleton as ZTF PACE; the differences are
flagged inline in the module docstring and summarised in §3 and §4 above.

1. **Reference.** "Outlier" is defined against a model of the star's own
   variability, never a global level. Robust local-linear fit on the phase axis,
   bandwidth chosen per phase node by a local bias/variance score. Bandwidths
   are `(0.004, 0.010, 0.025, 0.06)` over 512 nodes — finer than ZTF's, because
   2-min cadence supports it.
2. **Scale.** Local in phase *and* inflated by `|dm/dφ| · φ_err`. On an eclipse
   wall a small ephemeris error slides the point along a steep slope, so the
   *model* is uncertain there even when the datum is perfect. §6 shows this term
   is worth ~1pt of EA signal retention.
3. **Nominate** at k = 4.5. Nomination is not removal.
4. **Acquit by corroboration**, conjunctively: contiguous in time (W1) **and**
   recurring at the same phase in another cycle (W3).
5. **Force-convict** on internally inconsistent photometry — non-positive flux,
   `magerr` off the object's own locus — and on any externally supplied bad-cadence
   mask.
6. **Two tiers.** With no trusted period (phase model explains < 20% of the
   variance) PACE-T does no amplitude clipping at all: it falls back to a
   local-linear fit *in time* at an hours-scale bandwidth — admissible on TESS
   and not on ZTF — and removes only uncorroborated singletons. Measured
   deletion rate in that tier on real data: 0.002%.

## 10. Using it

`hygiene_switch.clean_lc` is the single entry point. It always applies S0 steps
1–2 (`hygiene.clean`, bit-identical to the frozen reference) and then the policy
named by `TESS_HYGIENE`: `none`, `v1` (the frozen MAD clip, verified
bit-identical to `period_refine.clean_lc_tess` on 40/40 real curves and 20/20
synthetic ones) or `v2` (PACE-T, **the default**).

```python
from final_pipeline.hygiene_switch import clean_lc
t, m, e = clean_lc(g["time"][:], g["mag"][:], g["magerr"][:],
                   periods=[catalogue_period], flux=g["flux"][:])
```

Pass `periods` whenever a period is known — without it PACE-T falls to tier 2,
which deletes ~50x less and catches far less: cosmic rays 46.9% vs
89.0%, dumps 3.4% vs 54.3%, ramps 0% vs 48.6% (rows E and C of the bake-off).

Cost: 0.60 s/object, so ~23 min for the full 69,295-object cohort on 30 workers.
Unit tests: `python final_pipeline/tests/test_pace_tess.py` (8 invariants,
including v1 parity against the live frozen reference).
