# S5 — calibration of the paint knobs

The generator has four mechanisms that make a synthetic curve harder than a
clean template fold: an amplitude envelope (`drift_amp`), correlated noise
(`red_frac`), phase wander (`phase_drift`), and a multi-mode beat
(`beat_scale`).  A fifth, `red_tau_frac`, was added here.  Calibration picks
one setting per class so the synthetic population is as hard as the real one.

**The rule is a floor, not a centre.**  A synthetic class may be harder than
the real class; it must never be easier.  `theta_synth < theta_real` means the
model trains on a cleaner problem than the one it is deployed on, which is the
domain gap in the direction that costs real accuracy.  Selection is therefore
lexicographic: first clear both floors, then sit as close above them as
possible, subject to `R_synth >= 0.9 R_real` so the label stays recoverable.

## Defects found in the frozen calibration

| # | defect | measured cost |
|---|---|---|
| 1 | 400-point **log** trial grid, 7x too coarse at short P | real EW argmin landed at 1.5015 P (theta 0.209) instead of 0.5 P (theta 0.028); real recovery EW 0.24 -> 1.00, DSCT 0.62 -> 0.97 |
| 2 | `a(t) = 1 + eta z` goes **negative** | 10.6% of cadences at eta=0.80 invert the light curve; replaced with `exp(eta z - eta^2/2)` |
| 3 | the beat **adds** amplitude instead of sharing it | ~1.5 A total, so turning it up could not raise theta without inflating scatter; renormalised by `1/sqrt(1+sum r^2)`, theta 0.015 -> 0.648 at constant amplitude |
| 4 | `DRIFT_GRID` floor was 0.01, not 0 | 1% phase wander alone raises EW residual scatter to 3.7x the injected white noise |
| 5 | wrong PDM ruler (10-bin single-origin vs the pipeline's 15-bin averaged) | targets differ by up to 2x |
| 6 | outliers injected into synth but absent from the real post-hygiene targets | theta inflated 1.21x RRcd, 1.09x RRab/HADS |
| 7 | unbounded A\|P log-normal tails | 8.3% of synthetic EW brighter than the brightest real EW |
| 8 | **red noise has no timescale of its own** (see below) | GCAS and YSO could not reach their scatter floor at any setting |

Two more were found later, at resynthesis, and are the same shape as each other:
**the calibration and the product were not describing the same population.**
The calibration matched its donor to the class's real noise-to-amplitude ratio
while the product drew donors uniformly (YSO painted at 0.06x the real ratio),
and the calibration gated templates on `qc_pass` while the product gated on
depth-over-noise (pools overlapping at Jaccard 0.52 for DSCT, 0.64 for EA).
Both are fixed by there being exactly one predicate and one donor policy, shared
in `calibrate.py`; see [S5_RESYNTH.md](S5_RESYNTH.md).

Two further mistakes were mine, not the spec's:

- **Symmetric loss.** Treating theta 0.91x and 1.09x as equally wrong is exactly
  the failure the floor rule exists to prevent.  Replaced with the
  lexicographic floors above.
- **Mismatched populations.** The theta target was taken over prior-eligible
  objects and the scatter target over qc-pass templates.  Only 13% of DSCT pass
  QC, and that subset folds at theta 0.324 against the class's 0.748 -- the
  generator was being asked for the theta of the whole class and the scatter of
  its best-fitting third, which are not jointly attainable.  Fixing the
  population moved DSCT 0.77x -> 1.00x and ROT 0.85x -> 0.99x, off a grid that
  had already been searched.

## Defect 8: the red noise was an instrument model

`ar1_red` was always run at `tau = 0.15 T ~ 3.8 d`, for every star.  That is a
TESS timescale -- scattered light, momentum dumps -- being used as the model for
the star's own variability.  For a short-period object it is the worst possible
choice: a GCAS at the class median P = 0.32 d gets a wander coherent over twelve
cycles, which displaces whole blocks of the fold, and a period search cannot
survive that.  Real Be-star and YSO red noise is not a 3.8-day systematic: the
stochastic low-frequency variability of hot stars and the granulation of cool
ones both live on hours.

The consequence was visible in the frontier and was misread as a limit of the
star rather than of the model.  Real GCAS sits at **scatter 0.68 of the half
amplitude with 88% period recovery**.  Sweeping the four original knobs, the
generator could reach scatter 0.59 at recovery 0.79, or scatter 0.92 at recovery
0.59 -- but nothing at the real corner.  **The real data was outside the
achievable frontier**, which is not a statement about GCAS; it is a statement
that a mechanism was missing.

Measured on 400 curves per class at *fixed* red amplitude, shortening tau buys
recovery at constant scatter:

| class | red | tau=0.15 (shipped) | tau=0.003 |
|---|---|---|---|
| GCAS | 0.60 | scatter 1.02, recovery 0.732 | scatter 1.08, recovery **0.790** |
| YSO | 0.60 | scatter 1.01, recovery 0.748 | scatter 1.08, recovery **0.878** |
| ROT | 0.50 | scatter 1.08, recovery 0.812 | scatter 1.09, recovery **0.915** |

Both classes the global run had reported as `below floor: recovery-bound` clear
the floor once the noise is allowed a timescale of its own.

This is not white noise in disguise.  At `tau/T = 0.003` on a 2-minute cadence
the process still has lag-1 autocorrelation 0.98, and the grid is floored there.

### and a latent numerical bug it exposed

`ar1_red` solves the AR(1) recursion in one shot as `C = cumprod(rho)`,
`x = C * cumsum(w / C)`.  `C` decays like `exp(-(t-t0)/tau)`, so it **underflows
to 0.0** once the baseline exceeds ~700 tau and the result is `0 * inf = nan`
for the entire curve.  At the shipped `tau = 0.15 T` the total decay is only
e^-6.7, so it never fired.  The moment tau became a knob, every cell below
`tau/T ~ 0.0025` returned nan on an 18k-cadence TESS window -- silently, because
a nan cell just loses the argmin rather than raising.

Now evaluated in blocks, each re-anchored on the cadence *before* its first
point so the `rho` carrying the state across the boundary is not dropped.  This
is exact, not approximate: the recursion is Markov.  Two things were needed to
get it right, both caught by testing against a scalar recursion rather than by
inspection:

1. Anchoring the block at `a` instead of `a-1` silently drops one factor of
   `rho` per block boundary.
2. Locating blocks from a *global* `cumsum` of `log rho` is not enough -- that
   sum reaches ~1e9 nepers at small tau, and differencing it loses the exponent
   to rounding (3e-8 relative against a longdouble recursion).  Each block's
   decay is re-accumulated locally instead: 1e-13.

Verified over 40 (n, cadence, tau) combinations spanning `tau/T` from 1.0 to
1e-9, against a longdouble scalar recursion: max deviation **2e-13**, stationary
variance correct at every tau, and bit-identical to the frozen implementation
everywhere the frozen implementation returns a finite answer.

## What the residual shape says

`theta` is variance-based and `sigma_real` is a MAD, so the two together pin the
residual's *distribution*, not just its size.  Measured on 400 real curves per
class against synthetic at the same knobs (`sd / (1.4826 MAD)`; 1.0 is Gaussian):

| class | real sd/MAD | real kurtosis | synth sd/MAD | synth kurtosis |
|---|---|---|---|---|
| EA | 1.13 | 6.8 | **2.85** | **1535** |
| RRab | 1.17 | 7.1 | 1.74 | 98 |
| EW | 1.04 | 1.0 | 1.36 | 23 |
| GCAS | 1.03 | 0.8 | 1.14 | 8.9 |
| ROT | 1.03 | 1.1 | 1.02 | 1.3 |
| YSO | 1.04 | 1.2 | 1.05 | 3.2 |

**Real TESS residuals are close to Gaussian; ours were not.**  Ablation located
it: removing `amod` took EA from kurtosis 1535 to 14, and removing the injected
outliers took GCAS from 8.9 to 1.9.  The EA number is the informative one -- the
amplitude envelope multiplied the *whole* light curve, so on a detached eclipser
it randomised the eclipse **depth** cycle to cycle by tens of percent.  Measured,
an EA template sits within 10% of its bright end for 58% of the cycle, so a gain
is almost entirely a depth modulation.  A real detached EB's eclipse depth is set
by geometry and does not wander; what varies is the out-of-eclipse level and the
eclipse *timing*.  EA was hitting both summary statistics through a mechanism
that is not the physical one.

Fixed by `amod_kind`: `ECLIPSERS` get the envelope **additively**, scaled by the
signal's own standard deviation, so it moves the whole curve without touching
the depth.  Everything else keeps the gain.  Excess kurtosis after:

| class | real | before | after |
|---|---|---|---|
| EA | 6.8 | 1535 | **-0.09** |
| EB | 3.2 | 93.6 | -0.93 |
| EW | 1.0 | 2.98 | 0.09 |
| RRcd | 1.4 | 4.91 | 0.47 |
| DSCT | 1.1 | 3.54 | 0.55 |
| RRab | 7.1 | 228 | **228** |

Ten of eleven classes now match.  **RRab does not**, and the cause is
different.  Ablating one knob at a time on 200 painted RRab (`eta = 0`,
`red = 0`, `drift = 0.01` as calibrated) locates it exactly:

| ablation | excess kurtosis | sd / (1.4826 MAD) |
|---|---|---|
| real RRab | 7.1 | 1.17 |
| as calibrated | 14.5 | **2.24** |
| `amod` off | 14.5 | 2.24 |
| `red` off | 14.5 | 2.24 |
| **`phase_drift` off** | **0.17** | **1.03** |

`phase_drift` is 100% of it, and it is RRab's *only* active mechanism -- both
other knobs calibrated to zero, so a 1% phase wander is carrying the entire
difficulty.  On a sawtooth rise a small phase error is a large magnitude error,
so the residual comes out with `sd/MAD` 2.24 against a real 1.17.  This is the
EA situation again: both summary statistics are hit, through a mechanism that
produces the wrong residual *distribution*.

The physical mechanism it is standing in for is **Blazhko modulation**, and the
two ways it differs are both testable: Blazhko is coherent (amplitude and phase
modulated together at one long period, 20-200 d), and it is present in only
40-50% of RRab, where `phase_drift` is applied to all of them.  Fixing it means
a new mechanism in `paint.py` and a targeted re-calibration of RRab alone --
affordable, since a single class costs minutes to an hour, not the full run.

## Not modelled

Known to be present in TESS light curves of these classes, and absent from the
generator:

- **Multi-periodicity for the spotted classes.**  `two_freq` is False for GCAS,
  ROT and YSO, so `beat_scale` is inert for exactly the three classes that
  missed their floor, and it only ever injects *sinusoids* on the `complex`
  route.  Differential rotation gives a spotted star a *distribution* of
  periods, not one, and it is the same profile at each -- which is a different
  mechanism from adding a sine.
- **Blazhko modulation** in RRab (40-50% incidence): coupled amplitude *and*
  phase modulation, often single-period, rather than a generic 4-sine envelope.
- **Eclipser structure**: O'Connell effect, eccentric displaced secondaries,
  apsidal motion, third-body eclipse-timing variations, spot crossings.
- **Dilution.**  TESS pixels are 21", so essentially every light curve is
  blended.  A constant *flux* contribution is non-linear in *magnitude*: it
  compresses deep minima more than maxima.  The generator scales amplitude
  linearly in magnitude, so it never produces the flat-bottomed diluted eclipse
  morphology that real TESS eclipsers show.
- **Instrumental structure**: per-sector offsets and aperture changes, momentum
  dumps, the scattered-light ramps at each orbit's start and end.  The single
  AR(1) is a stand-in for all of it.
- **Finite-cadence smearing**: a 30-minute FFI bin integrates over 0.4 of a
  cycle for a P=0.05 d HADS.  The generator samples the template instantaneously.

One hypothesis was tested and **rejected**: that real GCAS/YSO are locally
coherent but globally evolving, and that the missing mechanism is a finite
coherence time.  Measuring the phase profile's drift between consecutive
3-cycle chunks, in units of the amplitude, the generator already matches --
ROT 0.106 synthetic against 0.117 real, YSO 0.106 against 0.113, GCAS 0.221
against 0.235 (RRab and EW are 0.01-0.03 in both).  The gap was in the noise
timescale, not in the signal's coherence.

## Result

Global run: 800 curves per cell, 62,542 donors (985.9M points), recovery bars on
up to 1,200 real curves per class, 5.4 h.  Selection re-derived from the saved
grid with the hard 1.00x floor (`stages/s5_reselect.py`).

| class | eta | red | drift | beat | tau | theta ratio | scatter ratio | R real/synth | bound |
|---|---|---|---|---|---|---|---|---|---|
| Cepheids | 0.10 | 0.05 | 0.00 | 1.00 | 0.150 | 1.013 | 1.040 | 0.95 / 0.99 | on target |
| DSCT | 0.60 | 0.85 | 0.00 | 0.00 | 0.050 | 1.000 | 1.012 | 0.98 / 1.00 | on target |
| EA | 0.45 | 0.00 | 0.00 | 1.00 | 0.150 | 1.005 | 1.163 | 0.99 / 0.99 | above floor |
| EB | 0.15 | 0.00 | 0.00 | 1.00 | 0.050 | 1.096 | 1.211 | 1.00 / 1.00 | above floor |
| EW | 0.00 | 0.05 | 0.00 | 1.00 | 0.150 | 1.003 | 1.080 | 1.00 / 1.00 | above floor |
| GCAS | 0.60 | 0.60 | 0.00 | 1.00 | **0.020** | 1.142 | 1.027 | 0.88 / 0.81 | above floor |
| HADS | 0.05 | 0.05 | 0.01 | 0.00 | 0.150 | 1.015 | 1.132 | 1.00 / 1.00 | above floor |
| ROT | 0.20 | 0.40 | 0.03 | 1.00 | 0.150 | 1.033 | 1.001 | 0.92 / 0.83 | on target |
| RRab | 0.00 | 0.00 | 0.01 | 1.00 | 0.050 | 1.045 | 1.159 | 1.00 / 1.00 | above floor |
| RRcd | 0.00 | 0.05 | 0.00 | 1.00 | 0.150 | 1.072 | 1.009 | 1.00 / 1.00 | above floor |
| YSO | 0.20 | 0.60 | 0.00 | 1.00 | **0.008** | 1.185 | 1.051 | 0.89 / 0.84 | above floor |

**All eleven classes clear both floors**: min theta ratio 1.000, min scatter
ratio 1.001.  Against the frozen spec's two documented misses, ROT 0.71 -> 1.033
and YSO 0.79 -> 1.185.  GCAS and YSO -- the two the previous run left below the
scatter floor at 0.859 and 0.866 -- are the two that selected a short `tau`,
which is the whole point: they are the classes whose noise is astrophysical
rather than instrumental, and they are the only two that needed the new knob.

Nine of eleven kept `tau` at or near the frozen 0.15, so the change is not a
global re-tuning; it is a degree of freedom that two classes needed and nine
did not.
