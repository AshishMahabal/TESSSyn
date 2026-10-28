# TESSSyn

**165,000 labelled synthetic TESS light curves in eleven variability classes, each class calibrated to be no easier than the real survey.**

[![Paper](https://img.shields.io/badge/paper-10.5281%2Fzenodo.23195170-1b3a6b)](https://doi.org/10.5281/zenodo.23195170)
[![Data](https://img.shields.io/badge/data-Zenodo-1b3a6b)](https://doi.org/10.5281/zenodo.XXXXXXX)
![Python 3.9](https://img.shields.io/badge/python-3.9-informational)
![CUDA optional](https://img.shields.io/badge/CUDA-optional-informational)

Each curve is a real TESS template painted onto a real two-minute TESS observing window. Its period is exact, so the label is known without error. This repository holds the generator that produced the published set (`synth_v6`) and the tools to read it. The [paper](https://doi.org/10.5281/zenodo.23195170) describes the method.

<p align="center">
  <img src="docs/figures/gallery.png" width="100%" alt="One delivered curve per class, folded at its true period, over the template it was painted from">
</p>
<p align="center"><sub>One typical curve per class, folded at its true period (points), over the real template it was painted from (line). Classes run from the easiest fold (top left) to the hardest.</sub></p>

<table>
<tr>
<td><b>165,000</b> curves<br><sub>15,000 per class</sub></td>
<td><b>2.6 × 10⁹</b> measurements<br><sub>median 16,182 per curve over 25 d</sub></td>
<td><b>131,816 / 16,456 / 16,728</b><br><sub>train / val / test, split by template</sub></td>
<td><b>bit-exact</b><br><sub>the published set rebuilds from this repository</sub></td>
</tr>
</table>

**Contents:** [Quick start](#quick-start) · [The data files](#the-data-files) · [Reading curves](#reading-curves) · [How a curve is built](#how-a-curve-is-built) · [Regenerating the set](#regenerating-the-set) · [Reproducibility](#reproducibility) · [Repository layout](#repository-layout) · [Citation](#citation)

---

## Quick start

**1. Code and environment**

```bash
git clone https://github.com/AshishMahabal/TESSSyn.git && cd TESSSyn
conda create -n tesssyn python=3.9 && conda activate tesssyn
pip install numpy==1.26.4 scipy==1.13.1 pandas==2.3.3 h5py==3.14.0 \
            scikit-learn==1.6.1 matplotlib==3.9.2 pyarrow==21.0.0
```

These are the versions that produced the published set. Reading the data needs only `numpy`, `pandas`, `pyarrow` and `h5py`. The optional GPU path also needs `torch==2.5.1` and `nvcc` ([details](#regenerating-the-set)).

**2. Data.** Download the files from the [Zenodo data record](https://doi.org/10.5281/zenodo.XXXXXXX) into one folder, and point the code at it:

```bash
export TESS_FP_OUTPUT_ROOT=/path/to/TESSSyn-data
```

**3. Read a curve**

```python
from tesssyn import SynthSet

ds = SynthSet()                       # reads $TESS_FP_OUTPUT_ROOT
lc = ds[12345]
lc.time, lc.mag, lc.sigma             # BTJD, magnitudes, per-point noise
lc.P, lc.cls, lc.split                # 10.78 d, 'Cepheids', 'train'
```

**4. See how a curve is built**

```bash
python examples/anatomy.py --cls DSCT    # writes examples/figures/anatomy_DSCT.png
```

Alternatively, open [`examples/anatomy.ipynb`](examples/anatomy.ipynb), which already includes the output for all eleven classes.

---

## The data files

All files sit together in one folder (`$TESS_FP_OUTPUT_ROOT`).

| File | Size | Contents | Needed to |
|---|--:|---|---|
| `synth_v6.h5` | 10.0 GB | magnitudes of all 165,000 curves, plus one row of labels and provenance per curve | read curves |
| `donors.h5` | 8.7 GB | the 69,295 real TESS observing windows: times, formal errors, excess noise | read curves (times and errors) |
| `synth_v6_summary.parquet` | 16 MB | the per-curve table of `synth_v6.h5`, without the magnitudes | filter and select |
| `templates.h5` | 120 MB | 65,286 real light-curve shapes, one per source star | rebuild or repaint |
| `char_table.global_v6.parquet` | < 1 MB | per-class priors and the calibrated generator settings | rebuild or repaint |
| `char_priors.npz`, `s1_refine.parquet`, `holdout.parquet`, `templates_summary.parquet`, `donors_summary.parquet` | 38 MB | inputs of the resynthesis stage | repaint |
| `calibration_report_global_v6.parquet` | < 1 MB | the real-data targets of the acceptance checks | verify |

These eleven files (18.8 GB) are the whole data record. [docs/DATA_FILES.md](docs/DATA_FILES.md) gives their checksums and lists the other files the pipeline writes, which are not in the record.

The class codes are `Cepheids DSCT EA EB EW GCAS HADS ROT RRab RRcd YSO`. They follow Table 5 of [Gao et al. (2025)](https://ui.adsabs.harvard.edu/abs/2025ApJS..276...57G), from which the real cohort is drawn.

### How a curve is stored

Times and errors are not duplicated. Each synthetic curve was painted on a real observing window, and the curve stores the row of that window in `donors.h5`. Storing the times once saves about 21 GB.

```
synth_v6.h5                                   donors.h5
───────────                                   ─────────
mag[ offsets[i] : offsets[i+1] ]   ← curve i  time_offset[ offsets[r] : offsets[r+1] ] + t0[r]   ← BTJD
P[i], cls[i], split[i], ...                   magerr     [ offsets[r] : offsets[r+1] ]
donor_sample_row[i] = r  ─────────────────▶   sigma_excess[r]
```

The noise in `mag` was drawn with variance `magerr² + sigma_excess²`. `SynthSet` returns the square root of that as `lc.sigma`, the per-point uncertainty to give a model.

---

## Reading curves

[`tesssyn.py`](tesssyn.py) is a single file that does the join above. It does not depend on the pipeline.

```python
from tesssyn import SynthSet

ds = SynthSet("/path/to/TESSSyn-data")
ds.table                                    # one row per curve (pandas)

train = ds.select(split="train")            # row numbers
rr    = ds.select(cls="RRab", split="test")
ecl   = ds.select(cls=["EA", "EB", "EW"], complete=True)   # windows ≥ 1.5 cycles

for lc in ds.iter(rr):                      # sorted rows read fastest
    fold = (lc.time / lc.P) % 1.0
```

The HDF5 handles are opened separately in each process, so a `SynthSet` can be passed to a PyTorch `DataLoader` with several workers:

```python
import torch

class Curves(torch.utils.data.Dataset):
    def __init__(self, ds, rows): self.ds, self.rows = ds, rows
    def __len__(self): return len(self.rows)
    def __getitem__(self, k):
        lc = self.ds[self.rows[k]]
        return lc.time, lc.mag, lc.sigma, lc.P

loader = torch.utils.data.DataLoader(Curves(ds, train), batch_size=64, num_workers=8,
                                     collate_fn=lambda b: b)   # curves differ in length
```

<details>
<summary><b>Without the helper: plain h5py</b></summary>

```python
import h5py, numpy as np

with h5py.File("synth_v6.h5") as s, h5py.File("donors.h5") as d:
    i = 12345
    mag = s["mag"][s["offsets"][i]:s["offsets"][i + 1]]
    r = s["donor_sample_row"][i]
    a, b = d["offsets"][r], d["offsets"][r + 1]
    time = d["time_offset"][a:b].astype(np.float64) + d["t0"][r]
    sigma = np.hypot(d["magerr"][a:b], np.nan_to_num(d["sigma_excess"][r]))
    P, cls = s["P"][i], s["cls"][i].decode()
```

</details>

<details>
<summary><b>Per-curve columns</b> (<code>synth_v6.h5</code> and <code>synth_v6_summary.parquet</code>)</summary>

| Column | Meaning |
|---|---|
| `P` | generated period (d), the exact label |
| `cls`, `split` | class; `train` / `val` / `test` |
| `amplitude` | drawn amplitude $A$ (mag) |
| `n_points`, `baseline` | window length in points and in days |
| `is_partial` | the window covers fewer than 1.5 cycles of `P` (3.8% of curves) |
| `snr` | $\tfrac12 A$ over the median white noise |
| `route` | periodicity type of the source template: `clean`, `quasi`, `complex`, or `partial` |
| `theta_synth`, `theta_snap` | fold quality $\bar\theta$ at `P`, and minimised on the local grid around `P` |
| `p_ratio`, `recovered` | recovered period over `P` from a blind search, and whether it is `P` or a simple harmonic |
| `template_index` | row of the source shape in `templates.h5` |
| `donor_sample_row` | row of the observing window in `donors.h5` |
| `asym_s`, `het_mult`, `outlier_frac` | per-curve draws of the rise/fall warp, knob multiplier and outlier rate |
| `job` | draw index; with the seed it regenerates the curve |

</details>

**Points to keep in mind**

- **Splits are by template.** No source star's shape appears in two splits, so a test score is not inflated by morphology the model has already seen.
- **Classes are balanced** (15,000 each). The real sky is not: rotators and γ Cas dominate it, and periods above 8 d are under-represented here relative to the real cohort. Reweight by class if the target is the survey's own mix.
- **Times are real BTJD** from one TESS sector, with that sector's gaps and two-minute cadence. A model trained on them has seen TESS sampling, not an idealised grid.

---

## How a curve is built

Every curve starts from a real template on a real window, and the calibrated mechanisms are added one at a time. [`examples/anatomy.py`](examples/anatomy.py) rebuilds any delivered curve from its recorded recipe and draws it after each step. The rebuild uses the production random stream, and the script checks that the final step equals the stored curve bit for bit.

<p align="center">
  <img src="docs/figures/anatomy_DSCT.png" width="100%" alt="A delta Scuti curve built up step by step">
</p>
<p align="center"><sub>A typical δ Scuti curve, the one class that uses every mechanism. Columns show the full window, the first three cycles, and the fold at the true period. The fold quality θ̄ rises from 0.015 for the clean template to 0.833 for the delivered curve.</sub></p>

```bash
python examples/anatomy.py                        # all eleven classes, one figure each
python examples/anatomy.py --cls EA,ROT           # selected classes
python examples/anatomy.py --cls RRab --row 123456  # one particular curve
python examples/anatomy.py --gallery              # the overview figure at the top
```

The figures go to `examples/figures/`. [`examples/anatomy.ipynb`](examples/anatomy.ipynb) walks through the same thing class by class, with the calibrated settings of each class and every figure already rendered.

Which mechanisms a class uses, and how strongly, is set by `char_table.global_v6.parquet`:

| Mechanism | Column | Used by |
|---|---|---|
| rise/fall warp κ | `asym_med` | all classes |
| phase wander δ | `phase_drift` | all except EW and RR Lyrae c/d |
| amplitude envelope η | `drift_amp` | Cepheids, HADS, δ Scuti, ROT, γ Cas, YSO |
| extra pulsation modes β | `beat_scale`, `two_freq` | δ Scuti |
| correlated noise ρ, τ | `red_frac`, `red_tau_frac` | all except EB and RR Lyrae ab |
| white noise | the donor window's own errors | all classes |
| outliers | per-curve rate drawn from the class | all classes |
| per-curve spread *h* of η, ρ, δ | `knob_het` | all except Cepheids and ROT |

---

## Regenerating the set

There are three entry points, depending on how far back you want to go.

| Start from | Needs | Command | Time |
|---|---|---|--:|
| Released products | the data record | repaint `synth_v6.h5`, or paint a set of any size (below) | 2 min (GPU) |
| Raw TESS photometry | the input file (below) | `scripts/run_pipeline.sh` | ≈ 2 h |
| A completed run | its output folder | `paper/refresh.sh global_v6 synth_v6` (paper tables and figures) | minutes |

**Repaint from the released products.** This reruns only the final stage and its acceptance test:

```bash
cp $TESS_FP_OUTPUT_ROOT/char_table.global_v6.parquet $TESS_FP_OUTPUT_ROOT/char_table.parquet
python -m final_pipeline.stages.s5_resynth --per-class 15000 --n-jobs 60 --gpu \
       --out repaint/synth_v6.h5
python -m final_pipeline.bench.verify_synth --synth repaint/synth_v6.h5 \
       --report $TESS_FP_OUTPUT_ROOT/calibration_report_global_v6.parquet
```

The result is byte-identical to the published `synth_v6.h5`, and all seven acceptance checks pass. Without a GPU, drop `--gpu`; the magnitudes and labels do not change.

**Paint a set of any size.** [`scripts/generate.sh`](scripts/generate.sh) takes the number of curves per class, paints them from the data record with the same calibrated generator, runs the acceptance test, and writes the set next to `donors.h5`:

```bash
scripts/generate.sh 2000                 # 2000 per class -> $TESS_FP_OUTPUT_ROOT/synth_n2000.h5
scripts/generate.sh 500 my_set           # 500 per class  -> my_set.h5
CLASSES=EW,EA scripts/generate.sh 5000   # two classes only
GPU=0 scripts/generate.sh 2000           # without a GPU (slower, same output)
```

```python
ds = SynthSet(product="synth_n2000")
```

`scripts/generate.sh 15000` rebuilds the published set. The acceptance thresholds were set on the full set, so below about 4,000 curves per class a FAIL line can be sampling noise rather than a defect.

**Full chain from raw photometry**

```bash
TESS_FP_BANK=/path/to/tess_combined.h5 CORES=60 scripts/run_pipeline.sh
```

```mermaid
flowchart LR
    B[("tess_combined.h5<br/>69,295 real light curves")] --> S0["S0b clean<br/><sub>hygiene.parquet</sub>"] --> S1["S1 refine periods<br/><sub>s1_refine.parquet</sub>"]
    S1 --> H["S4a hold out 10%<br/><sub>holdout.parquet</sub>"] --> S3["S3 templates<br/><sub>templates.h5</sub>"]
    H --> D["S4b donor windows<br/><sub>donors.h5</sub>"]
    S3 --> S2["S2 class priors<br/><sub>char_table.parquet</sub>"] --> C["S5a calibrate<br/><sub>char_table.global_v6</sub>"]
    D --> C --> R["S5b paint<br/><sub>synth_v6.h5</sub>"] --> V["verify<br/><sub>7 checks</sub>"]
```

| Variable | Default | Effect |
|---|---|---|
| `TESS_FP_BANK` | `data/tess_combined.h5` | input light-curve file |
| `TESS_FP_OUTPUT_ROOT` | `final_pipeline/outputs` | where every product and log is written |
| `CORES` | `60` | worker processes; results do not depend on it |
| `GPU` | `1` | `1` runs the fold-quality searches on the GPU, `0` on the CPU |
| `FROM` | `s0b` | resume at a stage: `s0b s1 holdout s3 donors s2 cal resynth verify extras` |
| `PY` | `python` | interpreter |

Each stage writes its own log to the output folder. Stages can also be run one at a time, for example `python -m final_pipeline.stages.s3_templates --n-jobs 60`; each takes `--help`.

<details>
<summary><b>Run time per stage</b> (AMD Threadripper 9970X, 60 workers, two RTX 6000 Ada)</summary>

| Stage | Wall time | Writes |
|---|--:|---|
| S0b cleaning | 5 min | `hygiene.parquet`, `hygiene_rejects.parquet` |
| S1 period refinement | 9 min | `s1_refine.parquet` |
| S4a hold-out | < 1 s | `holdout.parquet` |
| S3 templates | 45 min | `templates.h5`, `templates_summary.parquet` |
| S4b donors | 19 min | `donors.h5`, `donors_summary.parquet` |
| S2 characterisation | 1 s | `char_table.parquet`, `char_priors.npz` |
| S5a calibration | 39 min | `char_table.global_v6.parquet`, `calibration_*_global_v6.parquet` |
| S5b resynthesis | 2 min | `synth_v6.h5`, `synth_v6_summary.parquet` |
| acceptance test | 0.5 min | `verify_v6.log` |

On the CPU only, calibration takes about 6.5 h instead of 39 min and selects the same settings.

</details>

<details>
<summary><b>GPU setup</b></summary>

The GPU kernel ([`final_pipeline/gpu_pdm.cu`](final_pipeline/gpu_pdm.cu)) is compiled on first use with `nvcc`, which must be on `PATH` or given by `$NVCC`. The compiled library is cached in `~/.cache/tessdatagen_gpu`, or in `$TESSDATAGEN_GPU_CACHE`. PyTorch (`torch==2.5.1`) provides the device memory and streams.

</details>

<details>
<summary><b>Input file layout</b> (<code>tess_combined.h5</code>, 26.7 GB)</summary>

The input file holds one sector per target: the earliest sector with two-minute SPOC PDCSAP photometry at [MAST](https://archive.stsci.edu/missions-and-data/tess), for the targets of Gao et al. (2025), Table 5. Magnitudes are instrumental, $m=-2.5\log_{10}F$.

```
lightcurves/<sample_id>/time       float64   BTJD
                       /mag        float32
                       /magerr     float32
                       /flux       float32   PDCSAP flux
                       /fluxerr    float32
metadata/ground_truth/sample_id    one row per object; this order defines the cohort
                     /tic_id
                     /table5_type  class code
                     /period       catalogue period (d)
                     /sector
                     /num_valid_points
```

[`data/table5_missing_from_bank.csv`](data/table5_missing_from_bank.csv) lists the catalogue targets without usable two-minute photometry.

</details>

---

## Reproducibility

Every random draw is seeded per class or per curve, never per worker, so the output does not depend on the number of processes. The full chain was rerun from a clean copy of this code, and every artifact was compared with the published one:

| Artifact | Result |
|---|---|
| cleaning, refined periods, hold-out, donors, class priors | identical |
| calibration grid and selected settings | identical |
| `synth_v6.h5`: magnitudes, periods, labels, splits, provenance | identical |
| templates | identical except 2 of 65,286 γ Cas Gaussian-process fits, at one float32 ulp (BLAS reduction order); no stored magnitude changes |

To run the tests from the repository root against a completed run:

```bash
export TESS_FP_BANK=/path/to/tess_combined.h5 TESS_FP_OUTPUT_ROOT=/path/to/outputs
for t in final_pipeline/tests/test_*.py; do m=${t%.py}; python -m "${m//\//.}"; done
```

Three parity tests compare against the frozen reference implementation the pipeline was ported from. They run when `TESS_REPRO_CODE` points to it and report themselves as skipped otherwise.

---

## Repository layout

```
TESSSyn/
├── tesssyn.py                reader for the released set (numpy, pandas, pyarrow, h5py)
├── examples/
│   ├── anatomy.py            rebuild a curve step by step; per-class figures
│   └── anatomy.ipynb         the same for all eleven classes, rendered
├── final_pipeline/           the generator
│   ├── stages/               one entry point per stage (S0b … S5b)
│   ├── paint.py              the forward model
│   ├── calibrate.py          knob search and selection
│   ├── pdm.py, gpu_pdm.*     fold quality θ̄ (CPU and GPU)
│   ├── bench/                acceptance test and the analyses quoted in the paper
│   └── tests/
├── scripts/run_pipeline.sh   end-to-end driver with the published arguments
├── scripts/generate.sh       paint a set of any size from the data record
├── paper/                    regenerates the paper's tables and figures
├── docs/                     design notes per stage; figures for this page
└── data/                     default location of the input file
```

The notes in [`docs/`](docs/) record the measurements behind each design decision, including the alternatives that were tested and rejected.

---

## Citation

```bibtex
@misc{lohia2026tesssyn,
  author    = {Lohia, Tejas and Mahabal, Ashish},
  title     = {Synthetic Training Sets No Easier Than the Survey:
               Difficulty-Calibrated {TESS} Light Curves for Machine Learning},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.23195170},
  url       = {https://doi.org/10.5281/zenodo.23195170}
}
```

Please also cite the TESS mission (Ricker et al. 2015, *JATIS* 1, 014003), the SPOC pipeline (Jenkins et al. 2016, *Proc. SPIE* 9913, 99133E), and the source catalogue (Gao et al. 2025, *ApJS* 276, 57).
