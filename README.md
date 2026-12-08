<h1 align="center">TESSSyn</h1>

<p align="center">
Synthetic TESS light curves with exact period labels,<br>
calibrated so that each class is as hard to fold as the real survey.
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.04431"><img src="https://img.shields.io/badge/arXiv-2612.04431-b31b1b" alt="arXiv:2612.04431"></a>
  <a href="https://doi.org/10.22002/d4wng-41b08"><img src="https://img.shields.io/badge/data-10.22002%2Fd4wng--41b08-1b3a6b" alt="Data DOI 10.22002/d4wng-41b08"></a>
  <a href="https://github.com/AshishMahabal/TESSSyn/releases/tag/v1.0.1"><img src="https://img.shields.io/badge/version-1.0.1-informational" alt="Version 1.0.1"></a>
  <img src="https://img.shields.io/badge/python-3.9-informational" alt="Python 3.9">
</p>

<p align="center">
  <img src="docs/figures/gallery.png" width="100%" alt="One curve per class, folded at its true period, over the template it was painted from">
</p>
<p align="center"><sub>One curve per class, folded at its true period (points), over the real template it was painted from (line).</sub></p>

TESSSyn has 165,000 light curves in eleven variability classes. Each curve takes the shape of a real TESS star and places it on the sampling and noise of a real two-minute TESS sector, so the true period is known exactly. Phase wander, amplitude changes, extra modes and correlated noise are then added at strengths fitted per class to real TESS photometry.

This repository has the generator and a small reader for the released set. The data are on [CaltechDATA](https://doi.org/10.22002/d4wng-41b08) and the method is described in the [paper](https://arxiv.org/abs/2612.04431).

| | |
|---|---|
| **Curves** | 165,000, balanced at 15,000 per class |
| **Sampling** | real TESS two-minute windows, one sector each; median 16,182 points over 25 d |
| **Labels** | period, class, amplitude, and the recipe each curve was drawn with |
| **Splits** | 131,816 / 16,456 / 16,728 (train / val / test), disjoint by source star |
| **Size** | 18.8 GB |

## Classes

| Code | Class | Median period | 5–95% range |
|---|---|--:|--:|
| `Cepheids` | Cepheids | 5.2 d | 1.8–16.5 d |
| `RRab` | RR Lyrae, fundamental | 0.56 d | 0.38–0.79 d |
| `RRcd` | RR Lyrae, overtone and double-mode | 0.32 d | 0.24–0.42 d |
| `HADS` | high-amplitude δ Scuti | 0.11 d | 0.07–0.21 d |
| `DSCT` | δ Scuti | 0.048 d | 0.021–0.12 d |
| `EA` | Algol-type eclipsing | 2.3 d | 0.74–9.7 d |
| `EB` | β Lyrae-type eclipsing | 0.76 d | 0.30–3.9 d |
| `EW` | W UMa-type eclipsing | 0.34 d | 0.22–0.69 d |
| `ROT` | rotational | 5.4 d | 0.62–21.6 d |
| `GCAS` | γ Cas | 3.2 d | 0.05–20.9 d |
| `YSO` | young stellar object | 5.8 d | 0.87–21.4 d |

The classes and the real stars behind them come from Table 5 of [Gao et al. (2025)](https://ui.adsabs.harvard.edu/abs/2025ApJS..276...57G). The set is balanced, while the real sky is dominated by rotators and γ Cas stars, so reweight by class if you want to match the survey's mix.

## Getting started

```bash
git clone https://github.com/AshishMahabal/TESSSyn.git && cd TESSSyn
pip install numpy pandas pyarrow h5py
```

Download the [data record](https://doi.org/10.22002/d4wng-41b08) into one folder, then:

```python
from tesssyn import SynthSet

ds = SynthSet("/path/to/TESSSyn-data")    # or set $TESS_FP_OUTPUT_ROOT

lc = ds[12345]
lc.time, lc.mag, lc.sigma                 # BTJD, magnitude, per-point uncertainty
lc.P, lc.cls, lc.split                    # 10.78, 'Cepheids', 'train'

ds.table                                  # one row of labels per curve (pandas)
rows = ds.select(cls=["EA", "EB", "EW"], split="test")
for lc in ds.iter(rows):
    phase = (lc.time / lc.P) % 1.0
```

<details>
<summary>With a PyTorch <code>DataLoader</code></summary>

A `SynthSet` opens its files separately in each worker, so it can be used with `num_workers > 0`.

```python
import torch

class Curves(torch.utils.data.Dataset):
    def __init__(self, ds, rows): self.ds, self.rows = ds, rows
    def __len__(self): return len(self.rows)
    def __getitem__(self, k):
        lc = self.ds[self.rows[k]]
        return lc.time, lc.mag, lc.sigma, lc.P

train = ds.select(split="train")
loader = torch.utils.data.DataLoader(Curves(ds, train), batch_size=64, num_workers=8,
                                     collate_fn=lambda b: b)   # curves differ in length
```

</details>

<details>
<summary>Without the reader, in plain <code>h5py</code></summary>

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

## Data

| File | Size | Contents |
|---|--:|---|
| `synth_v6.h5` | 10.0 GB | magnitudes and per-curve labels |
| `donors.h5` | 8.7 GB | the 69,295 real observing windows (times and errors) |
| `synth_v6_summary.parquet` | 16 MB | the label table alone, for filtering |
| `templates.h5`, `char_table.global_v6.parquet` and five smaller inputs | 158 MB | used only to generate new curves |
| `calibration_report_global_v6.parquet` | < 1 MB | real-data targets for the acceptance test |

Reading curves needs only the first two files. A curve stores its magnitudes and the row of its observing window in `donors.h5`, so times and errors are kept once per window instead of once per curve:

```
synth_v6.h5                                   donors.h5
mag[ offsets[i] : offsets[i+1] ]   ← curve i  time_offset[ offsets[r] : offsets[r+1] ] + t0[r]
P[i], cls[i], split[i], ...                   magerr     [ offsets[r] : offsets[r+1] ]
donor_sample_row[i] = r  ─────────────────▶   sigma_excess[r]
```

The noise in `mag` was drawn with variance `magerr² + sigma_excess²`, which is what the reader returns as `lc.sigma`. [docs/DATA_FILES.md](docs/DATA_FILES.md) lists every file with its checksum.

<details>
<summary>Per-curve columns</summary>

| Column | Meaning |
|---|---|
| `P` | period (d) |
| `cls`, `split` | class; `train`, `val` or `test` |
| `amplitude` | amplitude $A$ (mag) |
| `n_points`, `baseline` | window length in points and in days |
| `is_partial` | window covers fewer than 1.5 cycles (3.8% of curves); `select(complete=True)` drops these |
| `snr` | $\tfrac12 A$ over the median white noise |
| `route` | periodicity type of the source star: `clean`, `quasi`, `complex` or `partial` |
| `theta_synth` | fold quality $\bar\theta$ at `P` (0 is a perfect fold, 1 is no signal) |
| `p_ratio`, `recovered` | blind-search period over `P`, and whether it is `P` or a simple harmonic |
| `template_index`, `donor_sample_row` | source shape in `templates.h5`, observing window in `donors.h5` |
| `asym_s`, `het_mult`, `outlier_frac` | per-curve draws of the rise/fall warp, strength multiplier and outlier rate |
| `job` | draw index, which with the seed regenerates the curve |

</details>

## How a curve is made

A curve starts as a real template on a real window. Each effect is then added in turn at the strength calibrated for its class. `examples/anatomy.py` redraws any curve one step at a time.

<p align="center">
  <img src="docs/figures/anatomy_DSCT.png" width="100%" alt="A delta Scuti curve built up step by step">
</p>
<p align="center"><sub>A δ Scuti curve, the one class that uses every effect: full window, first three cycles, and the fold at the true period.</sub></p>

```bash
python examples/anatomy.py --cls EA,ROT        # figures go to examples/figures/
```

[`examples/anatomy.ipynb`](examples/anatomy.ipynb) shows the same for all eleven classes.

<details>
<summary>Which effects each class uses</summary>

| Effect | Setting | Classes |
|---|---|---|
| rise/fall warp κ | `asym_med` | all |
| phase wander δ | `phase_drift` | all except EW, RRcd |
| amplitude envelope η | `drift_amp` | Cepheids, HADS, DSCT, ROT, GCAS, YSO |
| extra pulsation modes β | `beat_scale`, `two_freq` | DSCT |
| correlated noise ρ, τ | `red_frac`, `red_tau_frac` | all except EB, RRab |
| white noise | the window's own errors | all |
| outliers | per-curve rate | all |
| per-curve spread of η, ρ, δ | `knob_het` | all except Cepheids, ROT |

The settings are in `char_table.global_v6.parquet`.

</details>

## Generating new curves

New sets can be drawn from the data record at any size. This needs the pinned environment below, and optionally a GPU with `nvcc`.

```bash
export TESS_FP_OUTPUT_ROOT=/path/to/TESSSyn-data
scripts/generate.sh 2000                  # 2,000 per class → synth_n2000.h5
CLASSES=EW,EA scripts/generate.sh 5000    # selected classes
GPU=0 scripts/generate.sh 2000            # CPU only
```

```python
ds = SynthSet(product="synth_n2000")
```

`scripts/generate.sh 15000` gives the released set. The script ends with an acceptance test against real TESS; its thresholds were set on the full set, so below about 4,000 curves per class a `FAIL` line can be sampling noise.

```bash
conda create -n tesssyn python=3.9 && conda activate tesssyn
pip install numpy==1.26.4 scipy==1.13.1 pandas==2.3.3 h5py==3.14.0 \
            scikit-learn==1.6.1 matplotlib==3.9.2 pyarrow==21.0.0 torch==2.5.1
```

<details>
<summary>Running the full pipeline from TESS photometry</summary>

```bash
TESS_FP_BANK=/path/to/tess_combined.h5 CORES=60 scripts/run_pipeline.sh
```

This takes about two hours with 60 workers and a GPU.

```mermaid
flowchart LR
    B[("tess_combined.h5<br/>69,295 real light curves")] --> S0["S0b clean"] --> S1["S1 refine periods"]
    S1 --> H["S4a hold out 10%"] --> S3["S3 templates"]
    H --> D["S4b donor windows"]
    S3 --> S2["S2 class priors"] --> C["S5a calibrate"]
    D --> C --> R["S5b paint"] --> V["acceptance test"]
```

| Variable | Default | |
|---|---|---|
| `TESS_FP_BANK` | `data/tess_combined.h5` | input light curves |
| `TESS_FP_OUTPUT_ROOT` | `final_pipeline/outputs` | output folder |
| `CORES` | `60` | worker processes |
| `GPU` | `1` | `0` runs everything on the CPU |
| `FROM` | `s0b` | resume at `s0b s1 holdout s3 donors s2 cal resynth verify extras` |
| `PY` | `python` | interpreter |

The input file holds one sector per star: the earliest two-minute SPOC PDCSAP light curve at [MAST](https://archive.stsci.edu/missions-and-data/tess) for each target in Gao et al. (2025), Table 5. Its layout:

```
lightcurves/<sample_id>/{time, mag, magerr, flux, fluxerr}
metadata/ground_truth/{sample_id, tic_id, table5_type, period, sector, num_valid_points}
```

[`data/table5_missing_from_bank.csv`](data/table5_missing_from_bank.csv) lists the catalogue targets without usable two-minute data. The GPU kernel is compiled with `nvcc` on first use (`$NVCC` if it is not on `PATH`). Each stage can also be run alone, e.g. `python -m final_pipeline.stages.s3_templates --help`.

</details>

## Repository

```
tesssyn.py          reader for the released set
examples/           curve anatomy script and notebook
final_pipeline/     the generator: stages/, paint.py, calibrate.py, pdm.py, gpu_pdm.*
scripts/            generate.sh, run_pipeline.sh
docs/               notes on each stage
```

## Citation

The paper:

```bibtex
@misc{lohia2026tesssyn,
  author        = {Lohia, Tejas and Mahabal, Ashish},
  title         = {Synthetic Training Sets No Easier Than the Survey:
                   Difficulty-Calibrated {TESS} Light Curves for Machine Learning},
  year          = {2026},
  eprint        = {2612.04431},
  archivePrefix = {arXiv},
  primaryClass  = {astro-ph.IM},
  doi           = {10.48550/arXiv.2612.04431},
  url           = {https://arxiv.org/abs/2612.04431}
}
```

The data:

```bibtex
@misc{lohia2026tesssyndata,
  author    = {Lohia, Tejas and Mahabal, Ashish},
  title     = {{TESSSyn}: Difficulty-Calibrated Synthetic {TESS} Light Curves (synth\_v6)},
  year      = {2026},
  publisher = {CaltechDATA},
  doi       = {10.22002/d4wng-41b08},
  url       = {https://doi.org/10.22002/d4wng-41b08}
}
```

A `CITATION.cff` is included, so GitHub's "Cite this repository" gives the paper reference.

Please also cite TESS (Ricker et al. 2015), the SPOC pipeline (Jenkins et al. 2016) and the source catalogue (Gao et al. 2025).

## Versions

| Code | Data record | Notes |
|---|---|---|
| `v1.0.1` | 1.0.0 ([10.22002/z5z2c-3rx02](https://doi.org/10.22002/z5z2c-3rx02)) | links the arXiv paper and the CaltechDATA record; code unchanged |
| `v1.0.0` | 1.0.0 ([10.22002/z5z2c-3rx02](https://doi.org/10.22002/z5z2c-3rx02)) | first release (`synth_v6`) |

[10.22002/d4wng-41b08](https://doi.org/10.22002/d4wng-41b08) always resolves to the newest version of the data record; the DOIs in the table are fixed to one version. Check out the tag that matches the data you downloaded:

```bash
git clone --branch v1.0.1 https://github.com/AshishMahabal/TESSSyn.git
```

Changes are listed in [CHANGELOG.md](CHANGELOG.md).

## License

The code is released under the [Apache License 2.0](LICENSE). The [data record](https://doi.org/10.22002/d4wng-41b08) is released under [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/).
