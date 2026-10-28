# Data files

Every file the pipeline writes for `synth_v6` (calibration tag `global_v6`), what each one is for, and which ones a
copy of the data record needs for a given use. All files sit in one folder, `$TESS_FP_OUTPUT_ROOT`. Sizes are
decimal (1 GB = 10⁹ bytes).

## Which files you need

Each tier includes the ones above it.

| Tier | Lets you | Files | Size |
|---|---|---|--:|
| **A. Read** | load curves, labels and splits with `tesssyn.py` | `synth_v6.h5`, `synth_v6_summary.parquet`, `donors.h5` | 18.7 GB |
| **B. Repaint** | rebuild `synth_v6.h5` byte-identical and run the seven acceptance checks | `templates.h5`, `templates_summary.parquet`, `char_table.global_v6.parquet`, `char_priors.npz`, `s1_refine.parquet`, `holdout.parquet`, `donors_summary.parquet`, `calibration_report_global_v6.parquet` | +0.17 GB |
| **C. Paper** | rerun `paper/refresh.sh global_v6 synth_v6` without rerunning the pipeline | the files in [Paper inputs](#paper-inputs) | +0.03 GB |
| **D. Controls** | repeat the transfer test and the uniform-donor control | `synth_naive_v6.h5`, `synth_naive_v6_summary.parquet`, `char_table.naive_v6.parquet`, `synth_uniform_v6.h5`, `synth_uniform_v6_summary.parquet` | +12.6 GB |
| **E. Provenance** | audit the cleaning of every real light curve | `hygiene.parquet`, `hygiene_rejects.parquet` | +6 MB |

The full chain from raw photometry needs only the input file `tess_combined.h5` (26.7 GB); see
[Regenerating the set](../README.md#regenerating-the-set).

## Paper inputs

What `paper/make_tables.py` and `paper/make_figures.py` read on top of tiers A and B.

| File | Written by | Read by |
|---|---|---|
| `char_table.parquet` | S2, then S5a `--write-char` | most tables; a byte-identical copy of `char_table.global_v6.parquet` |
| `calibration_grid_global_v6.parquet` | S5a calibration | `calibration_numbers`, `fig_frontier` |
| `calibration_summary_global_v6.json` | S5a calibration | `review_macros` |
| `resynth_v6.log` | S5b resynthesis | `refresh.sh` (wall time), `_pool_size` |
| `verify_v6.log` | `bench.verify_synth` | `tab_verify.tex`, `fig_verify` |
| `verify_uniform_v6.log` | `bench.verify_synth` on `synth_uniform_v6.h5` | `fig_donor` |
| `design_numbers_global_v6.json` | `bench.design_numbers --tag global_v6 --product synth_v6` | `design_macros` |
| `limitation_numbers_synth_v6.json` | `bench.limitation_numbers --product synth_v6` | `limitation_macros` |
| `transfer_test_v6.json` | `bench.transfer_test` | `review_macros` |
| `transfer_calibrated_v6.parquet`, `transfer_naive_v6.parquet` | `bench.transfer_test` | `fig_transfer` |
| `transfer_{calibrated,naive}_on_{calibrated,naive,real}_v6.parquet` (six files) | `bench.transfer_test` | `review_macros`, which writes `tab_transfer.tex` |
| `dip_recovery.parquet`, `dip_recovery_npe.parquet` | `bench.dip_recovery` | `numbers`, `fig_estimators` |
| `amplitude_bench.parquet` | `bench.amplitude_bench` | `fig_estimators` |
| `template_cv_ladder.parquet` | `bench.template_cv_ladder --per-class 120` | `template_numbers`, `fig_templates` |
| `s0_hygiene_summary.json` | `stages.s0_hygiene` | `numbers` |
| `s3_gp_all.log` (22 MB) | S3 templates | `template_numbers` (GP length-scale bound counts) |

`refresh.sh` redraws `frontier verify examples donor transfer buildup`; `fig_estimators` and `fig_templates` are
drawn by `make_figures.py` run with no arguments. `s3_gp_all.log` is the S3 log, which `run_pipeline.sh` writes as
`s3_templates.log`; without it the two GP-bound counts are reported as −1.

## Every file, by stage

Commands are run from the repository root as `python -m <module>`. Stages S0b to the uniform control, and the
paper numbers, are run by `scripts/run_pipeline.sh`; the rows marked *by hand* are not.

| Stage | Module | Writes |
|---|---|---|
| S0 summary (*by hand*) | `final_pipeline.stages.s0_hygiene` | `s0_hygiene_summary.json` |
| S0b cleaning | `final_pipeline.stages.s0b_hygiene_full` | `hygiene.parquet` (4 MB), `hygiene_rejects.parquet` (2 MB), `hygiene_summary.json` |
| S1 period refinement | `final_pipeline.stages.s1_refine` | `s1_refine.parquet` (17 MB), `s1_refine_summary.json` |
| S4a hold-out | `final_pipeline.stages.s4_holdout` | `holdout.parquet`, `holdout_summary.json` |
| S3 templates | `final_pipeline.stages.s3_templates` | `templates.h5` (120 MB), `templates_summary.parquet`, `templates_summary.json` |
| S4b donors | `final_pipeline.stages.s4_donors` | `donors.h5` (8.7 GB), `donors_summary.parquet` (14 MB), `donors_summary.json` |
| S2 class priors | `final_pipeline.stages.s2_characterize` | `char_table.parquet`, `char_priors.npz`, `char_summary.json` |
| S5a calibration | `final_pipeline.stages.s5_calibrate --tag global_v6` | `calibration_grid_global_v6.parquet`, `calibration_report_global_v6.parquet`, `calibration_summary_global_v6.json`; `char_table.parquet` is then copied to `char_table.global_v6.parquet` |
| S5b resynthesis | `final_pipeline.stages.s5_resynth --per-class 15000` | `synth_v6.h5` (10.0 GB), `synth_v6_summary.parquet` (15 MB), `resynth_v6.log` |
| acceptance test | `final_pipeline.bench.verify_synth` | `verify_v6.log` |
| uniform control | `final_pipeline.stages.s5_resynth --per-class 4000 --donor-match uniform`, then `verify_synth` | `synth_uniform_v6.h5` (2.7 GB), `synth_uniform_v6_summary.parquet`, `verify_uniform_v6.log` |
| paper numbers | `final_pipeline.bench.design_numbers`, `final_pipeline.bench.limitation_numbers` | `design_numbers_global_v6.json`, `limitation_numbers_synth_v6.json` |
| naive control (*by hand*) | `final_pipeline.stages.s5_resynth --char char_table.naive_v6.parquet --out synth_naive_v6.h5` | `synth_naive_v6.h5` (9.9 GB), `synth_naive_v6_summary.parquet` |
| transfer test (*by hand*) | `final_pipeline.bench.transfer_test` | `transfer_test_v6.json`, the eight `transfer_*_v6.parquet`, `class_weights_v6.json` |
| benchmarks (*by hand*) | `final_pipeline.bench.dip_recovery`, `.amplitude_bench`, `.template_cv_ladder` | `dip_recovery.parquet`, `dip_recovery_npe.parquet`, `amplitude_bench.parquet`, `template_cv_ladder.parquet` |

`char_table.naive_v6.parquet` is `char_table.global_v6.parquet` with the six calibrated parameters set to zero
(no envelope, wander, red noise, second modes or heterogeneity). It is shipped rather than rebuilt.
