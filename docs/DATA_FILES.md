# Data files

The [data record](https://doi.org/10.22002/d4wng-41b08) holds eleven data files (18.8 GB), plus its own
`README.md`, `provenance.md` and `MANIFEST.tsv`. Put the data files together in one folder and point
`$TESS_FP_OUTPUT_ROOT` at it. With these files you can read every curve, repaint `synth_v6.h5` byte-identical,
and paint a set of any size with [`scripts/generate.sh`](../scripts/generate.sh).

## The data record

| File | Bytes | MD5 | Contents | Read by |
|---|--:|---|---|---|
| `synth_v6.h5` | 9,964,776,134 | `bf043d03e8f7148a362065a36c29d869` | the 165,000 curves: magnitudes, labels, splits, provenance | `tesssyn.py` |
| `donors.h5` | 8,670,781,508 | `3be14c0cbdf16f42c1730d5e6bae9421` | the real observing windows: times, formal errors, excess noise; each curve points to its row via `donor_sample_row` | `tesssyn.py`, `s5_resynth`, `verify_synth` |
| `templates.h5` | 120,202,293 | `6abb6ff467a9c2c3bc3a6f7bec53f310` | the real shapes the curves are painted from | `s5_resynth` |
| `s1_refine.parquet` | 17,200,071 | `9331aa45dd6806104f5dc14c3e614ecd` | refined periods of the real cohort | `s5_resynth`, `calibrate`, `verify_synth` |
| `synth_v6_summary.parquet` | 15,472,067 | `63e913584b8b5edb9076ff8a5c27cecc` | per-curve table of `synth_v6.h5`, without the magnitudes | `tesssyn.py`, `verify_synth` |
| `donors_summary.parquet` | 13,899,939 | `d07db81ab8bc11894b9b6793ea6ba6a7` | donor noise levels, for donor matching | `s5_resynth`, `verify_synth` |
| `templates_summary.parquet` | 6,576,269 | `3923b8d4a96d60c848bb856a98f43497` | per-template table, for the template pool | `calibrate.template_pool` |
| `char_priors.npz` | 501,358 | `5f2135ff2cb8f6d5d8a6d6d1ec78b886` | per-class priors | `s5_resynth` |
| `holdout.parquet` | 142,480 | `1e8acaeb8d61145723087da7deffb332` | the held-out real stars the generator never paints from | `calibrate` |
| `char_table.global_v6.parquet` | 23,504 | `9f46974d84aa6ad1879dd04f1b68ab8e` | the calibrated generator settings | `s5_resynth`, `verify_synth` (as `char_table.parquet`) |
| `calibration_report_global_v6.parquet` | 17,877 | `16083e9b29875acfc81138dfb4dc76bb` | the real-data targets of the seven acceptance checks | `verify_synth` |

`generate.sh` copies `char_table.global_v6.parquet` to `char_table.parquet` on first use.

## Other files the pipeline writes

`scripts/run_pipeline.sh` writes these as well. They are not in the data record, because nothing above needs
them; a full run from raw photometry rebuilds them.

| Stage | Module | Writes, besides the record files |
|---|---|---|
| S0b cleaning | `final_pipeline.stages.s0b_hygiene_full` | `hygiene.parquet`, `hygiene_rejects.parquet`, `hygiene_summary.json` |
| S1 period refinement | `final_pipeline.stages.s1_refine` | `s1_refine_summary.json` |
| S4a hold-out | `final_pipeline.stages.s4_holdout` | `holdout_summary.json` |
| S3 templates | `final_pipeline.stages.s3_templates` | `templates_summary.json` |
| S4b donors | `final_pipeline.stages.s4_donors` | `donors_summary.json` |
| S2 class priors | `final_pipeline.stages.s2_characterize` | `char_table.parquet`, `char_summary.json` |
| S5a calibration | `final_pipeline.stages.s5_calibrate --tag global_v6` | `calibration_grid_global_v6.parquet`, `calibration_summary_global_v6.json` |
| S5b resynthesis | `final_pipeline.stages.s5_resynth --per-class 15000` | `resynth_v6.log` |
| acceptance test | `final_pipeline.bench.verify_synth` | `verify_v6.log` |
| uniform control | `s5_resynth --per-class 4000 --donor-match uniform`, then `verify_synth` | `synth_uniform_v6.h5`, `synth_uniform_v6_summary.parquet`, `verify_uniform_v6.log` |
| paper numbers | `final_pipeline.bench.design_numbers`, `final_pipeline.bench.limitation_numbers` | `design_numbers_global_v6.json`, `limitation_numbers_synth_v6.json` |

The paper's tables and figures (`paper/refresh.sh global_v6 synth_v6`) also read the transfer-test, benchmark and
log files these stages and `final_pipeline/bench/` write, so they need a full run, not the data record.
