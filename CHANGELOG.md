# Changelog

## v1.0.0 (2026-11-24)

First tagged release. It matches version 1.0.0 of the CaltechDATA data record (product `synth_v6`,
calibration tag `global_v6`), the version described in the paper (doi:10.5281/zenodo.23195170).

- `final_pipeline/`: the full generator, S0b hygiene -> S1 refine -> S2 characterise -> S3 templates ->
  S4 donors -> S5 calibrate and paint.
- `scripts/generate.sh N [name]`: paints N curves per class from the data record and runs the acceptance
  test; `scripts/generate.sh 15000 rebuild` rebuilds `synth_v6.h5` byte for byte.
- `scripts/run_pipeline.sh`: reruns the whole chain from the real TESS light curves.
- `tesssyn.py`: reader for the released set.
