# Changelog

## v1.0.1 (2026-12-07)

Documentation and citation metadata only; the generator and reader are unchanged. Still matches version 1.0.0
of the CaltechDATA data record (`synth_v6`).

- The paper is now cited as arXiv:2612.04431 (README, `CITATION.cff`).
- The data record is linked by its DOI, 10.22002/d4wng-41b08 (README, `CITATION.cff`, `docs/DATA_FILES.md`).
- README: citation for the data record, a code-to-data version table, and the data license (CC0 1.0).
- `__version__` is 1.0.1 in `final_pipeline` and `tesssyn`.

## v1.0.0 (2026-11-24)

First tagged release. It matches version 1.0.0 of the CaltechDATA data record (product `synth_v6`,
calibration tag `global_v6`), the version described in the paper (doi:10.5281/zenodo.23195170).

- `final_pipeline/`: the full generator, S0b hygiene -> S1 refine -> S2 characterise -> S3 templates ->
  S4 donors -> S5 calibrate and paint.
- `scripts/generate.sh N [name]`: paints N curves per class from the data record and runs the acceptance
  test; `scripts/generate.sh 15000 rebuild` rebuilds `synth_v6.h5` byte for byte.
- `scripts/run_pipeline.sh`: reruns the whole chain from the real TESS light curves.
- `tesssyn.py`: reader for the released set.
