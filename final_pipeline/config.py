"""Frozen constants and artifact locations for the TESS final pipeline.

Every stage imports its paths from here rather than hardcoding one, so the
pipeline can be pointed at a different bank without editing stage code.
"""
from __future__ import annotations

import os
from pathlib import Path

# ── roots ───────────────────────────────────────────────────────────────────
PIPELINE_ROOT: Path = Path(__file__).resolve().parent
OUTPUT_ROOT: Path = Path(os.environ.get("TESS_FP_OUTPUT_ROOT",
                                        PIPELINE_ROOT / "outputs"))

BANK_H5: Path = Path(os.environ.get(
    "TESS_FP_BANK", PIPELINE_ROOT.parent / "data" / "tess_combined.h5"))

LC_GROUP: str = "lightcurves"
GT_GROUP: str = "metadata/ground_truth"

# ── S0 hygiene, steps 1-2 (see notes/ and ztf_procedure.tex sec. Hygiene) ────
# Pointwise validity: identical predicate to the frozen
# `tess_repro.datasets.period_refine.clean_lc_tess`.
MAGERR_MAX: float = 0.5      # retain a point iff 0 < sigma < 0.5 mag
MIN_POINTS: int = 50         # fewer surviving points -> object is not folded
MAX_POINTS: int = 5000       # S1 subsample cap; applied downstream of hygiene

# ── artifacts ───────────────────────────────────────────────────────────────
S0_TABLE: Path = OUTPUT_ROOT / "s0_hygiene.parquet"
S0_DROPS: Path = OUTPUT_ROOT / "s0_hygiene_drops.parquet"
S0_SUMMARY: Path = OUTPUT_ROOT / "s0_hygiene_summary.json"

# Hygiene steps 3-6 (outlier policy, time reduction, fold gate).
HYG_TABLE: Path = OUTPUT_ROOT / "hygiene.parquet"
HYG_REJECTS: Path = OUTPUT_ROOT / "hygiene_rejects.parquet"
HYG_SUMMARY: Path = OUTPUT_ROOT / "hygiene_summary.json"
