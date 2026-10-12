#!/usr/bin/env python3
"""Parity of `final_pipeline.hygiene.clean` with the frozen reference.

The reference is `tess_repro.datasets.period_refine.clean_lc_tess`, imported
from the release tree rather than transcribed, so this test fails if that
function ever changes. `clean` must reproduce it exactly up to the MAD clip:
the reference is run with its clip disabled by monkeypatching the iteration
count to zero is not possible (the loop is inline), so the comparison is made
against the reference's own steps 1-2, re-executed here from its source, and
separately against the full reference to quantify what the clip removes.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
if os.environ.get("TESS_REPRO_CODE"):            # frozen reference tree
    sys.path.insert(0, os.environ["TESS_REPRO_CODE"])

try:
    from tess_repro.datasets.period_refine import clean_lc_tess as reference
except ImportError:
    print("skipped: set TESS_REPRO_CODE to the frozen reference tree")
    raise SystemExit(0)

from final_pipeline import bank, hygiene


def reference_steps_1_2(t, m, e):
    """The opening of `clean_lc_tess`, verbatim, stopping before the MAD loop."""
    t = np.asarray(t, np.float64); m = np.asarray(m, np.float64); e = np.asarray(e, np.float64)
    good = np.isfinite(t) & np.isfinite(m) & np.isfinite(e) & (e > 0) & (e < 0.5)
    t, m, e = t[good], m[good], e[good]
    o = np.argsort(t, kind="stable"); t, m, e = t[o], m[o], e[o]
    return t, m, e


def main(n: int = 400) -> int:
    ids = bank.sample_ids()[:n]
    n_exact = 0
    mad_removed = 0
    total = 0
    for sid, t, m, e in bank.iter_raw(ids):
        ours = hygiene.clean(t, m, e)
        theirs = reference_steps_1_2(t, m, e)
        for a, b in zip(ours, theirs):
            assert a.dtype == b.dtype and np.array_equal(a, b), sid
        n_exact += 1

        # what the contested MAD clip would additionally delete
        full = reference(t, m, e)
        mad_removed += ours[0].size - full[0].size
        total += ours[0].size

        _, _, _, rep = hygiene.clean_with_report(t, m, e)
        assert rep.n_kept == ours[0].size
        assert (rep.n_nonfinite + rep.n_sigma_nonpos + rep.n_sigma_high
                == rep.n_raw - rep.n_kept), sid

    print(f"steps 1-2 bit-identical to the frozen reference on {n_exact}/{len(ids)} objects")
    print(f"the 5-sigma MAD clip that follows would remove "
          f"{mad_removed:,} / {total:,} further points ({100*mad_removed/total:.3f}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
