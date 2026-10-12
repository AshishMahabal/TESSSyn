#!/usr/bin/env python3
"""Do S2's amplitude and S3's template normalisation speak the same units?

S5 paints `mag = m0 + 0.5 * A * shape` (`generators.paint`), where `A` is drawn
from S2's A|P relation and `shape` is S3's template divided by its own
half-amplitude.  The two amplitudes must therefore be the SAME statistic.  If
they are not, every synthetic object of a class is scaled by the ratio between
them -- silently, because both stages are individually correct.

The spec is self-consistent: it fits A|P on `Q95 - Q5` of the light curve and
normalises the template by `Q97.5 - Q2.5` of the template, two fixed-percentile
ranges that agree for a broad fold.  This pipeline changed one side of that:
S2's A|P is fitted on the multiscale amplitude, because fixed percentiles
understate a low-duty-cycle eclipser by 1.51x (S2_CHARACTERIZE.md).  Changing
one side without the other would leave EA synthetics too deep by exactly that
factor.

The audit is a ratio, and it needs no simulation to be exact.  Painting with a
shape normalised by `A_X` and a drawn amplitude that means `A_multiscale`
produces a curve whose multiscale amplitude is inflated by

    inflation = A_range(T) / A_X

with `A_range` the template's true peak-to-peak, which on a noiseless 200-point
template is what the multiscale estimator converges to.  Reported per class for
both candidate normalisers.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from final_pipeline.config import OUTPUT_ROOT                     # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--templates", type=Path,
                    default=OUTPUT_ROOT / "templates_summary.parquet")
    ap.add_argument("--s1", type=Path, default=OUTPUT_ROOT / "s1_refine.parquet")
    a = ap.parse_args(argv)

    tm = pd.read_parquet(a.templates)
    s1 = pd.read_parquet(a.s1, columns=["sample_id", "amplitude",
                                        "amplitude_q95q5"])
    d = tm.merge(s1, on="sample_id", how="left", suffixes=("_tmpl", "_obs"))
    d = d[d.qc_pass & (d.amplitude_tmpl > 0) & (d.amp_range > 0)]

    d["infl_percentile"] = d.amp_range / d.amplitude_tmpl      # spec normaliser
    d["infl_range"] = d.amp_range / d.amp_range                # consistent one
    # Does the template's own range track the light curve's multiscale amplitude?
    d["range_vs_obs_multiscale"] = d.amp_range / d.amplitude_obs
    d["pct_vs_obs_q95q5"] = d.amplitude_tmpl / d.amplitude_q95q5

    g = d.groupby("cls").agg(
        n=("amp_range", "size"),
        infl_spec=("infl_percentile", "median"),
        infl_spec_p90=("infl_percentile", lambda v: v.quantile(0.90)),
        range_vs_obs=("range_vs_obs_multiscale", "median"),
        pct_vs_obs=("pct_vs_obs_q95q5", "median"),
    ).sort_values("infl_spec", ascending=False)

    print("### If the template is normalised by the spec's Q97.5-Q2.5 while S2's")
    print("### A|P is fitted on the multiscale amplitude, synthetic objects of")
    print("### each class come out this many times too deep:\n")
    print(g.to_string(float_format=lambda v: f"{v:8.3f}"))
    print("\n  infl_spec       the inflation factor (1.000 = the units agree)")
    print("  range_vs_obs    template peak-to-peak / observed multiscale amplitude")
    print("                  -- should be ~1 if peak-to-peak is the right proxy")
    print("  pct_vs_obs      template Q97.5-Q2.5 / observed Q95-Q5")
    print("                  -- should be ~1, and is the spec's own consistency")

    worst = g.infl_spec.max()
    print(f"\n  worst class inflation under the mismatched pair: {worst:.3f}x "
          f"({g.infl_spec.idxmax()})")
    print(f"  cohort median: {d.infl_percentile.median():.3f}x")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
