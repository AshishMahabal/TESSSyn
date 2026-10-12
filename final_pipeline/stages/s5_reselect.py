"""Re-run the S5 selection over a grid that has already been simulated.

The expensive half of the calibration is the grid -- 800 painted curves per
cell, each with a resolved period search -- and it is saved in full.  The
selection rule is a few lines applied to the medians.  So a change to the rule
does not need a re-run: re-read the grid, re-apply `choose`, rewrite the report
and the char table.

Use it whenever the selection changes but the mechanisms do not.  If `paint.py`,
the knob grids, or the targets change, this is the wrong tool -- rerun
`s5_calibrate`.

    python -m final_pipeline.stages.s5_reselect --tag global_tau --write-char
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from final_pipeline.config import OUTPUT_ROOT
from final_pipeline import char
from final_pipeline.stages.s5_calibrate import (UNDER_MARGIN, UNDER_TOL,
                                                choose, real_theta_spread)

CHAR = OUTPUT_ROOT / "char_table.parquet"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="global_tau")
    ap.add_argument("--out-tag", default=None,
                    help="tag to write under (default: <tag>_reselect)")
    ap.add_argument("--write-char", action="store_true")
    ap.add_argument("--margin", type=float, default=UNDER_MARGIN,
                    help="require the medians this far ABOVE their floors, so "
                         "the margin exceeds the measurement's own noise")
    a = ap.parse_args(argv)
    suf = f"_{a.tag}" if a.tag else ""
    out = f"_{a.out_tag}" if a.out_tag else f"{suf}_reselect"

    G = pd.read_parquet(OUTPUT_ROOT / f"calibration_grid{suf}.parquet")
    R0 = pd.read_parquet(OUTPUT_ROOT / f"calibration_report{suf}.parquet")
    s1 = pd.read_parquet(OUTPUT_ROOT / "s1_refine.parquet")
    iqr_real = real_theta_spread(s1, list(R0.cls))

    reps = []
    for _, r0 in R0.iterrows():
        c = r0.cls
        g = G[G.cls == c]
        if not len(g):
            continue
        pick, target, bound, loss = choose(
            g, float(r0.theta_real), float(r0.scatter_real),
            float(r0.rec_real), r0.protocol, iqr_real.get(c),
            margin=a.margin)
        reps.append(dict(
            cls=c, protocol=r0.protocol, n_cal=int(r0.n_cal),
            theta_real=float(r0.theta_real), theta_synth=float(pick.theta),
            theta_ratio=float(pick.theta / r0.theta_real),
            scatter_real=float(r0.scatter_real),
            scatter_synth=float(pick.scatter),
            scatter_ratio=float(pick.scatter / r0.scatter_real),
            rec_real=float(r0.rec_real), rec_synth=float(pick.rec),
            eta=float(pick.eta), red=float(pick.red), drift=float(pick.drift),
            beat=float(pick.beat), tau=float(pick.tau),
            het=float(pick.het) if "het" in pick else 0.0,
            theta_iqr_synth=float(pick.theta_iqr) if "theta_iqr" in pick
            else float("nan"),
            theta_iqr_ratio=(float(pick.theta_iqr) / iqr_real[c])
            if ("theta_iqr" in pick and iqr_real.get(c)) else float("nan"),
            n_cells=int(len(g)),
            label_drift=float(pick.label_drift), target_theta=float(target),
            bound=bound, loss=loss,
            was_theta_ratio=float(r0.theta_ratio),
            was_scatter_ratio=float(r0.scatter_ratio),
            was_bound=r0.bound))
    R = pd.DataFrame(reps)

    pd.set_option("display.width", 260, "display.max_columns", 40)
    print("=== reselection ===")
    print(R[["cls", "eta", "red", "drift", "beat", "tau", "het", "theta_ratio",
             "was_theta_ratio", "scatter_ratio", "was_scatter_ratio",
             "theta_iqr_ratio", "rec_real", "rec_synth", "bound"]].to_string(
                 index=False, float_format=lambda v: f"{v:8.3f}"))
    moved = R[(R.theta_ratio != R.was_theta_ratio)
              | (R.scatter_ratio != R.was_scatter_ratio)]
    print(f"\n{len(moved)} of {len(R)} classes moved")
    print(f"min theta ratio   {R.theta_ratio.min():.3f}  "
          f"(was {R.was_theta_ratio.min():.3f})")
    print(f"min scatter ratio {R.scatter_ratio.min():.3f}  "
          f"(was {R.was_scatter_ratio.min():.3f})")
    print(f"classes with BOTH ratios >= 1.00: "
          f"{int(((R.theta_ratio >= 1.0) & (R.scatter_ratio >= 1.0)).sum())}"
          f" of {len(R)}   (was "
          f"{int(((R.was_theta_ratio >= 1.0) & (R.was_scatter_ratio >= 1.0)).sum())})")

    R.to_parquet(OUTPUT_ROOT / f"calibration_report{out}.parquet", index=False)
    summary = {
        "source_grid": f"calibration_grid{suf}.parquet",
        "rule": "floors at 1.00x; UNDER_TOL is reporting only",
        "median_theta_ratio": float(R.theta_ratio.median()),
        "median_scatter_ratio": float(R.scatter_ratio.median()),
        "min_theta_ratio": float(R.theta_ratio.min()),
        "min_scatter_ratio": float(R.scatter_ratio.min()),
        "classes_on_target": int((R.bound == "on target").sum()),
        "classes_at_or_above_theta_floor":
            int((R.theta_ratio >= 1.0 - UNDER_TOL).sum()),
        "classes_both_floors_met":
            int(((R.theta_ratio >= 1.0) & (R.scatter_ratio >= 1.0)).sum()),
        "bounds": R.bound.value_counts().to_dict(),
    }
    (OUTPUT_ROOT / f"calibration_summary{out}.json").write_text(
        json.dumps(summary, indent=2))
    print("\n" + json.dumps(summary, indent=2))

    if a.write_char:
        ct = pd.read_parquet(CHAR)
        for col, src in (("drift_amp", R.eta), ("red_frac", R.red),
                         ("phase_drift", R.drift), ("beat_scale", R.beat),
                         ("red_tau_frac", R.tau), ("knob_het", R.het)):
            ct[col] = ct.cls.map(dict(zip(R.cls, src))).astype(float)
        from final_pipeline.calibrate import amod_kind_for
        ct["amod_kind"] = ct.cls.map(amod_kind_for)
        ct.to_parquet(CHAR, index=False)
        print(f"\n-> wrote the five paint knobs into {CHAR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
