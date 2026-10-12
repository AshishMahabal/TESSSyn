#!/usr/bin/env python3
"""S4a — reserve 10% of in-scope sources per class, before any generation.

Writes `outputs/holdout.parquet` (sample_id, cls, P_refined, periodicity_type,
foldable) and `outputs/holdout_summary.json`.  Both the template pool (S3) and
the donor pool (S4b) must subtract this list.

Run:
  python -m final_pipeline.stages.s4_holdout
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from final_pipeline import holdout                             # noqa: E402
from final_pipeline.config import OUTPUT_ROOT                  # noqa: E402

S1_TABLE = OUTPUT_ROOT / "s1_refine.parquet"
OUT = OUTPUT_ROOT / "holdout.parquet"
SUMMARY = OUTPUT_ROOT / "holdout_summary.json"
COLS = ["sample_id", "cls", "P_refined", "periodicity_type", "foldable"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", type=Path, default=S1_TABLE)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--summary", type=Path, default=SUMMARY)
    ap.add_argument("--frac", type=float, default=holdout.HOLDOUT_FRAC)
    ap.add_argument("--seed", type=int, default=holdout.SEED)
    a = ap.parse_args(argv)

    df = pd.read_parquet(a.parquet)
    hold = holdout.draw(df, a.frac, a.seed)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    hold[COLS].to_parquet(a.out, index=False)

    pool = df[holdout.pool(df)]
    per_class = {c: {"pool": int((pool.cls == c).sum()),
                     "held": int((hold.cls == c).sum())}
                 for c in sorted(pool.cls.unique())}
    summary = {"frac": a.frac, "seed": a.seed, "p_cap": holdout.P_CAP,
               "dropped_classes": list(holdout.DROP_CLASS),
               "n_pool": int(len(pool)), "n_held": int(len(hold)),
               "min_class_held": int(hold.cls.value_counts().min()),
               "per_class": per_class}
    a.summary.write_text(json.dumps(summary, indent=2))

    print(f"=== source hold-out ({a.frac:.0%}/class, seed {a.seed}) ===")
    print(f"  {'class':10s} {'pool':>7s} {'held':>6s}")
    for c, v in per_class.items():
        print(f"  {c:10s} {v['pool']:>7d} {v['held']:>6d}")
    print(f"  {'total':10s} {len(pool):>7d} {len(hold):>6d}")
    print(f"\n-> {a.out}\n-> {a.summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
