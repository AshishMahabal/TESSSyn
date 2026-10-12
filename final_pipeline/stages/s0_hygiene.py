#!/usr/bin/env python3
"""S0 hygiene, steps 1-2, over the whole TESS cohort.

    1. retain a point iff t, m and sigma are finite and 0 < sigma < 0.5 mag
    2. sort the survivors by time

Emitted artifacts
-----------------
`s0_hygiene.parquet`
    one row per object: raw and surviving epoch counts, the rejection broken
    down by cause, whether the raw series needed sorting, duplicate
    timestamps, and the post-hygiene time span.
`s0_hygiene_drops.parquet`
    the raw-array position of every rejected epoch. The cut removes a few
    thousand points out of 1.09e9, so the exact set is cheap to store and a
    rewritten 17 GB photometry bank is not; downstream stages reapply the mask
    on read via `hygiene.clean`.
`s0_hygiene_summary.json`
    cohort totals, and the per-class table.

The work is I/O- and decompression-bound, not compute-bound: three lzf-chunked
arrays per object, ~16k points each. Objects are handed to a process pool in
contiguous blocks so each worker walks the file roughly in storage order, and
each worker opens its own handle (h5py handles do not survive `fork`).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import List, Sequence

import numpy as np
import pandas as pd

if __package__ in (None, ""):                          # allow direct execution
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "final_pipeline.stages"

from .. import bank, hygiene
from ..config import (BANK_H5, MIN_POINTS, S0_DROPS, S0_SUMMARY, S0_TABLE,
                      OUTPUT_ROOT)

_FIELDS = ("n_raw", "n_nonfinite", "n_sigma_nonpos", "n_sigma_high", "n_kept",
           "n_out_of_order", "n_dup_time", "t_first", "t_last", "baseline")


def _run_block(args):
    """Worker: hygiene one contiguous block of sample_ids."""
    ids, path = args
    rows: List[tuple] = []
    drop_sid: List[str] = []
    drop_idx: List[np.ndarray] = []
    for sid, t, m, e in bank.iter_raw(ids, path):
        _, _, _, rep = hygiene.clean_with_report(t, m, e)
        rows.append((sid,) + tuple(rep))
        if rep.n_raw != rep.n_kept:
            idx = hygiene.dropped_indices(t, m, e)
            drop_sid.append(sid)
            drop_idx.append(idx)
    return rows, drop_sid, drop_idx


def _blocks(ids: Sequence[str], size: int):
    for i in range(0, len(ids), size):
        yield list(ids[i:i + size])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--bank", type=Path, default=BANK_H5)
    ap.add_argument("--limit", type=int, default=0,
                    help="process only the first N objects (smoke test)")
    ap.add_argument("--n-jobs", type=int, default=min(16, os.cpu_count() or 1))
    ap.add_argument("--block", type=int, default=128,
                    help="objects per task handed to a worker")
    ap.add_argument("--out-dir", type=Path, default=OUTPUT_ROOT)
    args = ap.parse_args(argv)

    t0 = time.time()
    gt = bank.ground_truth(args.bank,
                           columns=["sample_id", "table5_type", "sector",
                                    "num_valid_points"])
    ids = gt["sample_id"].to_numpy()
    if args.limit:
        ids = ids[:args.limit]
        gt = gt.iloc[:args.limit]
    print(f"[{time.time()-t0:6.1f}s] bank {args.bank}")
    print(f"[{time.time()-t0:6.1f}s] {len(ids):,} objects, "
          f"{args.n_jobs} workers, block={args.block}")

    tasks = [(b, args.bank) for b in _blocks(ids, args.block)]
    rows: List[tuple] = []
    drops_sid: List[str] = []
    drops_idx: List[np.ndarray] = []
    done = 0
    with ProcessPoolExecutor(max_workers=args.n_jobs) as pool:
        for r, ds, di in pool.map(_run_block, tasks, chunksize=1):
            rows.extend(r)
            drops_sid.extend(ds)
            drops_idx.extend(di)
            done += len(r)
            if done % 5120 < args.block:
                el = time.time() - t0
                rate = done / max(el, 1e-9)
                print(f"[{el:6.1f}s] {done:,}/{len(ids):,} "
                      f"({rate:,.0f} obj/s, eta {(len(ids)-done)/max(rate,1e-9):,.0f}s)",
                      flush=True)

    df = pd.DataFrame(rows, columns=("sample_id",) + _FIELDS)
    df = gt.merge(df, on="sample_id", how="left", validate="one_to_one")
    df["n_dropped"] = df["n_raw"] - df["n_kept"]
    df["foldable_points"] = df["n_kept"] >= MIN_POINTS

    args.out_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(S0_TABLE if args.out_dir == OUTPUT_ROOT
                  else args.out_dir / S0_TABLE.name, index=False)

    drops = pd.DataFrame({
        "sample_id": np.repeat(drops_sid, [a.size for a in drops_idx]),
        "raw_index": (np.concatenate(drops_idx) if drops_idx
                      else np.empty(0, np.int32)),
    })
    drops.to_parquet(args.out_dir / S0_DROPS.name, index=False)

    # ── cohort accounting ───────────────────────────────────────────────────
    tot_raw = int(df.n_raw.sum())
    tot_kept = int(df.n_kept.sum())
    tot_drop = tot_raw - tot_kept
    summary = {
        "bank": str(args.bank),
        "n_objects": int(len(df)),
        "n_raw_points": tot_raw,
        "n_kept_points": tot_kept,
        "n_dropped_points": tot_drop,
        "dropped_fraction": tot_drop / max(tot_raw, 1),
        "by_cause": {
            "nonfinite": int(df.n_nonfinite.sum()),
            "sigma_nonpositive": int(df.n_sigma_nonpos.sum()),
            "sigma_ge_0.5": int(df.n_sigma_high.sum()),
        },
        "n_objects_touched": int((df.n_dropped > 0).sum()),
        "n_objects_out_of_order": int((df.n_out_of_order > 0).sum()),
        "n_objects_with_dup_times": int((df.n_dup_time > 0).sum()),
        "n_objects_below_min_points": int((~df.foldable_points).sum()),
        "min_kept_points": int(df.n_kept.min()),
        "elapsed_s": round(time.time() - t0, 1),
    }
    per_class = (df.groupby("table5_type")
                   .agg(n=("sample_id", "size"),
                        raw=("n_raw", "sum"),
                        dropped=("n_dropped", "sum"),
                        touched=("n_dropped", lambda s: int((s > 0).sum())))
                   .assign(frac=lambda d: d.dropped / d.raw)
                   .sort_values("frac", ascending=False))
    summary["by_class"] = json.loads(per_class.reset_index().to_json(orient="records"))
    (args.out_dir / S0_SUMMARY.name).write_text(json.dumps(summary, indent=2))

    print(f"\n=== S0 hygiene, steps 1-2 (n={len(df):,}) ===")
    print(f"raw points      {tot_raw:>15,}")
    print(f"kept points     {tot_kept:>15,}")
    print(f"dropped         {tot_drop:>15,}  ({100*tot_drop/max(tot_raw,1):.6f}%)")
    print(f"  non-finite    {summary['by_cause']['nonfinite']:>15,}")
    print(f"  sigma <= 0    {summary['by_cause']['sigma_nonpositive']:>15,}")
    print(f"  sigma >= 0.5  {summary['by_cause']['sigma_ge_0.5']:>15,}")
    print(f"objects touched {summary['n_objects_touched']:>15,}")
    print(f"needed sorting  {summary['n_objects_out_of_order']:>15,}")
    print(f"dup timestamps  {summary['n_objects_with_dup_times']:>15,}")
    print(f"below N>={MIN_POINTS}      {summary['n_objects_below_min_points']:>15,} "
          f"(min kept = {summary['min_kept_points']:,})")
    print("\nper class (by dropped fraction):")
    print(per_class.to_string(float_format=lambda v: f"{v:.3e}"))
    print(f"\nwrote {args.out_dir/S0_TABLE.name}")
    print(f"wrote {args.out_dir/S0_DROPS.name}  ({len(drops):,} rows)")
    print(f"wrote {args.out_dir/S0_SUMMARY.name}")
    print(f"elapsed {time.time()-t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
