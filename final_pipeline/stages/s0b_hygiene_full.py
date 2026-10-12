#!/usr/bin/env python3
"""The complete hygiene section, steps 1-6, over the TESS cohort.

    1. retain a point iff t, m and sigma are finite and 0 < sigma < 0.5 mag
    2. sort the survivors by time
    3. outlier rejection under the selected policy (default PACE-T; see
       PACE_TESS.md.  `TESS_HYGIENE=v1` restores the frozen 5-sigma MAD clip)
    4. reduce time to the first remaining epoch, t' = t - t1, in float64
    5. objects with fewer than MIN_POINTS survivors are marked not foldable
    6. no window on absolute time and none on the magnitude zero-point

Steps 1-2 alone are `s0_hygiene.py`, which exists separately because it is the
frozen, bit-parity part of the section.  This stage is the whole thing.

Emitted artifacts
-----------------
`hygiene.parquet`
    one row per object: the surviving epoch count, the absolute BTJD origin
    `t1` removed by step 4, the baseline, the fold gate, and the outlier
    policy's own diagnostics (how many cadences were nominated, acquitted and
    convicted; whether a phase model was trusted and how much variance it
    explained).
`hygiene_rejects.parquet`
    the position, in the step-1/2-cleaned array, of every cadence step 3
    removed.  Manifest, not copy: the same argument as `s0_hygiene_drops`, and
    it keeps the decision auditable per cadence.
`hygiene_summary.json`
    cohort totals and the per-class table.

Same parallel shape as `s0_hygiene.py`: contiguous blocks so each worker walks
the file roughly in storage order, one HDF5 handle per process.  Step 3 is
compute-bound rather than I/O-bound (~0.6 s/object under PACE-T against ~0.007 s
for steps 1-2), so `--block` is smaller here and the pool is the bottleneck.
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

from .. import bank, hygiene_switch
from ..config import (BANK_H5, HYG_REJECTS, HYG_SUMMARY, HYG_TABLE,
                      MIN_POINTS, OUTPUT_ROOT)

_FIELDS = ("n_after_s0", "n_points", "n_convict", "n_nom", "n_acquit",
           "used_phase", "gain", "t1", "baseline", "folded")


def _run_block(args):
    """Worker: run the full hygiene section over one contiguous block."""
    ids, periods, path, version, use_flux = args
    rows: List[tuple] = []
    rej_sid: List[str] = []
    rej_idx: List[np.ndarray] = []
    stream = bank.iter_raw(ids, path, flux=use_flux)
    for row, P in zip(stream, periods):
        sid, t, m, e = row[:4]
        fx = row[4] if use_flux else None
        prep = hygiene_switch.prepare_lc(
            t, m, e, periods=[P] if np.isfinite(P) and P > 0 else None,
            flux=fx, version_=version)
        d = prep.detail
        rows.append((sid,) + tuple(d.get(k, np.nan) for k in _FIELDS))
        idx = d.get("reject_index")
        if idx is not None and idx.size:
            rej_sid.append(sid)
            rej_idx.append(idx)
    return rows, rej_sid, rej_idx


def _blocks(seq: Sequence, size: int):
    for i in range(0, len(seq), size):
        yield list(seq[i:i + size])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--bank", type=Path, default=BANK_H5)
    ap.add_argument("--limit", type=int, default=0,
                    help="process only the first N objects (smoke test)")
    ap.add_argument("--n-jobs", type=int, default=min(16, os.cpu_count() or 1))
    ap.add_argument("--block", type=int, default=16,
                    help="objects per task; step 3 is compute-bound")
    ap.add_argument("--hygiene", default=None,
                    help="outlier policy: none | v1 | v2 (default: $TESS_HYGIENE, else v2)")
    ap.add_argument("--no-flux", action="store_true",
                    help="skip the flux column and PACE-T's forced-conviction test")
    ap.add_argument("--out-dir", type=Path, default=OUTPUT_ROOT)
    args = ap.parse_args(argv)

    version = (args.hygiene or hygiene_switch.version()).lower()
    use_flux = not args.no_flux and version == "v2"

    t0 = time.time()
    gt = bank.ground_truth(args.bank,
                           columns=["sample_id", "table5_type", "sector",
                                    "period", "num_valid_points"])
    if args.limit:
        gt = gt.iloc[:args.limit]
    ids = gt["sample_id"].to_numpy()
    per = gt["period"].to_numpy(dtype=np.float64)
    print(f"[{time.time()-t0:6.1f}s] bank {args.bank}")
    print(f"[{time.time()-t0:6.1f}s] {len(ids):,} objects, policy={version}, "
          f"flux={use_flux}, {args.n_jobs} workers, block={args.block}")

    tasks = [(b, p, args.bank, version, use_flux)
             for b, p in zip(_blocks(ids, args.block), _blocks(per, args.block))]
    rows: List[tuple] = []
    rej_sid: List[str] = []
    rej_idx: List[np.ndarray] = []
    done = 0
    with ProcessPoolExecutor(max_workers=args.n_jobs) as pool:
        for r, rs, ri in pool.map(_run_block, tasks, chunksize=1):
            rows.extend(r); rej_sid.extend(rs); rej_idx.extend(ri)
            done += len(r)
            if done % (args.block * 32) < args.block:
                el = time.time() - t0
                rate = done / max(el, 1e-9)
                print(f"[{el:6.1f}s] {done:,}/{len(ids):,} "
                      f"({rate:,.1f} obj/s, eta {(len(ids)-done)/max(rate,1e-9):,.0f}s)",
                      flush=True)

    df = pd.DataFrame(rows, columns=("sample_id",) + _FIELDS)
    df = gt.merge(df, on="sample_id", how="left", validate="one_to_one")
    df["convict_frac"] = df.n_convict / df.n_after_s0.clip(lower=1)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.out_dir / HYG_TABLE.name, index=False)
    rej = pd.DataFrame({
        "sample_id": np.repeat(rej_sid, [a.size for a in rej_idx]),
        "clean_index": (np.concatenate(rej_idx) if rej_idx
                        else np.empty(0, np.int32)),
    })
    rej.to_parquet(args.out_dir / HYG_REJECTS.name, index=False)

    tot_in = int(df.n_after_s0.sum())
    tot_out = int(df.n_points.sum())
    summary = {
        "bank": str(args.bank), "policy": version, "flux_used": bool(use_flux),
        "n_objects": int(len(df)),
        "n_points_after_steps_1_2": tot_in,
        "n_points_after_step_3": tot_out,
        "n_convicted": tot_in - tot_out,
        "convicted_fraction": (tot_in - tot_out) / max(tot_in, 1),
        "n_objects_touched": int((df.n_convict > 0).sum()),
        "n_objects_phase_model_trusted": int(df.used_phase.fillna(False).sum()),
        "median_gain": float(df.gain.median()),
        "n_objects_not_foldable": int((~df.folded.astype(bool)).sum()),
        "min_points": int(df.n_points.min()),
        "t1_min": float(df.t1.min()), "t1_max": float(df.t1.max()),
        "baseline_median_d": float(df.baseline.median()),
        "elapsed_s": round(time.time() - t0, 1),
    }
    per_class = (df.groupby("table5_type")
                   .agg(n=("sample_id", "size"),
                        points=("n_after_s0", "sum"),
                        convicted=("n_convict", "sum"),
                        touched=("n_convict", lambda s: int((s > 0).sum())),
                        phase=("used_phase", "mean"))
                   .assign(frac=lambda d: d.convicted / d.points)
                   .sort_values("frac", ascending=False))
    summary["by_class"] = json.loads(per_class.reset_index().to_json(orient="records"))
    (args.out_dir / HYG_SUMMARY.name).write_text(json.dumps(summary, indent=2))

    print(f"\n=== hygiene steps 1-6, policy={version} (n={len(df):,}) ===")
    print(f"points after steps 1-2 {tot_in:>15,}")
    print(f"points after step 3    {tot_out:>15,}")
    print(f"convicted              {tot_in-tot_out:>15,}  "
          f"({100*summary['convicted_fraction']:.6f}%)")
    print(f"objects touched        {summary['n_objects_touched']:>15,}")
    print(f"phase model trusted    {summary['n_objects_phase_model_trusted']:>15,} "
          f"(median gain {summary['median_gain']:.3f})")
    print(f"step 5: not foldable   {summary['n_objects_not_foldable']:>15,} "
          f"(min points {summary['min_points']:,}, floor {MIN_POINTS})")
    print(f"step 4: t1 spans BTJD {summary['t1_min']:.3f} .. {summary['t1_max']:.3f}, "
          f"median baseline {summary['baseline_median_d']:.3f} d")
    print("\nper class (by convicted fraction):")
    print(per_class.to_string(float_format=lambda v: f"{v:.3e}"))
    print(f"\nwrote {args.out_dir/HYG_TABLE.name}")
    print(f"wrote {args.out_dir/HYG_REJECTS.name}  ({len(rej):,} rows)")
    print(f"wrote {args.out_dir/HYG_SUMMARY.name}")
    print(f"elapsed {time.time()-t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
