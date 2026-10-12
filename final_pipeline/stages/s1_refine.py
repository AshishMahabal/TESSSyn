#!/usr/bin/env python3
"""S1 period refinement over the TESS cohort, on full light curves.

Runs, per object: hygiene steps 1-6, then `s1.refine_one` — theta at the
catalogue period, the local frequency snap at Delta f = 1/(5T) over j = -40..+40,
the diagnostic harmonic scan, the guarded de-alias suggestion, the fold
diagnostics, and the raw amplitude.

Two departures from the frozen reference, both documented in `s1.py`:
no 5,000-cadence subsample, and `A_raw` from `amplitude.multiscale_ptp` rather
than Q95-Q5.  Both the new amplitude and the old one are written, as are both
detectability statistics, so every downstream stage can see the difference.

Emitted artifacts
-----------------
`s1_refine.parquet`   one row per object, all S1 columns plus the hygiene ones
`s1_refine_summary.json`  cohort totals, the theta distribution, the alias
                      suggestions and the periodicity_type table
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

from .. import bank, hygiene_switch, s1
from ..config import BANK_H5, OUTPUT_ROOT


def _run_block(args):
    ids, classes, periods, path, version, use_flux = args
    out: List[dict] = []
    stream = bank.iter_raw(ids, path, flux=use_flux)
    for row, cls, P in zip(stream, classes, periods):
        sid, t, m, e = row[:4]
        fx = row[4] if use_flux else None
        prep = hygiene_switch.prepare_lc(
            t, m, e, periods=[P] if np.isfinite(P) and P > 0 else None,
            flux=fx, version_=version)
        if not prep.folded:
            out.append({"sample_id": sid, "cls": cls, "n_points": prep.n_points,
                        "hyg_folded": False})
            continue
        r = s1.refine_one(prep.t, prep.m, prep.e, P, cls, T=prep.baseline)
        if r is None:
            out.append({"sample_id": sid, "cls": cls, "n_points": prep.n_points,
                        "hyg_folded": True, "s1_failed": True})
            continue
        r.update(sample_id=sid, cls=cls, hyg_folded=True, t1=prep.t1,
                 n_convict=prep.detail.get("n_convict", 0))
        out.append(r)
    return out


def _blocks(seq: Sequence, size: int):
    for i in range(0, len(seq), size):
        yield list(seq[i:i + size])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--bank", type=Path, default=BANK_H5)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--n-jobs", type=int, default=min(16, os.cpu_count() or 1))
    ap.add_argument("--block", type=int, default=16)
    ap.add_argument("--hygiene", default=None, help="none | v1 | v2")
    ap.add_argument("--no-flux", action="store_true")
    ap.add_argument("--out-dir", type=Path, default=OUTPUT_ROOT)
    args = ap.parse_args(argv)

    version = (args.hygiene or hygiene_switch.version()).lower()
    use_flux = not args.no_flux and version == "v2"
    t0 = time.time()
    gt = bank.ground_truth(args.bank, columns=["sample_id", "table5_type",
                                               "sector", "period"])
    if args.limit:
        gt = gt.iloc[:args.limit]
    ids = gt["sample_id"].to_numpy()
    cls = gt["table5_type"].to_numpy()
    per = gt["period"].to_numpy(dtype=np.float64)
    print(f"[{time.time()-t0:6.1f}s] {len(ids):,} objects, hygiene={version}, "
          f"{args.n_jobs} workers, block={args.block}", flush=True)

    tasks = [(a, b, c, args.bank, version, use_flux) for a, b, c in
             zip(_blocks(ids, args.block), _blocks(cls, args.block),
                 _blocks(per, args.block))]
    recs: List[dict] = []
    with ProcessPoolExecutor(max_workers=args.n_jobs) as pool:
        for out in pool.map(_run_block, tasks, chunksize=1):
            recs.extend(out)
            if len(recs) % (args.block * 32) < args.block:
                el = time.time() - t0
                rate = len(recs) / max(el, 1e-9)
                print(f"[{el:6.1f}s] {len(recs):,}/{len(ids):,} "
                      f"({rate:,.1f} obj/s, eta {(len(ids)-len(recs))/max(rate,1e-9):,.0f}s)",
                      flush=True)

    df = pd.DataFrame(recs)
    df["periodicity_type"] = df.apply(s1.characterize, axis=1)
    # TRAINING MEMBER: every detectable curve, INCLUDING partial coverage — the
    # model must see partial and long-period rises to regress P from an
    # incomplete fold.  TEMPLATE SOURCE: only foldable, detectable curves, since
    # a clean generative template cannot come from a partial fold.
    df["train_member"] = df.periodicity_type != "low_snr"
    df["template_source"] = df.periodicity_type.isin(
        ["clean_periodic", "quasi_periodic", "complex"]) & df.foldable.fillna(False)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.out_dir / "s1_refine.parquet", index=False)

    fold = df[df.foldable.fillna(False)]
    summary = {
        "bank": str(args.bank), "hygiene": version, "n_objects": int(len(df)),
        "no_subsample": True, "amplitude_estimator": "multiscale_ptp",
        # PROVENANCE: the statistic that decides periodicity_type is the
        # out-of-sample one, never the minimised one.  See S1_REFINE.md,
        # "The circularity objection": the minimum-of-81 selection bias is
        # 0.0008 in theta against a 0.40 threshold, and cross-fitting it away
        # moves 0.44% of objects.
        "routing_statistic": "theta_cross",
        "routing_fallback_statistic": "theta_refined",
        "n_foldable": int(len(fold)), "n_not_foldable": int((~df.foldable.fillna(False)).sum()),
        "theta_table5_median": float(fold.theta_table5.median()),
        "theta_refined_median": float(fold.theta_refined.median()),
        "theta_cross_median": float(fold.theta_cross.median()),
        "n_routing_fallback": int((fold.theta_cross.isna()
                                   & fold.theta_refined.notna()).sum()),
        "theta_curse_median": float((fold.theta_cross
                                     - fold.theta_refined).median()),
        "frac_shifted_gt_0.1pct": float((fold.dlogP_refine.abs() > np.log10(1.001)).mean()),
        "amplitude_median": float(df.amplitude.median()),
        "amplitude_q95q5_median": float(df.amplitude_q95q5.median()),
        "amplitude_ratio_median": float((df.amplitude / df.amplitude_q95q5).median()),
        "n_low_snr": int((df.periodicity_type == "low_snr").sum()),
        "n_train_member": int(df.train_member.sum()),
        "n_template_source": int(df.template_source.sum()),
        "periodicity_type": df.periodicity_type.value_counts().to_dict(),
        "alias_suggest": df.alias_suggest.value_counts().to_dict(),
        "elapsed_s": round(time.time() - t0, 1),
    }
    by_class = (df.groupby("cls")
                  .agg(n=("sample_id", "size"),
                       amp=("amplitude", "median"),
                       amp_q95q5=("amplitude_q95q5", "median"),
                       theta=("theta_cross", "median"),
                       theta_insample=("theta_refined", "median"),
                       low_snr=("periodicity_type", lambda s: int((s == "low_snr").sum())))
                  .assign(amp_ratio=lambda d: d.amp / d.amp_q95q5)
                  .sort_values("amp_ratio", ascending=False))
    summary["by_class"] = json.loads(by_class.reset_index().to_json(orient="records"))
    (args.out_dir / "s1_refine_summary.json").write_text(json.dumps(summary, indent=2))

    print(f"\n=== S1 refinement (n={len(df):,}, full curves, no subsample) ===")
    print(f"foldable                {summary['n_foldable']:>12,}  "
          f"(not foldable {summary['n_not_foldable']:,})")
    print(f"theta at P_T5 (median)  {summary['theta_table5_median']:>12.4f}")
    print(f"theta at P_ref (median) {summary['theta_refined_median']:>12.4f}")
    print(f"theta cross-fit (median){summary['theta_cross_median']:>12.4f}"
          "   <- the routing statistic")
    print(f"  selection bias removed {summary['theta_curse_median']:>+12.4f}"
          f"   ({summary['n_routing_fallback']} objects fell back to in-sample)")
    print(f"shifted > 0.1% in logP  {100*summary['frac_shifted_gt_0.1pct']:>11.1f}%")
    print(f"amplitude / Q95-Q5      {summary['amplitude_ratio_median']:>12.3f}  (median)")
    print(f"excluded as low_snr     {summary['n_low_snr']:>12,}")
    print(f"train members           {summary['n_train_member']:>12,}")
    print(f"template sources        {summary['n_template_source']:>12,}")
    print("\nper class (by amplitude ratio to the incumbent):")
    print(by_class.to_string(float_format=lambda v: f"{v:.4f}"))
    print("\nperiodicity_type:", summary["periodicity_type"])
    print("alias_suggest:   ", summary["alias_suggest"])
    print(f"\nwrote {args.out_dir/'s1_refine.parquet'}")
    print(f"wrote {args.out_dir/'s1_refine_summary.json'}")
    print(f"elapsed {time.time()-t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
