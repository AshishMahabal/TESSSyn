#!/usr/bin/env python3
"""S4b — build the donor library: real TESS observing windows and their noise.

Reads the bank (and `holdout.parquet`, `s1_refine.parquet`, `hygiene_rejects.parquet`
when present); writes

    outputs/donors.h5              CSR windows + per-donor summary columns
    outputs/donors_summary.parquet the same per-donor columns, for analysis
    outputs/donors_summary.json    cohort accounting and the deviations

Magnitudes are never stored.  They are read once, turned into a noise summary,
and dropped, so a donor cannot leak a period into a synthetic label.

Two departures from `ztf_procedure.tex` sec. Donors, both measured
(`bench/noise_estimators.py`, `S4_DONORS.md`):

  1. `sigma_excess` is built from a gap-restricted SECOND difference, not the
     spec's first difference.  A first difference measures noise only where the
     star is flat between adjacent cadences; on short-period pulsators it
     measures the star.  The spec column survives as `sigma_pp_spec` /
     `excess_pp_spec`, so parity is one column away.
  2. Times are stored as float64 `t0` plus float32 offsets.  A float32 absolute
     BTJD quantises to 17 s, an eighth of a cadence; the offset form is ~0.2 s
     and halves the file.  The worst round-trip error over the cohort is
     reported in the summary.

Run:
  python -m final_pipeline.stages.s4_donors --n-jobs 30
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from final_pipeline import bank, donors                        # noqa: E402
from final_pipeline.config import OUTPUT_ROOT                  # noqa: E402
from final_pipeline.hygiene import clean as s0_clean           # noqa: E402

S1_TABLE = OUTPUT_ROOT / "s1_refine.parquet"
HOLDOUT = OUTPUT_ROOT / "holdout.parquet"
REJECTS = OUTPUT_ROOT / "hygiene_rejects.parquet"
OUT_H5 = OUTPUT_ROOT / "donors.h5"
OUT_PARQUET = OUTPUT_ROOT / "donors_summary.parquet"
OUT_JSON = OUTPUT_ROOT / "donors_summary.json"

CHUNK = 1 << 20                      # ~4 MB float32 chunks for random draws
_CONVICT: dict[str, np.ndarray] = {}


def _init(convict):
    global _CONVICT
    _CONVICT = convict


def _one(sid):
    """One donor: window, noise summary, and the arrays to append."""
    try:
        t, m, e = s0_clean(*bank.read_raw(sid))
    except Exception as exc:                                   # pragma: no cover
        return sid, None, None, None, f"{type(exc).__name__}: {exc}"
    if t.size < donors.MIN_POINTS:
        return sid, None, None, None, f"n={t.size} < {donors.MIN_POINTS}"

    w = donors.window_stats(t)
    row = {"sample_id": sid, **w, **donors.noise_stats(t, m, e, w["med_cad"])}

    # same estimator on PACE-T-acquitted cadences only, to separate "the star"
    # from "the artifacts" as the source of the excess
    idx = _CONVICT.get(sid)
    if idx is not None and idx.size:
        keep = np.ones(t.size, bool)
        keep[idx[idx < t.size]] = False
        row["sigma_d2_paced"] = donors.sigma_diff(t[keep], m[keep], 2, w["med_cad"])
        row["n_convict"] = int(idx.size)
    else:
        row["sigma_d2_paced"] = row["sigma_d2"]
        row["n_convict"] = 0

    t0, off, err = donors.time_offsets(t)
    row["t0"] = t0
    row["time_err_days"] = err
    # production excess: the signal-immune estimator
    row["sigma_white"] = row["sigma_d2"]
    row["sigma_excess"] = row["excess_d2"]
    return sid, row, off, e.astype(np.float32), None


def _pace_ratio(df):
    c = df[df.n_convict > 0]
    return c.sigma_d2_paced / c.sigma_d2


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-jobs", type=int, default=30)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out-h5", type=Path, default=OUT_H5)
    ap.add_argument("--out-parquet", type=Path, default=OUT_PARQUET)
    ap.add_argument("--out-json", type=Path, default=OUT_JSON)
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args(argv)
    t_start = time.time()

    if a.out_h5.exists() and not a.overwrite:
        raise SystemExit(f"refusing to overwrite {a.out_h5} (--overwrite)")
    a.out_h5.parent.mkdir(parents=True, exist_ok=True)

    s1 = pd.read_parquet(S1_TABLE)
    ids = list(s1.sample_id.values)
    if a.limit:
        ids = ids[: a.limit]

    convict: dict[str, np.ndarray] = {}
    if REJECTS.exists():
        rj = pd.read_parquet(REJECTS)
        convict = {k: v.values.astype(np.int64)
                   for k, v in rj.groupby("sample_id").clean_index}
        print(f"PACE-T convictions loaded for {len(convict):,} objects")

    held: set[str] = set()
    if HOLDOUT.exists():
        held = set(pd.read_parquet(HOLDOUT).sample_id)
        print(f"hold-out list: {len(held):,} sources will be flagged not eligible")

    gt = bank.ground_truth(columns=["sample_id", "tic_id", "table5_type",
                                    "sector", "period"])
    gt = gt.set_index("sample_id")

    rows, skipped = [], []
    str_dt = h5py.string_dtype("utf-8")
    with h5py.File(a.out_h5, "w") as h5:
        dt_off = h5.create_dataset("time_offset", (0,), maxshape=(None,),
                                   dtype=np.float32, chunks=(CHUNK,),
                                   compression="lzf")
        dt_err = h5.create_dataset("magerr", (0,), maxshape=(None,),
                                   dtype=np.float32, chunks=(CHUNK,),
                                   compression="lzf")
        n_pts = 0
        with ProcessPoolExecutor(a.n_jobs, initializer=_init,
                                 initargs=(convict,)) as ex:
            for i, (sid, row, off, err, why) in enumerate(
                    ex.map(_one, ids, chunksize=4), 1):
                if row is None:
                    skipped.append({"sample_id": sid, "reason": why})
                    continue
                n = off.size
                dt_off.resize(n_pts + n, axis=0); dt_off[n_pts:n_pts + n] = off
                dt_err.resize(n_pts + n, axis=0); dt_err[n_pts:n_pts + n] = err
                row["offset"] = n_pts
                n_pts += n
                rows.append(row)
                if i % 5000 == 0:
                    print(f"  [{time.time()-t_start:6.1f}s] {i:,}/{len(ids):,} "
                          f"  {n_pts/1e6:.1f}M points", flush=True)

        df = pd.DataFrame(rows)
        offsets = np.concatenate([df.offset.values.astype(np.int64), [n_pts]])
        meta = gt.reindex(df.sample_id.values)
        df["tic_id"] = meta.tic_id.values
        df["cls"] = meta.table5_type.values
        df["sector"] = meta.sector.values
        df["period"] = meta.period.values
        s1i = s1.set_index("sample_id").reindex(df.sample_id.values)
        for c in ("P_refined", "periodicity_type", "foldable", "train_member",
                  "amplitude", "snr_amp"):
            df[c] = s1i[c].values
        df["held_out"] = df.sample_id.isin(held).values
        df["eligible"] = ~df.held_out

        h5.create_dataset("offsets", data=offsets)
        h5.create_dataset("sample_id", data=df.sample_id.values.astype(object),
                          dtype=str_dt)
        h5.create_dataset("cls", data=df.cls.values.astype(object), dtype=str_dt)
        h5.create_dataset("periodicity_type",
                          data=df.periodicity_type.values.astype(object),
                          dtype=str_dt)
        for name, dtype in [("tic_id", np.int64), ("sector", np.int32),
                            ("n_points", np.int32), ("n_gaps", np.int32),
                            ("n_convict", np.int32)]:
            h5.create_dataset(name, data=df[name].values.astype(dtype))
        for name in ("t0", "baseline", "period", "P_refined", "max_gap"):
            h5.create_dataset(name, data=df[name].values.astype(np.float64))
        for name in ("med_cad", "creg", "duty", "frac_consecutive",
                     "median_magerr", "sigma_white", "sigma_excess",
                     "sigma_pp_spec", "excess_pp_spec", "sigma_d1", "sigma_d2",
                     "sigma_d3", "sigma_d4", "sigma_d2_paced", "time_err_days"):
            h5.create_dataset(name, data=df[name].values.astype(np.float32))
        for name in ("foldable", "train_member", "held_out", "eligible"):
            h5.create_dataset(name, data=df[name].values.astype(bool))

        h5.attrs["n_objects"] = len(df)
        h5.attrs["n_points_total"] = n_pts
        h5.attrs["time"] = "absolute BTJD = t0[i] + time_offset[offsets[i]:offsets[i+1]]"
        h5.attrs["noise"] = "paint with sqrt(magerr^2 + sigma_excess^2)"
        h5.attrs["sigma_excess"] = ("second-difference white estimate minus the "
                                    "formal envelope; see S4_DONORS.md")
        h5.attrs["spec_parity"] = "excess_pp_spec reproduces ztf_procedure.tex"
        h5.attrs["eligible"] = "hold-out sources are stored but flagged not eligible"

    df.drop(columns=["offset"]).to_parquet(a.out_parquet, index=False)

    fin = df[df.sigma_excess.notna()]
    summary = {
        "n_donors": int(len(df)),
        "n_skipped": len(skipped),
        "skipped": skipped[:20],
        "n_points_total": int(n_pts),
        "median_n_points": int(df.n_points.median()),
        "n_eligible": int(df.eligible.sum()),
        "n_held_out": int(df.held_out.sum()),
        "n_not_foldable": int((~df.foldable.astype(bool)).sum()),
        "med_cad_median": float(df.med_cad.median()),
        "max_time_err_seconds": float(df.time_err_days.max() * 86400),
        "spec_parity": {
            "n_excess_pp_spec_gt0": int((df.excess_pp_spec > 0).sum()),
            "median_excess_pp_spec": float(df.excess_pp_spec[df.excess_pp_spec > 0].median()),
        },
        "production": {
            "n_sigma_excess_gt0": int((fin.sigma_excess > 0).sum()),
            "median_sigma_excess": float(fin.sigma_excess[fin.sigma_excess > 0].median()),
            "ratio_spec_over_prod_p50": float(
                (df.excess_pp_spec / df.sigma_excess.replace(0, np.nan)).median()),
            "ratio_spec_over_prod_p90": float(
                (df.excess_pp_spec / df.sigma_excess.replace(0, np.nan)).quantile(.90)),
        },
        # do the artifacts PACE-T convicts contribute to the excess?  Measured
        # only where there is a conviction to remove; elsewhere it is 1 by
        # construction and would drown the statistic.
        "paceT": {
            "n_with_convictions": int((df.n_convict > 0).sum()),
            "ratio_d2_paced_over_d2_p05": float(_pace_ratio(df).quantile(.05)),
            "ratio_d2_paced_over_d2_p50": float(_pace_ratio(df).median()),
            "ratio_d2_paced_over_d2_p95": float(_pace_ratio(df).quantile(.95)),
            "worst_ratio": float(_pace_ratio(df).min()),
        },
        "deviations": {
            "sigma_excess": "second difference, gap-restricted (spec: first difference)",
            "time_storage": "float64 t0 + float32 offsets (spec/frozen: float64 absolute)",
        },
        "seconds": round(time.time() - t_start, 1),
    }
    a.out_json.write_text(json.dumps(summary, indent=2))

    pd.set_option("display.width", 240, "display.max_columns", 40)
    per_cls = df.groupby("cls").agg(
        n=("sample_id", "size"), held=("held_out", "sum"),
        n_points=("n_points", "median"), duty=("duty", "median"),
        magerr=("median_magerr", "median"),
        exc_spec=("excess_pp_spec", "median"),
        exc_prod=("sigma_excess", "median"))
    per_cls["inflation"] = per_cls.exc_spec / per_cls.exc_prod.replace(0, np.nan)
    print("\n" + per_cls.to_string(float_format=lambda v: f"{v:11.6f}"))
    print("\n" + json.dumps(summary, indent=2))
    print(f"\n-> {a.out_h5}\n-> {a.out_parquet}\n-> {a.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
