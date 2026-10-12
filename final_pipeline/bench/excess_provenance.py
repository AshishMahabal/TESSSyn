#!/usr/bin/env python3
"""What exactly is the first difference measuring that the second one is not?

`bench/noise_estimators.py` shows the k=1 estimator sitting above the k=2 one and
shows the gap tracking the analytic leak from the object's own template with
Spearman ~0.80 -- but with a heavy tail: 10% of objects have a gap more than 20x
larger than any template can explain.  Attributing the whole excess to "the
periodic signal" would therefore be an overclaim, and the overclaim is the thing
this stage exists to avoid.

The decomposition here is exact.  Subtract the object's own S3 template,
evaluated at its own phases, from its photometry, and recompute both estimators
on the residual:

  * the part of the gap that DISAPPEARS is the periodic signal;
  * the part that SURVIVES is smooth non-periodic power -- red noise, drifts,
    residual systematics -- which a first difference also fails to reject.

Either way it is not white noise, so `sigma_excess` must not carry it; but the
two have different homes downstream (the template amplitude vs `red_frac`), so
which is which matters.

Run:
  python -m final_pipeline.bench.excess_provenance --per-class 120 --n-jobs 30
"""
from __future__ import annotations

import argparse
import sys
import time
import zlib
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
TEMPLATES_H5 = OUTPUT_ROOT / "templates.h5"
OUT = OUTPUT_ROOT / "excess_provenance.parquet"
_T: dict = {}


def _init(store):
    global _T
    _T = store


def _one(sid):
    ent = _T.get(sid)
    if ent is None:
        return None
    tmpl, P = ent
    try:
        t, m, e = s0_clean(*bank.read_raw(sid))
    except Exception:
        return None
    if t.size < 200 or not (np.isfinite(P) and P > 0):
        return None
    cad = float(np.median(np.diff(t)))

    # band-limited evaluation of the template at this object's own phases
    ph = np.mod((t - t[0]) / P, 1.0)
    c = np.fft.rfft(np.asarray(tmpl, float)) / tmpl.size
    j = np.arange(c.size)
    w = np.where((j == 0) | ((tmpl.size % 2 == 0) & (j == tmpl.size // 2)), 1.0, 2.0)
    fit = np.zeros(t.size)
    for a, b in ((np.cos, w * c.real), (np.sin, -(w * c.imag))):
        for jj in range(c.size):
            if b[jj]:
                fit += b[jj] * a(2.0 * np.pi * jj * ph)
    r = m - fit

    out = {"sample_id": sid, "n": int(t.size), "cad": cad, "P": float(P)}
    for k in (1, 2):
        out[f"raw_d{k}"] = donors.sigma_diff(t, m, k, cad)
        out[f"res_d{k}"] = donors.sigma_diff(t, r, k, cad)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=120)
    ap.add_argument("--n-jobs", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)
    t0 = time.time()

    s1 = pd.read_parquet(S1_TABLE)
    with h5py.File(TEMPLATES_H5, "r") as th:
        tsid = th["sample_id"].asstr()[:]
        tqc = th["qc_pass"][:]
        tP = th["P_refined"][:]
        pos = {s_: i for i, s_ in enumerate(tsid)}
        have = set(tsid[tqc])                     # only trust QC-passing shapes
        ids, keep = [], {}
        for c, g in s1.groupby("cls"):
            v = np.sort([s_ for s_ in g.sample_id.values if s_ in have])
            if not len(v):
                continue
            rng = np.random.default_rng([a.seed, zlib.crc32(c.encode())])
            take = v[rng.permutation(len(v))[: a.per_class]]
            ids += list(take)
            for s_ in take:
                i = pos[s_]
                keep[s_] = (th["template_rel"][i][:], float(tP[i]))
    print(f"{len(ids):,} objects with a qc_pass template")

    rows = []
    with ProcessPoolExecutor(a.n_jobs, initializer=_init, initargs=(keep,)) as ex:
        for r in ex.map(_one, ids, chunksize=2):
            if r is not None:
                rows.append(r)
    df = pd.DataFrame(rows).merge(
        s1[["sample_id", "cls", "periodicity_type"]], on="sample_id", how="left")

    def gap(x, y):
        return np.sqrt(np.maximum(0.0, x ** 2 - y ** 2))

    df["gap_raw"] = gap(df.raw_d1, df.raw_d2)
    df["gap_res"] = gap(df.res_d1, df.res_d2)
    df["explained"] = 1.0 - (df.gap_res ** 2) / np.maximum(df.gap_raw ** 2, 1e-30)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(a.out, index=False)

    pd.set_option("display.width", 240, "display.max_columns", 40)
    ok = df[df.gap_raw > 0]
    print("\n=== the k=1 minus k=2 gap, before and after removing the fold ===")
    g = ok.groupby("cls").agg(
        n=("sample_id", "size"), P=("P", "median"),
        gap_raw=("gap_raw", "median"), gap_res=("gap_res", "median"),
        explained=("explained", "median"))
    g["survives"] = g.gap_res / g.gap_raw
    print(g.to_string(float_format=lambda v: f"{v:11.6f}"))
    print("\n  explained = fraction of the gap's VARIANCE removed with the fold")
    print(f"  cohort median explained: {ok.explained.median():.3f}")
    print("\n=== by periodicity type ===")
    print(ok.groupby("periodicity_type").agg(
        n=("sample_id", "size"), explained=("explained", "median"),
        gap_raw=("gap_raw", "median")).to_string(
        float_format=lambda v: f"{v:11.6f}"))
    print("\n=== does the residual gap still inflate sigma_excess? ===")
    print("  median res_d1/res_d2 = %.4f   (1.0 would mean the residual is white)"
          % (ok.res_d1 / ok.res_d2).median())
    print("  median raw_d1/raw_d2 = %.4f" % (ok.raw_d1 / ok.raw_d2).median())
    print(f"\n[{time.time()-t0:.1f}s] -> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
