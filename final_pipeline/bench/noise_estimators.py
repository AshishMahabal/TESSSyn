#!/usr/bin/env python3
"""Is the spec's donor noise estimator measuring noise, or measuring the star?

`ztf_procedure.tex` sec. Donors summarises a window's scatter with a first
difference, `sigma_pp = 1.4826/sqrt(2) * median|dm|`, and hands S5
`sigma_excess = sqrt(max(0, sigma_pp^2 - sigma_med^2))` to add in quadrature to
every painted point.  A first difference only measures noise if the star does
not move between adjacent cadences.  This benchmark asks, per class, how much
of `sigma_pp` is the star.

Three independent references for the same quantity:

  sigma_real   S3's scatter about the piecewise-median FOLD -- the signal is
               removed by construction, so this is signal-free by design.  It is
               the reference, not a candidate.
  sigma_dk     k-th finite differences, gap-restricted (`donors.sigma_diff`).
               Signal leakage falls as (2 sin(pi dt/P))^k.
  template_leak the object's OWN S3 template, sampled on the phases its own
               cadence actually visits and pushed through the same estimator.
               No harmonic assumption, no fitted constant: whatever this returns
               is by definition the part of sigma_k that is the star.  If the
               measured gap between sigma_pp and sigma_d2 matches it, the excess
               is the star and not an instrument.
  signal_step  the closed-form single-harmonic version of the same thing, kept
               because it is what makes the failure predictable in advance -- but
               it is low by j^k for a shape whose dominant harmonic is the j-th
               (2x at k=1, 4x at k=2 for a two-minima EW), so it is reported as
               a floor, not as the prediction.

Run:
  python -m final_pipeline.bench.noise_estimators --per-class 300 --n-jobs 30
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
TEMPLATES = OUTPUT_ROOT / "templates_summary.parquet"
TEMPLATES_H5 = OUTPUT_ROOT / "templates.h5"
OUT = OUTPUT_ROOT / "noise_estimators.parquet"


def _one(sid):
    try:
        t, m, e = s0_clean(*bank.read_raw(sid))
    except Exception:
        return None
    if t.size < donors.MIN_POINTS:
        return None
    w = donors.window_stats(t)
    row = {"sample_id": sid, **w, **donors.noise_stats(t, m, e, w["med_cad"])}
    return row


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=300)
    ap.add_argument("--n-jobs", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)
    t0 = time.time()

    s1 = pd.read_parquet(S1_TABLE)
    # seeded per class, as in holdout.py: one shared generator would make each
    # class's sample depend on which other classes were present
    ids = []
    for c, g in s1.groupby("cls"):
        v = np.sort(g.sample_id.values)
        rng = np.random.default_rng([a.seed, zlib.crc32(c.encode())])
        ids += list(v[rng.permutation(v.size)[: a.per_class]])
    print(f"sampling {len(ids):,} objects over {s1.cls.nunique()} classes")

    rows = []
    with ProcessPoolExecutor(a.n_jobs) as ex:
        for i, r in enumerate(ex.map(_one, ids, chunksize=4), 1):
            if r is not None:
                rows.append(r)
            if i % 500 == 0:
                print(f"  [{time.time()-t0:5.1f}s] {i:,}/{len(ids):,}", flush=True)
    df = pd.DataFrame(rows)

    keep = ["sample_id", "cls", "P_refined", "amplitude", "amplitude_q95q5",
            "n_cycles", "snr_amp"]
    df = df.merge(s1[keep], on="sample_id", how="left")
    tm = pd.read_parquet(TEMPLATES)[["sample_id", "sigma_real", "qc_pass",
                                     "amp_range", "fitter"]]
    df = df.merge(tm, on="sample_id", how="left")

    for k in donors.DIFF_ORDERS:
        df[f"leak_d{k}"] = [donors.signal_step(A, P, c, k) for A, P, c
                            in zip(df.amp_range.fillna(df.amplitude),
                                   df.P_refined, df.med_cad)]
    # the exact per-object predictor: the object's own template, no assumptions
    with h5py.File(TEMPLATES_H5, "r") as th:
        tsid = th["sample_id"].asstr()[:]
        pos = {s_: i for i, s_ in enumerate(tsid)}
        rel = th["template_rel"]
        tl = {k: [] for k in donors.DIFF_ORDERS}
        for sid_, P, c in zip(df.sample_id, df.P_refined, df.med_cad):
            i = pos.get(sid_)
            if i is None or not (np.isfinite(P) and P > 0):
                for k in donors.DIFF_ORDERS:
                    tl[k].append(np.nan)
                continue
            # synthesise once, score every order off the same series
            tt, mm = donors.template_series(rel[i], P, c)
            for k in donors.DIFF_ORDERS:
                tl[k].append(donors.sigma_diff(tt, mm, k, c, gap_aware=False))
    for k in donors.DIFF_ORDERS:
        df[f"tleak_d{k}"] = tl[k]
    df["r_spec"] = df.sigma_pp_spec / df.sigma_real
    for k in donors.DIFF_ORDERS:
        df[f"r_d{k}"] = df[f"sigma_d{k}"] / df.sigma_real
    a.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(a.out, index=False)

    pd.set_option("display.width", 240, "display.max_columns", 60)
    ok = df[df.sigma_real.notna() & (df.sigma_real > 0)]
    print(f"\n=== estimator / sigma_real, per-class median  ({len(ok):,} objs) ===")
    g = ok.groupby("cls").agg(
        n=("sample_id", "size"),
        P_med=("P_refined", "median"),
        cyc_cad=("med_cad", lambda s: np.nan),
        spec=("r_spec", "median"),
        d1=("r_d1", "median"), d2=("r_d2", "median"),
        d3=("r_d3", "median"), d4=("r_d4", "median"),
        leak1=("leak_d1", "median"), sig=("sigma_real", "median"),
    ).drop(columns="cyc_cad")
    g["leak1_over_sig"] = g.leak1 / g.sig
    print(g.to_string(float_format=lambda v: f"{v:9.4f}"))

    print("\n=== how much of sigma_excess is the star? (median, mag) ===")
    e = ok.groupby("cls").agg(
        magerr=("median_magerr", "median"),
        exc_spec=("excess_pp_spec", "median"),
        exc_d2=("excess_d2", "median"),
        exc_d4=("excess_d4", "median"))
    e["spec_over_d4"] = e.exc_spec / e.exc_d4.replace(0, np.nan)
    print(e.to_string(float_format=lambda v: f"{v:11.6f}"))

    print("\n=== window structure ===")
    w = df.groupby("cls").agg(
        med_cad=("med_cad", "median"), creg=("creg", "median"),
        duty=("duty", "median"), n_gaps=("n_gaps", "median"),
        max_gap=("max_gap", "median"), frac_consec=("frac_consecutive", "median"),
        n_points=("n_points", "median"))
    print(w.to_string(float_format=lambda v: f"{v:9.4f}"))
    cad = df.med_cad.dropna()
    print(f"\nmed_cad: min {cad.min():.6f}  p1 {cad.quantile(.01):.6f}  "
          f"med {cad.median():.6f}  p99 {cad.quantile(.99):.6f}  max {cad.max():.6f} d")
    print(f"objects off 2-min cadence by >5%: "
          f"{int((np.abs(cad - 0.001389) > 0.05*0.001389).sum())}/{len(cad)}")
    print("\n=== is the gap the star?  measured vs predicted, per object ===")
    m = df[(df.sigma_pp_spec > df.sigma_d2) & df.tleak_d1.notna()
           & (df.tleak_d1 > 0)].copy()
    m["gap"] = np.sqrt(m.sigma_pp_spec ** 2 - m.sigma_d2 ** 2)
    for pred, lab in (("tleak_d1", "template_leak (exact)"),
                      ("leak_d1", "signal_step (1 harmonic)")):
        r = np.log10(m.gap / m[pred])
        print(f"  {lab:26s} spearman {m[['gap', pred]].corr('spearman').iloc[0,1]:.3f}"
              f"   within 2x {100*np.mean(np.abs(r) < np.log10(2)):5.1f}%"
              f"   log10 ratio p10/p50/p90 "
              f"{r.quantile(.1):+.2f}/{r.quantile(.5):+.2f}/{r.quantile(.9):+.2f}")
    print(f"  (n = {len(m):,} objects with a measurable gap and a template)")

    print(f"\n[{time.time()-t0:.1f}s] -> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
