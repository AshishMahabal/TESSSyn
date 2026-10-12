#!/usr/bin/env python3
"""Calibrate the routing thresholds against a physical target, not by eye.

`characterize` claims to say whether an object is strictly periodic,
quasi-periodic, or complex.  The catalogue classes assert the answer:

    strictly periodic : RRab RRcd HADS Cepheids EW EB EA
    quasi-periodic    : ROT GCAS YSO
    complex/stochastic: DSCT (multimode pulsators) UV (flare stars)

So the thresholds can be FITTED rather than chosen: sweep them, score the
routing against that grouping by macro-F1 (macro, because ROT+GCAS are 84% of
the cohort and plain accuracy would just reward calling everything quasi).

The grouping is a proxy, not truth, and its central weakness is that it forces
ONE type per class.  Real classes are mixtures: EA holds both strictly repeating
detached eclipsers and genuinely drifting eccentric systems, ROT and GCAS hold
some coherent rotators, EB straddles.  Every correct mixture split is therefore
scored here as an error, so the macro-F1 this file reports is a FLOOR on the
routing, not a ceiling, and the per-class crosstab spread in the S1 summary is
signal rather than miscalibration.  Read the plateau, not the peak, and never
retune the thresholds to make a class pure -- the downstream stages need the
true mixture, not a manufactured homogeneity.  It is used only to place two
numbers that were otherwise inherited.

Two statistics are compared:

  theta_cross   the incumbent.  Conflates "narrow" with "incoherent": a
                detached eclipser is strictly periodic but spends most of its
                phase flat, so theta is high.  On the real cohort theta
                correlates with EA amplitude at Spearman -0.42.
  drift         `pdm.drift`: predict each half of the curve from the other,
                split in time, minus the same thing split interleaved.  Noise,
                amplitude and duty cycle inflate both halves equally and cancel;
                only a waveform that changes over the run survives.
"""
from __future__ import annotations

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from final_pipeline import bank, hygiene_switch, pdm            # noqa: E402
from final_pipeline.config import OUTPUT_ROOT                   # noqa: E402

TARGET = {"RRab": "periodic", "RRcd": "periodic", "HADS": "periodic",
          "Cepheids": "periodic", "EW": "periodic", "EB": "periodic",
          "EA": "periodic",
          "ROT": "quasi", "GCAS": "quasi", "YSO": "quasi",
          "DSCT": "complex", "UV": "complex"}
LABELS = ("periodic", "quasi", "complex")
# One label per class is the modelling compromise, not a claim about the sky:
# see the docstring.  Objects, not classes, carry a periodicity type.


def macro_f1(pred, truth):
    fs = []
    for L in LABELS:
        tp = ((pred == L) & (truth == L)).sum()
        fp = ((pred == L) & (truth != L)).sum()
        fn = ((pred != L) & (truth == L)).sum()
        p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
        fs.append(2 * p * r / max(p + r, 1e-9))
    return float(np.mean(fs)), fs


def _block(args):
    ids, periods = args
    out = []
    for row, P in zip(bank.iter_raw(ids, flux=True), periods):
        sid, t, m, e = row[:4]
        prep = hygiene_switch.prepare_lc(t, m, e, periods=[P], flux=row[4])
        if not prep.folded:
            out.append({"sample_id": sid})
            continue
        tt, tc, ex = pdm.drift(prep.t, prep.m, P)
        out.append({"sample_id": sid, "theta_time": tt, "theta_ctl": tc,
                    "drift": ex})
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=600)
    ap.add_argument("--n-jobs", type=int, default=min(40, os.cpu_count() or 1))
    ap.add_argument("--cache", type=Path, default=OUTPUT_ROOT / "drift_sample.parquet")
    ap.add_argument("--refresh", action="store_true")
    a = ap.parse_args(argv)

    s1t = pd.read_parquet(OUTPUT_ROOT / "s1_refine.parquet")
    s1t = s1t[np.isfinite(s1t.theta_cross)].copy()
    s1t["target"] = s1t.cls.map(TARGET)

    if a.cache.exists() and not a.refresh:
        dr = pd.read_parquet(a.cache)
    else:
        sel = (s1t.groupby("cls", group_keys=False)
                  .apply(lambda d: d.sample(min(a.per_class, len(d)),
                                            random_state=0)))
        ids = list(sel.sample_id)
        Ps = list(sel.P_refined)
        blocks = [(ids[i:i + 32], Ps[i:i + 32]) for i in range(0, len(ids), 32)]
        rows = []
        with ProcessPoolExecutor(max_workers=a.n_jobs) as ex:
            for r in ex.map(_block, blocks):
                rows.extend(r)
        dr = pd.DataFrame(rows)
        dr.to_parquet(a.cache)
    df = s1t.merge(dr, on="sample_id", how="inner")
    df = df[np.isfinite(df.get("drift", np.nan))]
    print(f"{len(df):,} objects with a drift measurement\n")

    print("=== per class ===")
    print(f"{'class':10s} {'target':9s} {'n':>6s} {'theta_cross':>12s} "
          f"{'drift':>9s} {'drift p90':>10s}")
    for cl, d in sorted(df.groupby("cls"),
                        key=lambda kv: kv[1]["drift"].median()):
        print(f"{cl:10s} {TARGET[cl]:9s} {len(d):6,d} "
              f"{d.theta_cross.median():12.3f} {d['drift'].median():9.3f} "
              f"{d['drift'].quantile(.9):10.3f}")

    tg = df.target.to_numpy()

    def sweep(x, lo, hi, step=0.01):
        best = None
        for t1 in np.arange(lo, hi, step):
            for t2 in np.arange(t1 + step, hi + step, step):
                pr = np.where(x < t1, "periodic",
                              np.where(x < t2, "quasi", "complex"))
                m, fs = macro_f1(pr, tg)
                if best is None or m > best[0]:
                    best = (m, t1, t2, fs)
        return best

    print("\n=== one-dimensional sweeps ===")
    for name, x, lo, hi in (("theta_cross", df.theta_cross.to_numpy(), 0.05, 0.95),
                            ("drift", df["drift"].to_numpy(), 0.00, 0.60)):
        m, t1, t2, fs = sweep(x, lo, hi)
        print(f"{name:12s} best t1={t1:.2f} t2={t2:.2f}  macro-F1={m:.3f}   "
              f"per-class " + " ".join(f"{L} {v:.3f}" for L, v in zip(LABELS, fs)))
    m0, f0 = macro_f1(np.where(df.theta_cross < 0.40, "periodic",
                               np.where(df.theta_cross < 0.70, "quasi",
                                        "complex")), tg)
    print(f"{'incumbent':12s}      0.40 / 0.70       macro-F1={m0:.3f}   "
          f"per-class " + " ".join(f"{L} {v:.3f}" for L, v in zip(LABELS, f0)))

    print("\n=== two-dimensional rule ===")
    print("  quasi   if drift >= d")
    print("  else periodic if theta_cross <  c, complex otherwise")
    th, dr_ = df.theta_cross.to_numpy(), df["drift"].to_numpy()
    best = None
    for d0 in np.arange(0.01, 0.40, 0.01):
        for c0 in np.arange(0.05, 0.95, 0.01):
            pr = np.where(dr_ >= d0, "quasi",
                          np.where(th < c0, "periodic", "complex"))
            m, fs = macro_f1(pr, tg)
            if best is None or m > best[0]:
                best = (m, d0, c0, fs)
    m, d0, c0, fs = best
    print(f"  best: d={d0:.2f}, c={c0:.2f}   macro-F1={m:.3f}   per-class "
          + " ".join(f"{L} {v:.3f}" for L, v in zip(LABELS, fs)))
    pr = np.where(dr_ >= d0, "quasi", np.where(th < c0, "periodic", "complex"))
    print("\nconfusion (rows = catalogue target, cols = routed):")
    print(pd.crosstab(pd.Series(tg, name="target"),
                      pd.Series(pr, name="routed")).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
