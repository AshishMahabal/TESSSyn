#!/usr/bin/env python3
"""How much of `theta_refined` is real, and how much is the winner's curse?

S1 chooses `P_ref` by MINIMISING theta over the 81-point local grid, and then
`s1.characterize` ROUTES on that same minimised theta (< 0.40 clean, < 0.70
quasi).  A referee is entitled to say the routing statistic is the optimisation
objective, so the pipeline is grading its own homework.

This measures the size of that effect instead of arguing about it.

  theta_cat      theta at the unrefined catalogue period       (no optimisation)
  theta_ref      min over the 81-point snap grid               (optimised)
  gain           theta_cat - theta_ref                         (what refine buys)

  NULL: the same object with its magnitudes randomly permuted.  Sampling,
  noise and marginal distribution are preserved; phase coherence is destroyed.
  Any drop in theta under the null is PURELY the minimum-of-81 selection bias.

  CROSS-FIT: refine P on the odd cadences, evaluate theta on the even ones.
  The evaluation set never entered the argmin, so theta_cross is unoptimised
  by construction and is a drop-in replacement for the routing statistic.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from final_pipeline import bank, hygiene_switch, pdm, s1  # noqa: E402

RNG = np.random.default_rng(0)


def one(t, m, e, P0, T):
    """Return the theta family for a single prepared curve."""
    if not (np.isfinite(P0) and P0 > 0) or T / P0 < pdm.FOLD_MIN_CYCLES:
        return None
    var = float(m.var())
    if var <= 0:
        return None
    kw = dict(var_tot=var, m_centred=m - m.mean())
    th_cat = pdm.theta(t, m, P0, **kw)
    th_ref, P_ref = pdm.local_refine(t, m, P0, T, **kw)

    # null: permute magnitudes, keep cadences
    mp = RNG.permutation(m)
    kwp = dict(var_tot=float(mp.var()), m_centred=mp - mp.mean())
    th_cat_n = pdm.theta(t, mp, P0, **kwp)
    th_ref_n = pdm.local_refine(t, mp, P0, T, **kwp)[0]

    # cross-fit: argmin on the odd cadences, evaluate on the even ones
    a, b = np.arange(len(t)) % 2 == 1, np.arange(len(t)) % 2 == 0
    ta, ma = t[a], m[a]
    tb, mb = t[b], m[b]
    if len(ta) < 50 or len(tb) < 50 or ma.var() <= 0 or mb.var() <= 0:
        th_cross = th_cross_n = np.nan
    else:
        P_a = pdm.local_refine(ta, ma, P0, T,
                               var_tot=float(ma.var()),
                               m_centred=ma - ma.mean())[1]
        kwb = dict(var_tot=float(mb.var()), m_centred=mb - mb.mean())
        th_cross = pdm.theta(tb, mb, P_a, **kwb)
        mbp = RNG.permutation(mb)
        kwbp = dict(var_tot=float(mbp.var()), m_centred=mbp - mbp.mean())
        map_ = RNG.permutation(ma)
        P_an = pdm.local_refine(ta, map_, P0, T,
                                var_tot=float(map_.var()),
                                m_centred=map_ - map_.mean())[1]
        th_cross_n = pdm.theta(tb, mbp, P_an, **kwbp)
    return dict(theta_cat=float(th_cat), theta_ref=float(th_ref),
                theta_cross=float(th_cross), P_ref=float(P_ref),
                theta_cat_null=float(th_cat_n), theta_ref_null=float(th_ref_n),
                theta_cross_null=float(th_cross_n),
                dlogP=float(np.log10(P_ref / P0)), n=len(t))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)

    gt = bank.ground_truth(columns=["sample_id", "table5_type", "period"])
    gt = gt[np.isfinite(gt["period"]) & (gt["period"] > 0)]
    # stratify: equal share per class, so the rare eclipsers are represented
    per = max(1, a.n // gt["table5_type"].nunique())
    sel = (gt.groupby("table5_type", group_keys=False)
             .apply(lambda d: d.sample(min(per, len(d)), random_state=0)))
    rows = []
    stream = bank.iter_raw(list(sel["sample_id"]), flux=True)
    for row, cls, P in zip(stream, sel["table5_type"], sel["period"]):
        sid, t, m, e = row[:4]
        prep = hygiene_switch.prepare_lc(t, m, e, periods=[P], flux=row[4])
        if not prep.folded:
            continue
        r = one(prep.t, prep.m, prep.e, P, prep.baseline)
        if r:
            rows.append({**r, "sample_id": sid, "cls": cls, "P0": P})
    df = pd.DataFrame(rows)
    if a.out:
        df.to_parquet(a.out)
    report(df)
    return 0


def report(df: pd.DataFrame) -> None:
    n = len(df)
    print(f"\n{n} objects, {df['cls'].nunique()} classes\n")
    print("                       median      mean     p90")
    for lab, col in [("theta_cat  (unoptimised)", "theta_cat"),
                     ("theta_ref  (min of 81)  ", "theta_ref"),
                     ("theta_cross(held-out)   ", "theta_cross")]:
        s = df[col].dropna()
        print(f"{lab}  {s.median():8.4f}  {s.mean():8.4f}  {s.quantile(.9):7.4f}")
    print()
    g_real = (df["theta_cat"] - df["theta_ref"])
    g_null = (df["theta_cat_null"] - df["theta_ref_null"])
    print(f"gain on REAL curves      median {g_real.median():.4f}   "
          f"mean {g_real.mean():.4f}   p90 {g_real.quantile(.9):.4f}")
    print(f"gain on PERMUTED (null)  median {g_null.median():.4f}   "
          f"mean {g_null.mean():.4f}   p90 {g_null.quantile(.9):.4f}")
    print(f"  -> selection bias is {100*g_null.median()/max(g_real.median(),1e-9):.1f}%"
          f" of the measured gain (median)")
    print(f"\nnull theta level: cat {df['theta_cat_null'].median():.4f}"
          f"  ref {df['theta_ref_null'].median():.4f}"
          f"  cross {df['theta_cross_null'].median():.4f}"
          f"   (1.0 = no periodicity)")

    def route(th):
        return np.where(th < s1.THETA_CLEAN, "clean",
                        np.where(th < s1.THETA_QUASI, "quasi", "complex"))
    r_ref, r_cat, r_cross = route(df["theta_ref"]), route(df["theta_cat"]), route(df["theta_cross"])
    print("\nrouting (theta_refined vs the two unoptimised alternatives)")
    print(pd.crosstab(pd.Series(r_ref, name="refined"),
                      pd.Series(r_cat, name="catalogue")))
    print()
    print(pd.crosstab(pd.Series(r_ref, name="refined"),
                      pd.Series(r_cross, name="cross-fit")))
    moved = (r_ref != r_cross).mean()
    print(f"\nrouting changes if we switch to the cross-fit theta: {100*moved:.2f}%")
    print("\nper-class median gain (real | null)")
    for c, d in df.groupby("cls"):
        gr = (d["theta_cat"] - d["theta_ref"]).median()
        gn = (d["theta_cat_null"] - d["theta_ref_null"]).median()
        print(f"  {c:10s} n={len(d):4d}   {gr:8.4f} | {gn:8.4f}")


if __name__ == "__main__":
    raise SystemExit(main())
