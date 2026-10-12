#!/usr/bin/env python3
"""How much does Stellingwerf theta depend on where the bin edges fall?

The partition into n_b bins has a free parameter nobody declares: the phase
origin.  A feature straddling an edge is split across two bins and inflates
both bins' WITHIN-bin variance; the same feature centred in a bin does not.
theta therefore has an arbitrary component, and because the local snap takes an
argmin over 81 trial periods -- each of which lands the edges somewhere
different -- that arbitrary component is aliased straight into P_ref.

This measures the spread over origins, and what averaging over 1440/n_b of them
does to (a) theta and (b) the period the snap actually returns.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from final_pipeline import bank, hygiene_switch, pdm  # noqa: E402

NBINS = (10, 50, 200)
DUTIES = (0.01, 0.03, 0.06, 0.15, 0.40)


def theta_at_origin(t, m, P, nbins, s, S):
    """theta with the bin edges shifted by s/(nbins*S) in phase."""
    mc = m - m.mean()
    var = float(m.var())
    ph = np.mod(np.mod(t, P) / P - s / (nbins * S), 1.0)
    b = np.minimum((ph * nbins).astype(np.int64), nbins - 1)
    n = np.bincount(b, minlength=nbins).astype(float)
    s1 = np.bincount(b, weights=mc, minlength=nbins)
    s2 = np.bincount(b, weights=mc * mc, minlength=nbins)
    u = n >= 2
    if not u.any():
        return np.nan
    return float((s2[u] - s1[u] ** 2 / n[u]).sum() / (n[u] - 1).sum() / var)


def snap_at_origin(t, m, P0, T, nbins, s, S):
    """P_ref from the 81-point snap, with the bin origin shifted by s."""
    Ps = pdm.refine_grid(P0, T)
    off = s / (nbins * S)
    th = np.array([theta_at_origin(t + off * P, m, P, nbins, 0, S) for P in Ps])
    if not np.isfinite(th).any():
        return np.nan
    return float(Ps[int(np.nanargmin(th))])


def synth(duty, P=2.3, n=6000, T=27.0, amp=0.25, noise=0.01, seed=0):
    rng = np.random.default_rng(seed)
    t = np.sort(rng.uniform(0, T, n))
    ph = np.mod(t, P) / P
    m = np.where(ph < duty, amp * (1 - np.abs(2 * ph / duty - 1)), 0.0)
    return t, m + rng.normal(0, noise, n), P, T


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-real", type=int, default=40)
    a = ap.parse_args(argv)

    print("=== synthetic: V eclipse at its TRUE period ===")
    print("theta over all bin origins, and the averaged value\n")
    print(f"{'n_b':>4} {'duty':>6} {'min':>8} {'max':>8} {'spread':>8} "
          f"{'spread/med':>10} {'averaged':>9} {'route flips':>12}")
    rows = []
    for nb in NBINS:
        S = pdm.n_align(nb)
        for d in DUTIES:
            t, m, P, T = synth(d)
            th = np.array([theta_at_origin(t, m, P, nb, s, S) for s in range(S)])
            avg = pdm.theta(t, m, P, nbins=nb)
            def route(x):
                return "clean" if x < 0.40 else ("quasi" if x < 0.70 else "cplx")
            flips = len({route(x) for x in th if np.isfinite(x)})
            sp = np.nanmax(th) - np.nanmin(th)
            print(f"{nb:>4} {d:>6.2f} {np.nanmin(th):>8.4f} {np.nanmax(th):>8.4f} "
                  f"{sp:>8.4f} {sp/np.nanmedian(th):>9.1%} {avg:>9.4f} "
                  f"{flips:>12}")
            rows.append(dict(nb=nb, duty=d, spread=sp, med=np.nanmedian(th),
                             avg=avg, routes=flips))

    print("\n=== does the origin change the PERIOD the snap returns? ===")
    print(f"{'n_b':>4} {'duty':>6} {'distinct P_ref':>15} {'worst |dP/P|':>14} "
          f"{'averaged P_ref err':>19}")
    for nb in NBINS:
        S = pdm.n_align(nb)
        step = max(1, S // 12)                    # 12 origins is enough to see it
        for d in DUTIES:
            t, m, P, T = synth(d)
            # the offset must exceed one grid step (~P^2/5T) or the
            # snap never moves and the test is vacuous
            P0 = P * 1.05
            got = [snap_at_origin(t, m, P0, T, nb, s, S) for s in range(0, S, step)]
            got = np.array([g for g in got if np.isfinite(g)])
            Pa = pdm.local_refine(t, m, P0, T, nbins=nb)[1]
            print(f"{nb:>4} {d:>6.2f} {len(np.unique(np.round(got, 9))):>15} "
                  f"{np.max(np.abs(got - P) / P):>13.2%} "
                  f"{abs(Pa - P) / P:>18.2%}")

    print(f"\n=== real curves (n={a.n_real}) ===")
    gt = bank.ground_truth(columns=["sample_id", "table5_type", "period"])
    gt = gt[np.isfinite(gt.period) & (gt.period > 0)].head(a.n_real * 3)
    sel = gt.sample(min(a.n_real, len(gt)), random_state=0)
    out = []
    for row, cls, P in zip(bank.iter_raw(list(sel.sample_id), flux=True),
                           sel.table5_type, sel.period):
        prep = hygiene_switch.prepare_lc(row[1], row[2], row[3],
                                         periods=[P], flux=row[4])
        if not prep.folded or prep.baseline / P < pdm.FOLD_MIN_CYCLES:
            continue
        for nb in (10, 50):
            S = pdm.n_align(nb)
            step = max(1, S // 16)
            th = np.array([theta_at_origin(prep.t, prep.m, P, nb, s, S)
                           for s in range(0, S, step)])
            out.append(dict(cls=cls, nb=nb, spread=np.nanmax(th) - np.nanmin(th),
                            med=np.nanmedian(th),
                            avg=pdm.theta(prep.t, prep.m, P, nbins=nb)))
    df = pd.DataFrame(out)
    if df.empty:
        print("  no foldable curves in the sample")
        return 0
    print(f"{'n_b':>4} {'median spread':>14} {'p90 spread':>11} {'max spread':>11}"
          f" {'median theta':>13}")
    for nb, d in df.groupby("nb"):
        print(f"{nb:>4} {d.spread.median():>14.4f} {d.spread.quantile(.9):>11.4f} "
              f"{d.spread.max():>11.4f} {d.med.median():>13.4f}")
    print("\nworst real curves by theta spread over bin origins (n_b=10)")
    d10 = df[df.nb == 10].nlargest(6, "spread")
    for _, r in d10.iterrows():
        print(f"  {r.cls:10s} spread {r.spread:.4f} on a median theta of "
              f"{r.med:.4f}  ({r.spread/r.med:.0%})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
