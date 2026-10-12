"""The whole S3 model-selection ladder, per object, under three scoring rules.

S3 stores only the WINNING fitter's blocked-CV score, which is enough to build
templates but not to show why the winner won.  This bench re-runs the ladder on
a class-stratified sample and keeps every score, so the selection can be
inspected rather than trusted:

  cv_block_<o>    blocked-TIME 5-fold CV at Fourier order o (what S3 uses)
  cv_block_gp     the same for the periodic GP, on the same held-out cadences
  cv_inter_<o>    5-fold CV with INTERLEAVED folds (cadence i -> fold i mod 5):
                  every held-out point has trained neighbours a cadence away, so
                  this is the leaky variant the blocked rule replaces
  bic_real_<o>    BIC with residuals in units of sigma_real
  bic_err_<o>     BIC with residuals in units of the formal PDCSAP magerr

and the per-object `sigma_real / median(magerr)`.  The GP is scored for every
class, not only the GP_CLASSES S3 offers it to, so its loss on eclipsers is a
measurement rather than an assumption.

    python -m final_pipeline.bench.template_cv_ladder --per-class 120 --n-jobs 24
"""
from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from final_pipeline import templates as T
from final_pipeline.config import OUTPUT_ROOT
from final_pipeline.stages.s3_templates import fold_one, seed_of

OUT = OUTPUT_ROOT / "template_cv_ladder.parquet"


def fourier_cv(ph, m, sig, fid, orders=T.ORDERS, kf=T.KF, ridge=T.RIDGE):
    """`templates.fourier_cv_and_fit`'s CV, with the fold assignment exposed."""
    C, S, A, B, cnt_k, yy = T.trig_moments(ph, m, fid, kf, max(orders))
    out = {}
    for o in orders:
        P = 2 * o + 1
        eye = ridge * np.eye(P)
        sq = cnt = 0.0
        for k in range(kf):
            keep = [j for j in range(kf) if j != k]
            G, g = T._assemble(C[keep].sum(0), S[keep].sum(0), A[keep].sum(0),
                               B[keep].sum(0), float(cnt_k[keep].sum()), o)
            coef = np.linalg.solve(G + eye, g)
            Gt, gt = T._assemble(C[k], S[k], A[k], B[k], float(cnt_k[k]), o)
            sq += float(yy[k] - 2.0 * coef @ gt + coef @ Gt @ coef)
            cnt += float(cnt_k[k])
        out[o] = sq / (cnt * sig * sig)
    return out


def full_rss(ph, m, orders=T.ORDERS, ridge=T.RIDGE):
    """Full-data residual sum of squares at every order (for BIC)."""
    fid = np.zeros(m.size, np.int64)
    C, S, A, B, n, yy = T.trig_moments(ph, m, fid, 1, max(orders))
    out = {}
    for o in orders:
        G, g = T._assemble(C[0], S[0], A[0], B[0], float(n[0]), o)
        coef = np.linalg.solve(G + ridge * np.eye(2 * o + 1), g)
        out[o] = float(yy[0] - 2.0 * coef @ g + coef @ G @ coef)
    return out


def one(arg):
    sid, cls, P = arg
    got = fold_one(sid, P)
    if got is None:
        return None
    t, m, e, ph = got
    if m.size < T.SPARSE_N:
        return None
    sig = T.real_sigma(ph, m)
    emed = float(np.median(e))
    row = dict(sample_id=sid, cls=cls, n=int(m.size), sigma_real=sig,
               magerr=emed, sig_ratio=sig / emed if emed > 0 else np.nan)
    blk = fourier_cv(ph, m, sig, T.block_ids(m.size))
    itl = fourier_cv(ph, m, sig, np.arange(m.size) % T.KF)
    rss = full_rss(ph, m)
    for o in T.ORDERS:
        k = 2 * o + 1
        row[f"cv_block_{o}"] = blk[o]
        row[f"cv_inter_{o}"] = itl[o]
        row[f"bic_real_{o}"] = rss[o] / sig ** 2 + k * np.log(m.size)
        row[f"bic_err_{o}"] = (rss[o] / emed ** 2 + k * np.log(m.size)
                               if emed > 0 else np.nan)
    try:
        row["cv_block_gp"] = T.gp_cv(ph, m, sig, seed=seed_of(sid))
    except Exception:
        row["cv_block_gp"] = np.nan
    return row


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=120)
    ap.add_argument("--n-jobs", type=int, default=24)
    ap.add_argument("--seed", type=int, default=3)
    a = ap.parse_args(argv)
    ts = pd.read_parquet(OUTPUT_ROOT / "templates_summary.parquet")
    ts = ts[ts.cls != "UV"]
    pick = (ts.groupby("cls", group_keys=False)
            .apply(lambda g: g.sample(min(len(g), a.per_class),
                                      random_state=a.seed)))
    jobs = list(zip(pick.sample_id, pick.cls, pick.P_refined))
    t0 = time.time()
    with ProcessPoolExecutor(a.n_jobs) as ex:
        rows = [r for r in ex.map(one, jobs, chunksize=2) if r is not None]
    df = pd.DataFrame(rows).merge(
        ts[["sample_id", "fitter", "qc_pass"]], on="sample_id", how="left")
    df.to_parquet(OUT, index=False)
    print(f"{len(df):,} objects in {time.time()-t0:.0f}s -> {OUT}")

    cols = [f"cv_block_{o}" for o in T.ORDERS] + ["cv_block_gp"]
    print("\nmedian blocked CV (units of sigma_real^2), by class")
    print(df.groupby("cls")[cols].median().round(3).to_string())
    best_blk = df[[f"cv_block_{o}" for o in T.ORDERS]].idxmin(1).str.split("_").str[-1]
    best_itl = df[[f"cv_inter_{o}" for o in T.ORDERS]].idxmin(1).str.split("_").str[-1]
    best_be = df[[f"bic_err_{o}" for o in T.ORDERS]].idxmin(1).str.split("_").str[-1]
    best_br = df[[f"bic_real_{o}" for o in T.ORDERS]].idxmin(1).str.split("_").str[-1]
    print("\nchosen order: blocked CV / interleaved CV / BIC(sigma_real) / BIC(magerr)")
    for nm, s in (("blocked", best_blk), ("interleaved", best_itl),
                  ("bic_real", best_br), ("bic_magerr", best_be)):
        print(f"  {nm:12s}", s.astype(int).value_counts(normalize=True)
              .sort_index().round(3).to_dict())
    print("\nsigma_real / median(magerr), by class")
    print(df.groupby("cls").sig_ratio.median().round(2).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
