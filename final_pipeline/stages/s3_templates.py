#!/usr/bin/env python3
"""S3 — fit one template per template-source light curve.

`ztf_procedure.tex` §Templates.  Writes

    outputs/templates.h5              the shapes, float32 on a shared 200-grid
    outputs/templates_summary.parquet one row per object
    outputs/templates_summary.json    cohort accounting

Two implementation choices worth stating, both about reproducibility.

**The photometry comes from S1's stored reject manifest, not from re-running
PACE-T.**  `hygiene_rejects.parquet` records exactly which S0-cleaned cadences
were convicted, so S0 + that mask reproduces the S1 light curve bit for bit
(verified on 20/20 objects).  It is also six times cheaper.  Re-running the
cleaning here with the *refined* period would give a slightly different mask for
about 30% of objects -- a better phase model, but a light curve that no longer
matches the one the rest of the pipeline was built on, which trades an audit
trail for a marginal gain.

**There is no subsample, so there is no subsample seed.**  The spec caps the
fit at 4000 cadences (2048 on its GPU path, padded to a fixed width with a
validity mask) and draws them with `|hash(id)| mod 2^16` -- Python's `hash`,
which is salted per process, so the frozen pipeline's templates are not even
reproducible run to run.  Both problems dissolve together: the cap is a batched-
tensor constraint, not a statistical one, and neither fitter here needs it.  The
Fourier route reads the curve once into trigonometric moments and the GP route
aggregates onto phase cells, so both cost O(N) and every surviving cadence is
used.  This is the same decision S1 already made for the same reason.

`seed_of` survives only to give the GP's hyperparameter restarts a stable
per-object starting point; it no longer selects any data.

Run:
  python -m final_pipeline.stages.s3_templates --n-jobs 40
"""
from __future__ import annotations

import os

# BLAS threading must be pinned BEFORE numpy is imported.  Workers are forked,
# so a thread pool created in the parent is inherited already-sized: setting
# these inside the worker has no effect on a pool that already exists, and 40
# workers each opening a full-width pool oversubscribes the machine badly
# enough to make the GP fits an order of magnitude slower than running them one
# at a time.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from final_pipeline import bank, templates as T                    # noqa: E402
from final_pipeline.config import MIN_POINTS, OUTPUT_ROOT          # noqa: E402
from final_pipeline.hygiene import clean as s0_clean               # noqa: E402

S1_TABLE = OUTPUT_ROOT / "s1_refine.parquet"
REJECTS = OUTPUT_ROOT / "hygiene_rejects.parquet"
OUT_H5 = OUTPUT_ROOT / "templates.h5"
OUT_SUMMARY = OUTPUT_ROOT / "templates_summary.parquet"
OUT_JSON = OUTPUT_ROOT / "templates_summary.json"

_REJ: dict = {}


def seed_of(sid: str) -> int:
    """Deterministic replacement for `abs(hash(sid)) & 0xFFFF`."""
    return zlib.crc32(sid.encode()) & 0xFFFF


def _init(rej):
    global _REJ
    _REJ = rej


def fold_one(sid, P):
    """Spec step 1: hygiene, reduce time, fold.  EVERY surviving cadence folds.

    The spec subsamples to 4000 points (2048 on its GPU path, padded to a fixed
    width with a validity mask), and that cap is a batched-tensor constraint,
    not a statistical one.  Measured on this cohort it discarded 76% of the
    median light curve -- every object hit it.  Both fitters here cost O(N):
    the Fourier route reads the curve once into trigonometric moments, and the
    GP route aggregates onto phase cells.  So there is nothing to cap.
    """
    t, m, e = s0_clean(*bank.read_raw(sid))
    idx = _REJ.get(sid)
    if idx is not None and len(idx):
        keep = np.ones(t.size, bool)
        keep[idx] = False
        t, m, e = t[keep], m[keep], e[keep]
    if t.size < MIN_POINTS or not (np.isfinite(P) and P > 0):
        return None
    ph = ((t - t[0]) % P) / P
    return t, m, e, ph


def one(arg):
    sid, cls, P = arg
    got = fold_one(sid, P)
    if got is None:
        return None
    t, m, e, ph = got
    sig = T.real_sigma(ph, m)

    if m.size < T.SPARSE_N:                                  # spec step 4, empty here
        try:
            from supersmoother import SuperSmoother
            sm = SuperSmoother(period=1.0)
            sm.fit(ph, m, np.clip(e, 1e-3, None))
            tmpl, name, npar, cv = sm.predict(T.GRID), "supersmoother", 10, np.nan
        except Exception:
            tmpl, name, npar, cv = T.binned_template(ph, m), "binned", 40, np.nan
    else:
        cvs, tmpls = T.fourier_cv_and_fit(ph, m, sig)
        finite = {k: v for k, v in cvs.items() if np.isfinite(v)}
        if finite:
            k = min(finite, key=finite.get)
            tmpl, name, npar, cv = tmpls[k], f"fourier{k}", 2 * k + 1, finite[k]
        else:
            tmpl, name, npar, cv = tmpls[2], "fourier2", 5, np.nan
        if cls in T.GP_CLASSES:
            cv_gp = T.gp_cv(ph, m, sig, seed=seed_of(sid))
            if np.isfinite(cv_gp) and (not np.isfinite(cv) or cv_gp < cv):
                try:
                    tmpl, name, npar, cv = (
                        T.gp_predict(ph, m, sig, T.GRID, seed=seed_of(sid)),
                        "gp", 10, cv_gp)
                except Exception:
                    pass

    q = T.score(ph, m, tmpl, sig, npar)
    if q.chi2_red > T.CHI2_MAX or q.coverage < T.COV_MIN:     # spec step 5 fallback
        b = T.binned_template(ph, m)
        qb = T.score(ph, m, b, sig, T.FALLBACK_BINS)
        if qb.chi2_red < q.chi2_red and qb.coverage >= T.COV_MIN:
            tmpl, name, npar, q = b, "binned", T.FALLBACK_BINS, qb

    return dict(sample_id=sid, cls=cls, P_refined=float(P), n_points=int(m.size),
                sigma_real=sig, fitter=name, n_params=int(npar),
                block_cv=float(cv) if np.isfinite(cv) else np.nan,
                chi2_red=q.chi2_red, phase_coverage=q.coverage,
                amplitude=q.amplitude, amp_range=q.amp_range,
                amp_norm=q.amp_norm,
                template_snr=q.snr, m0=q.m0, qc_pass=q.qc_pass,
                shape=T.normalise(tmpl, q.amp_norm),
                # Stored RELATIVE to the object's zero point.  TESS magnitudes
                # here are instrumental (-2.5 log10 flux, so ~ -11), while a
                # template amplitude is ~6e-3 mag.  float32 has 9.5e-7 of
                # absolute resolution at 11, so storing the absolute template
                # and differencing it later loses 1.6e-4 of relative precision
                # on a median object and 1.1e-3 on the faintest -- measured, by
                # recomputing the shape from the stored array and comparing it
                # against a fresh float64 fit.  Subtracting m0 first puts the
                # stored values at the amplitude scale, where float32 is exact
                # to ~1e-9.  Absolute magnitudes are `template_rel + m0`.
                template_rel=(tmpl - q.m0).astype(np.float32))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", type=Path, default=S1_TABLE)
    ap.add_argument("--n-jobs", type=int, default=40)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-h5", type=Path, default=OUT_H5)
    ap.add_argument("--out-parquet", type=Path, default=OUT_SUMMARY)
    # Overridable like the other two.  It was not, which meant any --limit run
    # silently overwrote the cohort summary with a 500-object one while leaving
    # the h5 and parquet untouched -- an inconsistency nothing would have caught.
    ap.add_argument("--out-json", type=Path, default=OUT_JSON)
    a = ap.parse_args(argv)

    t0 = time.time()
    df = pd.read_parquet(a.parquet)
    src = df[df.template_source].copy()
    if a.limit:
        src = src.sample(min(a.limit, len(src)), random_state=a.seed)
    src = src.sort_values("sample_id").reset_index(drop=True)     # spec: id order

    rej = (pd.read_parquet(REJECTS).groupby("sample_id")
           .clean_index.apply(lambda v: v.to_numpy()).to_dict())
    jobs = list(zip(src.sample_id, src.cls, src.P_refined))
    print(f"{len(jobs)} template-source curves, {a.n_jobs} workers", flush=True)

    rows = []
    with ProcessPoolExecutor(max_workers=a.n_jobs, initializer=_init,
                             initargs=(rej,)) as ex:
        for i, r in enumerate(ex.map(one, jobs, chunksize=8)):
            if r is not None:
                rows.append(r)
            if (i + 1) % 5000 == 0:
                print(f"  {i+1}/{len(jobs)}  {time.time()-t0:.0f}s", flush=True)

    shapes = np.stack([r.pop("shape") for r in rows])
    mags = np.stack([r.pop("template_rel") for r in rows])
    meta = pd.DataFrame(rows)

    a.out_h5.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(a.out_h5, "w") as f:
        f.create_dataset("phase_grid", data=T.GRID.astype(np.float32))
        f.create_dataset("shape", data=shapes, compression="lzf")
        f.create_dataset("template_rel", data=mags, compression="lzf")
        f.create_dataset("sample_id",
                         data=np.array(meta.sample_id, dtype=h5py.string_dtype()))
        f.create_dataset("cls", data=np.array(meta.cls, dtype=h5py.string_dtype()))
        f.create_dataset("fitter",
                         data=np.array(meta.fitter, dtype=h5py.string_dtype()))
        for c in ("qc_pass", "n_params", "n_points", "P_refined", "sigma_real",
                  "block_cv", "chi2_red", "phase_coverage", "amplitude",
                  "amp_range", "amp_norm", "template_snr", "m0"):
            f.create_dataset(c, data=meta[c].to_numpy())
        f.attrs["n_total"] = len(meta)
        f.attrs["n_qc_pass"] = int(meta.qc_pass.sum())
        f.attrs["grid_n"] = T.GRID_N
        f.attrs["shape_normaliser"] = ("Q99.5-Q0.5 of the template; see "
                                       "templates.norm_amplitude")
        f.attrs["template_rel"] = "template minus m0; absolute = template_rel + m0"
    meta.to_parquet(a.out_parquet, index=False)

    summary = {
        "n_template_source": int(len(jobs)), "n_fitted": int(len(meta)),
        "n_qc_pass": int(meta.qc_pass.sum()),
        "qc_fail_reasons": {
            "snr<3": int((meta.template_snr < T.SNR_FLOOR).sum()),
            "coverage<0.80": int((meta.phase_coverage < T.COV_MIN).sum()),
            "chi2_red>5": int((meta.chi2_red > T.CHI2_MAX).sum()),
        },
        "fitters": meta.fitter.value_counts().to_dict(),
        "sigma_real_median": float(meta.sigma_real.median()),
        "seconds": round(time.time() - t0, 1),
    }
    a.out_json.write_text(json.dumps(summary, indent=2))

    print("\n### fitter chosen, by class")
    ct = pd.crosstab(meta.cls, meta.fitter.str.replace(r"\d+$", "", regex=True),
                     normalize="index") * 100
    print(ct.round(1).to_string())
    print("\n### qc_pass rate by class")
    print((meta.groupby("cls").qc_pass.agg(["size", "mean"])
           .assign(mean=lambda d: (100 * d["mean"]).round(1))).to_string())
    print("\n" + json.dumps(summary, indent=2))
    print(f"\n-> {a.out_h5}\n-> {a.out_parquet}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
