#!/usr/bin/env python3
"""S2 — build the per-class characterization table.

Reads `s1_refine.parquet` and the bank; writes

    outputs/char_table.parquet     one row per class, eleven rows
    outputs/char_priors.npz        the stored log-P samples and bandwidths
    outputs/char_summary.json      population accounting and the deviations

The priors are stored as arrays in a single `.npz` rather than pickled scipy
objects: the spec says to store the sample and rebuild the density at draw time,
and a pickled estimator would bind the artifact to one scipy version.

Run:
  python -m final_pipeline.stages.s2_characterize --n-jobs 30
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from final_pipeline import bank, char                          # noqa: E402
from final_pipeline.config import OUTPUT_ROOT                  # noqa: E402
from final_pipeline.hygiene import clean as s0_clean           # noqa: E402

S1_TABLE = OUTPUT_ROOT / "s1_refine.parquet"
TEMPLATES_H5 = OUTPUT_ROOT / "templates.h5"
CHAR_TABLE = OUTPUT_ROOT / "char_table.parquet"
CHAR_PRIORS = OUTPUT_ROOT / "char_priors.npz"
CHAR_SUMMARY = OUTPUT_ROOT / "char_summary.json"


def _outlier_one(sid):
    try:
        t, m, e = s0_clean(*bank.read_raw(sid))
    except Exception:
        return np.nan
    return char.outlier_frac(t, m)


def outlier_rates(df, n_jobs, n_sample=char.N_OUTLIER_SAMPLE, seed=0):
    """Per-class glitch rate, over up to `n_sample` training members each.

    The class mean is kept for reference, but it is not a description of any
    real curve and must not be injected as though it were.  The per-object rate
    is violently right-skewed -- measured over 600 curves per class, 76.6% of
    real HADS and 57.0% of real EW have NO glitches at all, while the worst
    curves have half their cadences flagged, and the mean sits 10-16x above the
    median for EB, RRcd and Cepheids.  Injecting the mean into every synthetic
    curve replaces "mostly clean, a few catastrophic" with "everything is
    uniformly a bit broken".  That is a different population with a different
    residual distribution, and it is what drove synthetic RRab to excess
    kurtosis 252 against a real 7.1.

    So the whole sample is returned and stored, and S5 draws a rate per curve
    from it -- the treatment `real_noise_ratio` already gives the donor noise
    and `period_prior` the periods.  That preserves the class mean, the fraction
    of clean curves, and the pathological tail together.
    """
    rng = np.random.default_rng(seed)
    picks, owner = [], []
    for c, grp in df[df.train_member].groupby("cls"):
        ids = grp.sample_id.values
        take = ids[rng.permutation(ids.size)[:n_sample]]
        picks += list(take)
        owner += [c] * take.size
    with ProcessPoolExecutor(max_workers=n_jobs) as ex:
        vals = list(ex.map(_outlier_one, picks, chunksize=4))
    out = pd.DataFrame({"cls": owner, "f": vals}).dropna()
    return (out.groupby("cls").f.mean().to_dict(),
            out.groupby("cls").size().to_dict(),
            {c: np.sort(g.f.values) for c, g in out.groupby("cls")})


def template_skews(path=TEMPLATES_H5):
    """Per-class fold asymmetry (spec step 6), from the paintable S3 templates.

    Returns `{cls: (median, iqr)}`, or `{}` if S3 has not run.  Only ever read
    from THIS pipeline's templates: the frozen pipeline's were fitted on
    5-sigma-MAD-clipped photometry, which empties the eclipse window of 12% of
    EA and 16% of EB outright (S3_TEMPLATES.md), so an eclipser asymmetry read
    off them would be measuring the clip's extrapolation rather than the star.

    The population is `calibrate.template_pool`, the SAME predicate the
    generator paints from, and not `qc_pass`.  `asym_med` becomes `a_c`, the
    scale of the warp kappa, so it is a product parameter and not a diagnostic:
    measuring it on one set of templates while painting another is the defect
    `template_pool`'s docstring describes, in a second place.  It matters most
    for the class the two predicates disagree about most.  `qc_pass` scores the
    SPEC's amplitude, `Q97.5 - Q2.5`, which hides a narrow eclipse inside its
    own 2.5% tail, so it fails EA's DEEPEST templates -- exactly the ones whose
    asymmetry an eclipser's warp should be estimated from.  Measured, moving to
    the paintable pool shifts `asym_med` by at most 0.01 (EA 0.015 -> 0.020,
    GCAS and YSO -0.010, six classes unmoved), which is one to two steps of
    this estimator's own 0.005 grid.  Small, but there is now one predicate.
    """
    # Taking the paintable pool makes this stage depend on S3 AND on S4's
    # hold-out, so on a clean run S2 is revisited after both.  That is the same
    # order the knobs already need and is asserted here rather than discovered
    # as a FileNotFoundError three stages later.
    need = [Path(path), OUTPUT_ROOT / "holdout.parquet"]
    if not all(p.exists() for p in need):
        return {}
    import h5py
    from final_pipeline import calibrate as C
    with h5py.File(path, "r") as f:
        grid = f["phase_grid"][:]
        tmpl = f["template_rel"][:]
        cls = f["cls"].asstr()[:]
        sid = f["sample_id"].asstr()[:]
    paintable = C.template_mask_for(sid)
    out = {}
    for c in np.unique(cls):
        sel = (cls == c) & paintable
        if not sel.any():
            continue
        v = np.array([char.template_skew(t, grid) for t in tmpl[sel]])
        v = v[np.isfinite(v)]
        if v.size:
            out[str(c)] = (float(np.median(v)),
                           float(np.percentile(v, 75) - np.percentile(v, 25)),
                           int(v.size))
    return out


def build(df, n_jobs=30, snr_column="snr_amp"):
    keep = char.prior_mask(df, snr_column)
    prior = df[keep]
    classes = sorted(c for c in df.cls.unique() if c not in char.DROP_CLASS)

    rates, n_rate, of_samples = outlier_rates(
        df[~df.cls.isin(char.DROP_CLASS)], n_jobs)
    skew = template_skews()

    rows, store = [], {}
    for c in classes:
        sub = prior[prior.cls == c]
        pp = char.period_prior(sub.P_refined.values)
        ap = char.ap_relation(sub.P_refined.values, sub.amplitude.values)
        ap_spec = char.ap_relation(sub.P_refined.values,
                                   sub.amplitude_q95q5.values)
        store[f"{c}/logP"] = pp.logP
        store[f"{c}/bw"] = np.array([pp.bandwidth])
        store[f"{c}/outlier_frac"] = of_samples.get(c, np.zeros(0))

        def med(col):
            v = sub[col].values
            v = v[np.isfinite(v)]
            return (float(np.median(v)), float(np.percentile(v, 25)),
                    float(np.percentile(v, 75))) if v.size else (np.nan,) * 3

        th, th25, th75 = med("theta_refined")
        thx, _, _ = med("theta_cross")
        thf, _, _ = med("theta_fine")

        tm = df[(df.cls == c) & df.train_member]
        part = (float((tm.periodicity_type == "partial_coverage").mean())
                if len(tm) else 0.0)

        rows.append(dict(
            cls=c, n_prior=pp.n, n_train=int(len(tm)), prior_kind=pp.kind,
            logP_p10=pp.p10, logP_p50=pp.p50, logP_p90=pp.p90,
            kde_bandwidth=pp.bandwidth,
            ap_slope=ap.slope, ap_intercept=ap.intercept, ap_scatter=ap.scatter,
            ap_logP_lo=ap.logP_lo, ap_logP_hi=ap.logP_hi,
            ap_slope_q95q5=ap_spec.slope, ap_intercept_q95q5=ap_spec.intercept,
            ap_scatter_q95q5=ap_spec.scatter,
            theta_med=th, theta_p25=th25, theta_p75=th75,
            theta_cross_med=thx, theta_fine_med=thf,
            partial_frac=part,
            outlier_frac=float(rates.get(c, 0.005)),
            n_outlier_sample=int(n_rate.get(c, 0)),
            two_freq=bool(c in char.PULSATORS_2FREQ),
            # spec step 6, from this pipeline's own S3 templates
            asym_med=skew.get(c, (np.nan,) * 3)[0],
            asym_iqr=skew.get(c, (np.nan,) * 3)[1],
            n_asym=skew.get(c, (np.nan, np.nan, 0))[2],
            asym_source=("S3 templates (paintable pool)" if c in skew
                         else "unavailable: run stages/s3_templates.py"),
            # step 8 leaves the paint knobs for the S5 calibration by design.
            # All five are DECLARED here so the schema is complete before the
            # scan runs -- `phase_drift`, `beat_scale` and `red_tau_frac` used
            # to be conjured by S5's write-back, which meant the table's columns
            # depended on whether a calibration had happened yet.
            drift_amp=np.nan, red_frac=np.nan, phase_drift=np.nan,
            beat_scale=np.nan, red_tau_frac=np.nan,
            amod_kind=char.AMOD_KIND_UNSET, knob_het=np.nan,
        ))
    return pd.DataFrame(rows).sort_values("cls").reset_index(drop=True), store, keep


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", type=Path, default=S1_TABLE)
    ap.add_argument("--n-jobs", type=int, default=30)
    ap.add_argument("--only-outliers", action="store_true",
                    help="recompute ONLY the per-object glitch-rate sample and "
                         "merge it into char_priors.npz / char_table.parquet, "
                         "leaving theta_med and the priors untouched -- for "
                         "adding the sample to an existing characterization "
                         "without re-deriving the targets the calibration is "
                         "already pinned to")
    ap.add_argument("--snr-column", default="snr_amp",
                    choices=("snr_amp", "snr_raw"),
                    help="snr_raw reproduces the spec's detection gate; see "
                         "char.py for why it is not the default")
    a = ap.parse_args(argv)

    t0 = time.time()
    df = pd.read_parquet(a.parquet)

    if a.only_outliers:
        rates, n_rate, of_samples = outlier_rates(
            df[~df.cls.isin(char.DROP_CLASS)], a.n_jobs)
        store = dict(np.load(CHAR_PRIORS, allow_pickle=True))
        ct = pd.read_parquet(CHAR_TABLE)
        for c, v in of_samples.items():
            store[f"{c}/outlier_frac"] = v
        ct["outlier_frac"] = ct.cls.map(rates).astype(float)
        ct["n_outlier_sample"] = ct.cls.map(n_rate).astype("Int64")
        np.savez_compressed(CHAR_PRIORS, **store)
        ct.to_parquet(CHAR_TABLE, index=False)
        for c in sorted(of_samples):
            v = of_samples[c]
            print(f"  {c:10s} n={v.size:5d} mean={v.mean():.4f} "
                  f"median={np.median(v):.4f} zero={np.mean(v <= 0):6.1%} "
                  f"max={v.max():.3f}")
        print(f"\n-> merged the glitch-rate sample into {CHAR_PRIORS.name} "
              f"and {CHAR_TABLE.name}  [{time.time() - t0:.0f}s]")
        return 0

    ct, store, keep = build(df, a.n_jobs, a.snr_column)

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    ct.to_parquet(CHAR_TABLE, index=False)
    np.savez_compressed(CHAR_PRIORS, **store)

    nonuv = df[~df.cls.isin(char.DROP_CLASS)]
    spec_gate = int(char.prior_mask(df, "snr_raw").sum())
    summary = {
        "n_cohort": int(len(df)), "n_non_uv": int(len(nonuv)),
        "n_prior": int(keep.sum()),
        "n_prior_under_spec_snr_gate": spec_gate,
        "n_kept_by_snr_amp_that_snr_raw_drops": int(keep.sum()) - spec_gate,
        "n_half_flagged_eclipsers_kept":
            int((df[keep].alias_suggest == "half").sum()),
        "n_partial_train": int((nonuv.train_member
                                & (nonuv.periodicity_type == "partial_coverage")).sum()),
        "classes": int(len(ct)),
        "blocked": {"drift_amp/red_frac/phase_drift/beat_scale/red_tau_frac":
                    "S5 calibration (by design)"},
        "n_classes_with_asym": int(ct.asym_med.notna().sum()),
        "deviations": {
            "detection_gate": f"snr_amp>=3 (spec: snr_raw>=3); "
                              f"{int(keep.sum()) - spec_gate} objects differ",
            "amplitude": "multiscale (spec: Q95-Q5); both A|P fits stored",
            "foldability": "2.5 cycles (spec: 1.5), which raises partial_frac",
        },
        "seconds": round(time.time() - t0, 1),
    }
    CHAR_SUMMARY.write_text(json.dumps(summary, indent=2))

    pd.set_option("display.width", 220, "display.max_columns", 40)
    print(ct[["cls", "n_prior", "n_train", "logP_p10", "logP_p50", "logP_p90",
              "ap_slope", "ap_scatter", "theta_med", "partial_frac",
              "outlier_frac", "asym_med", "two_freq"]].to_string(index=False,
                                                     float_format=lambda v: f"{v:9.4f}"))
    print("\n" + json.dumps(summary, indent=2))
    print(f"\n-> {CHAR_TABLE}\n-> {CHAR_PRIORS}\n-> {CHAR_SUMMARY}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
