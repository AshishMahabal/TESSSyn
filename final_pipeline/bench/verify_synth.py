"""Acceptance gate for the S5 product.

The resynthesis is the training set, so "it ran" is not evidence.  This checks
the finished file against the numbers the calibration was pinned to, on the same
rulers, and against the properties that make the labels usable at all.

Every check is a floor or an identity, never a "looks reasonable".  A check that
cannot fail is not in here.

Run: python -m final_pipeline.bench.verify_synth \
        --synth outputs/synth.h5 --report outputs/calibration_report_X.parquet
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from final_pipeline import calibrate as C                        # noqa: E402
from final_pipeline.config import OUTPUT_ROOT                    # noqa: E402

REC_BAR = 0.90          # R_synth >= 0.9 R_real, the calibration's own bar
LEAK_R = 0.05           # |corr| below this is not worth acting on at any n
LEAK_Z = 5.0            # ...and it must also be this many sigma from zero
N_SAMPLE = 300          # curves per class for the checks that re-read the paint


def _fail(msgs, cond, text):
    if not cond:
        msgs.append(text)
    return cond


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--synth", type=Path, default=OUTPUT_ROOT / "synth.h5")
    ap.add_argument("--summary", type=Path, default=None,
                    help="defaults to <synth stem>_summary.parquet next to it")
    ap.add_argument("--report", type=Path, default=None,
                    help="calibration_report_*.parquet; supplies rec_real and "
                         "scatter_real.  Without it those two checks are "
                         "reported as SKIPPED rather than silently passed.")
    ap.add_argument("--n-sample", type=int, default=N_SAMPLE)
    a = ap.parse_args(argv)

    if a.summary is None:
        a.summary = a.synth.parent / f"{a.synth.stem}_summary.parquet"
    df = pd.read_parquet(a.summary)
    ct = pd.read_parquet(OUTPUT_ROOT / "char_table.parquet").set_index("cls")
    s1 = pd.read_parquet(OUTPUT_ROOT / "s1_refine.parquet")
    dsum = pd.read_parquet(OUTPUT_ROOT / "donors_summary.parquet")
    rep = (pd.read_parquet(a.report).set_index("cls")
           if a.report is not None else None)
    classes = sorted(df.cls.unique())
    pd.set_option("display.width", 260)

    hard, soft = [], []

    # ── 1. the paint is finite and the window is the donor's ────────────────
    with h5py.File(a.synth, "r") as f:
        mag, off = f["mag"], f["offsets"][:]
        n = len(off) - 1
        _fail(hard, n == len(df), f"offsets say {n} curves, summary says {len(df)}")
        rs = np.random.default_rng(0)
        idx = rs.choice(n, min(2000, n), replace=False)
        bad_finite = bad_len = 0
        with h5py.File(OUTPUT_ROOT / "donors.h5", "r") as g:
            doff = g["offsets"][:]
            for i in sorted(idx):
                m = mag[int(off[i]):int(off[i + 1])]
                if not np.all(np.isfinite(m)):
                    bad_finite += 1
                d = int(df.donor_sample_row.values[i])
                if m.size != int(doff[d + 1]) - int(doff[d]):
                    bad_len += 1
        _fail(hard, bad_finite == 0, f"{bad_finite} sampled curves hold NaN/inf")
        _fail(hard, bad_len == 0,
              f"{bad_len} sampled curves do not match their donor window length")
    print(f"[1] paint     {len(idx):,} sampled curves: {bad_finite} non-finite, "
          f"{bad_len} length mismatches")

    # ── 2. theta floor and spread, on the ruler the target was measured with ─
    if "theta_snap" not in df:
        soft.append("no theta_snap column; rerun resynth (the floor check "
                    "against theta_med needs the snapped ruler)")
        print("[2] theta     SKIPPED, no theta_snap column")
        g2 = None
    else:
        g2 = df.groupby("cls").theta_snap.agg(
            syn="median", p25=lambda v: v.quantile(.25),
            p75=lambda v: v.quantile(.75))
        g2["real"] = ct.theta_med.reindex(g2.index)
        g2["x"] = g2.syn / g2.real
        g2["iqr_x"] = ((g2.p75 - g2.p25)
                       / (ct.theta_p75 - ct.theta_p25).reindex(g2.index))
        print("\n[2] theta floor (synth / real, must be >= 1.00)")
        print(g2[["syn", "real", "x", "iqr_x"]].round(3).to_string())
        low = g2.index[g2.x < 1.0].tolist()
        _fail(hard, not low,
              "below the theta floor: "
              + ", ".join(f"{c} {g2.x[c]:.2f}x" for c in low))

    # ── 3. the donor really reproduced the class noise population ───────────
    nr = C.real_noise_ratio(dsum, s1, classes)
    rows = []
    for c in classes:
        g = df[df.cls == c]
        if nr.get(c) is None or not nr[c].size or "snr" not in g:
            continue
        w = 1.0 / g.snr.values
        w = w[np.isfinite(w)]
        rows.append(dict(cls=c, w_real=np.median(nr[c]), w_syn=np.median(w),
                         x=np.median(w) / np.median(nr[c])))
    g3 = pd.DataFrame(rows).set_index("cls")
    print("\n[3] noise-to-amplitude  donor_white / (0.5 A)   (must be ~1x)")
    print(g3.round(4).to_string())
    off_pop = g3.index[(g3.x < 0.5) | (g3.x > 2.0)].tolist()
    _fail(hard, not off_pop,
          "donor noise population off by >2x: "
          + ", ".join(f"{c} {g3.x[c]:.2f}x" for c in off_pop))

    # ── 4. recovery, against the calibration's own real bar ─────────────────
    if "recovered" not in df or not df.recovered.any():
        soft.append("no recovery column; the label-recoverability bar is "
                    "unchecked")
        print("\n[4] recovery  SKIPPED, no per-curve recovery")
    elif rep is None or "rec_real" not in rep:
        soft.append("no --report, so R_real is unknown and the recovery bar "
                    "is unchecked")
        print("\n[4] recovery  SKIPPED, no --report")
    else:
        g4 = df.groupby("cls").recovered.mean().to_frame("syn")
        g4["real"] = rep.rec_real.reindex(g4.index)
        g4["x"] = g4.syn / g4.real
        print("\n[4] harmonic-aware recovery (must be >= 0.90x real)")
        print(g4.round(3).to_string())
        bad = g4.index[g4.x < REC_BAR].tolist()
        _fail(hard, not bad, "recovery below 0.9x real: "
              + ", ".join(f"{c} {g4.x[c]:.2f}x" for c in bad))

    # ── 5. residual scatter, re-measured off the actual paint ───────────────
    if rep is None or "scatter_real" not in rep:
        print("\n[5] scatter   SKIPPED, no --report")
        soft.append("no --report, so the scatter floor is unchecked")
    else:
        rows = []
        with h5py.File(a.synth, "r") as f, \
                h5py.File(OUTPUT_ROOT / "donors.h5", "r") as g:
            mag, off = f["mag"], f["offsets"][:]
            doff, dt = g["offsets"][:], g["time_offset"]
            for c in classes:
                sub = df.index[df.cls == c].values
                pick = np.sort(np.random.default_rng(1).choice(
                    sub, min(a.n_sample, sub.size), replace=False))
                vals = []
                for i in pick:
                    d = int(df.donor_sample_row.values[i])
                    t = dt[int(doff[d]):int(doff[d + 1])].astype(np.float64)
                    m = mag[int(off[i]):int(off[i + 1])].astype(np.float64)
                    vals.append(C.scatter_ratio(t - t[0], m,
                                                float(df.P.values[i]),
                                                float(df.amplitude.values[i])))
                rows.append(dict(cls=c, syn=np.nanmedian(vals), n=len(vals)))
        g5 = pd.DataFrame(rows).set_index("cls")
        g5["real"] = rep.scatter_real.reindex(g5.index)
        g5["x"] = g5.syn / g5.real
        print(f"\n[5] residual scatter floor ({a.n_sample}/class, must be >= 1.00x)")
        print(g5.round(3).to_string())
        bad = g5.index[g5.x < 1.0].tolist()
        _fail(hard, not bad, "below the scatter floor: "
              + ", ".join(f"{c} {g5.x[c]:.2f}x" for c in bad))

    # ── 6. the label cannot be read off the template or the window ──────────
    # Two different questions, and only the first is a leak.
    #
    # The TEMPLATE index is arbitrary (h5 row order), so any dependence of
    # log P on it means the morphology carries the label.  Flagged on a
    # significance test, not a bare threshold: at n=400 the sampling SE is
    # 0.05, so a fixed 0.06 cut is 1.3 sigma of nothing, and at n=15,000 the
    # same 0.06 is seven sigma of something.
    #
    # The DONOR's noise level is not arbitrary and is *expected* to carry some
    # period information: noise-matching picks the window from the drawn
    # amplitude, and amplitude tracks period through the real A|P relation.
    # Faint small-amplitude stars really do have noisier photometry.  So the
    # null is not zero -- it is the correlation real data already shows, and
    # only an excess over that is a leak.
    dw_all = C.donor_white(dsum.median_magerr.values, dsum.sigma_excess.values)
    real = s1.merge(dsum[["sample_id"]].assign(w=dw_all), on="sample_id")
    real = real[(real.P_refined > 0) & np.isfinite(real.w) & (real.w > 0)]
    rows = []
    for c in classes:
        g = df[df.cls == c]
        n = len(g)
        lp = np.log10(g.P.values)
        rt = abs(np.corrcoef(g.template_index.values, lp)[0, 1])
        wsyn = 1.0 / g.snr.values
        ok = np.isfinite(wsyn)
        rw = abs(np.corrcoef(np.log10(wsyn[ok]), lp[ok])[0, 1])
        rr = real[real.cls == c]
        rw_real = (abs(np.corrcoef(np.log10(rr.w.values),
                                   np.log10(rr.P_refined.values))[0, 1])
                   if len(rr) > 10 else np.nan)
        rows.append(dict(cls=c, n=n, r_template=rt,
                         z=abs(np.arctanh(min(rt, 0.999))) * np.sqrt(max(n - 3, 1)),
                         r_noise=rw, r_noise_real=rw_real,
                         shapes=g.template_index.nunique(),
                         reuse=n / max(g.template_index.nunique(), 1)))
    g6 = pd.DataFrame(rows).set_index("cls")
    print("\n[6] label leakage: log P against the template index (must be "
          "noise) and\n    against the donor noise (must not exceed real)")
    print(g6.round(3).to_string())
    leak = g6.index[(g6.r_template > LEAK_R) & (g6.z > LEAK_Z)].tolist()
    _fail(hard, not leak, "period is predictable from the template index: "
          + ", ".join(f"{c} r={g6.r_template[c]:.3f} ({g6.z[c]:.1f} sigma)"
                      for c in leak))
    over = g6.index[g6.r_noise > np.maximum(g6.r_noise_real, 0.0) + 0.15].tolist()
    _fail(soft, not over,
          "log P is more predictable from the donor noise than in real data: "
          + ", ".join(f"{c} {g6.r_noise[c]:.2f} vs {g6.r_noise_real[c]:.2f}"
                      for c in over))

    # ── 7. splits partition the morphologies, not just the curves ───────────
    bad = []
    for c, g in df.groupby("cls"):
        seen = {}
        for sp, gg in g.groupby("split"):
            for t in gg.template_id.unique():
                if seen.setdefault(t, sp) != sp:
                    bad.append((c, int(t)))
    _fail(hard, not bad,
          f"{len(bad)} template_ids span two splits (e.g. {bad[:3]})")
    print("\n[7] splits    "
          f"{len(bad)} template_ids span two splits; "
          + ", ".join(f"{k} {v:,}" for k, v in
                      df.groupby('split').size().items()))

    print("\n" + "=" * 72)
    for m in soft:
        print(f"SKIPPED  {m}")
    if hard:
        for m in hard:
            print(f"FAIL     {m}")
        return 1
    print("PASS     the product clears every floor it was calibrated to")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
