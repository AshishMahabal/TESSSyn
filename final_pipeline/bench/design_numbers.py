#!/usr/bin/env python3
"""Design-motivating measurements quoted in the paper, on the final pipeline.

Each number justifies a design choice (envelope form, heterogeneity, margin,
shared sampler, selection rule).  They are measured here on the adopted
calibration and product, by repainting product curves from their stored draws
(bit-exact) and changing one factor at a time.

    python -m final_pipeline.bench.design_numbers --tag global_v4 --product synth_v4

Writes outputs/design_numbers_<tag>.json, read by paper_synth/make_tables.py.
"""
from __future__ import annotations

import argparse
import json

import h5py
import numpy as np
import pandas as pd
from scipy.stats import kurtosis

from final_pipeline import calibrate as C, paint as PA, templates as TM, char
from final_pipeline.config import OUTPUT_ROOT as O
from final_pipeline.stages import s5_resynth as R
from final_pipeline.stages.s5_calibrate import UNDER_MARGIN, OVER_TOL

ENV_ETA = 0.45          # common envelope depth for the gain-vs-additive test
N_REPAINT = 400


class Product:
    """Product curves and the arrays needed to repaint them exactly."""

    def __init__(self, name):
        self.d = pd.read_parquet(O / f"{name}_summary.parquet")
        self.d["cls"] = self.d.cls.astype(str)
        self.ct = pd.read_parquet(O / "char_table.parquet").set_index("cls")
        self.tf = h5py.File(O / "templates.h5", "r")
        self.grid = self.tf["phase_grid"][:].astype(float)
        self.df = h5py.File(O / "donors.h5", "r")
        self.off = self.df["offsets"][:]

    def window(self, x):
        dr = int(x.donor_sample_row)
        a, b = int(self.off[dr]), int(self.off[dr + 1])
        t = self.df["time_offset"][a:b].astype(float)
        e = self.df["magerr"][a:b].astype(float)
        sx = float(np.nan_to_num(self.df["sigma_excess"][dr]))
        return t - t[0], e, sx

    def repaint(self, x, *, u=None, eta=None, kind=None):
        """Paint product curve `x` again; an override changes one factor."""
        c = x.cls
        row = self.ct.loc[c]
        t, e, sx = self.window(x)
        u = float(x.het_mult) if u is None else u
        ti = int(x.template_index)
        kn = C.knobs_for(
            x.route, (row.drift_amp if eta is None else eta) * u,
            row.red_frac * u, row.phase_drift * u, x.asym_s, bool(row.two_freq),
            x.outlier_frac, beat=row.beat_scale, red_tau_frac=row.red_tau_frac,
            amod_kind=kind or C.amod_kind_for(c))
        rng = np.random.default_rng(R.SEED * R.WORKER_STRIDE + int(x.job))
        m = PA.paint(rng, self.tf["shape"][ti], self.grid, x.P, x.amplitude,
                     float(self.tf["m0"][ti]), t, e, sx, x.route, kn)
        return t, m

    def sample(self, c, n, seed=0):
        idx = np.flatnonzero(self.d.cls.values == c)
        pick = np.random.default_rng(seed).choice(idx, min(n, idx.size), False)
        return self.d.iloc[pick]


def resid_kurtosis(t, m, P):
    ph = np.mod(t, P) / P
    c, med, _ = TM.bin_curve(ph, m, TM.sigma_bins(m.size))
    return float(kurtosis(m - TM.circ_interp(med, c, ph)))


def real_kurtosis(c, n, seed=0):
    from final_pipeline.stages.s3_templates import fold_one
    s1 = pd.read_parquet(O / "s1_refine.parquet")
    r = s1[(s1.cls == c) & s1.foldable & (s1.P_refined > 0)]
    r = r.sample(min(n, len(r)), random_state=seed)
    out = []
    for _, x in r.iterrows():
        g = fold_one(x.sample_id, float(x.P_refined))
        if g is not None:
            out.append(resid_kurtosis(g[0], g[1], float(x.P_refined)))
    return float(np.median(out))


def envelope_table(pr):
    out = {}
    for c in ("EA", "EB", "EW"):
        gain, add = [], []
        for _, x in pr.sample(c, N_REPAINT).iterrows():
            for kind, acc in (("gain", gain), ("additive", add)):
                t, m = pr.repaint(x, eta=ENV_ETA, kind=kind)
                acc.append(resid_kurtosis(t, m, x.P))
        out[c] = dict(real=real_kurtosis(c, N_REPAINT),
                      gain=float(np.median(gain)), additive=float(np.median(add)))
        print("envelope", c, out[c], flush=True)
    return out


def het_zero(pr):
    """IQR of theta_snap relative to real, with the heterogeneity switched off."""
    from final_pipeline import gpu_pdm
    out = {}
    for c in ("Cepheids", "HADS"):
        sel = pr.sample(c, 2000)
        ts, ms = [], []
        for _, x in sel.iterrows():
            t, m = pr.repaint(x, u=1.0)
            ts.append(t)
            ms.append(m)
        _, th = gpu_pdm.measure(ts, ms, list(sel.P.values))
        real = float(pr.ct.theta_p75[c] - pr.ct.theta_p25[c])
        q = np.nanquantile(th, [0.25, 0.75])
        full = np.nanquantile(pr.d[pr.d.cls == c].theta_snap, [0.25, 0.75])
        out[c] = dict(h0=float((q[1] - q[0]) / real),
                      calibrated=float((full[1] - full[0]) / real))
        print("het", c, out[c], flush=True)
    return out


def bootstrap_se(pr, n=800, B=1000):
    """Relative SE of the class median theta at n curves, per class."""
    rng = np.random.default_rng(0)
    out = {}
    for c, g in pr.d.groupby("cls"):
        v = g.theta_snap.dropna().values
        med = [np.median(v[rng.integers(0, v.size, n)]) for _ in range(B)]
        out[c] = float(np.std(med) / np.median(v))
    return out


def invariant_rows(pr):
    out = {}
    ts, keep = C.template_pool("depth")
    _, keep_qc = C.template_pool("qc")
    for c in ("DSCT", "EA", "ROT"):
        a = set(ts.sample_id[ts.cls.eq(c) & keep])
        b = set(ts.sample_id[ts.cls.eq(c) & keep_qc])
        out[f"jaccard_{c}"] = len(a & b) / len(a | b)
    # amplitude: the global cap against the class's own support
    s1 = pd.read_parquet(O / "s1_refine.parquet")
    pri_s1 = s1[char.prior_mask(s1)]
    realmax = float(pri_s1.amplitude[pri_s1.cls == "EW"].max())
    pri = dict(np.load(O / "char_priors.npz", allow_pickle=True))
    row = pr.ct.loc["EW"]
    _, _, P, A, _, _, _ = R.draw_jobs("EW", row, np.arange(50),
                                      np.array(["clean_periodic"] * 50, object),
                                      pri, 20000, np.random.default_rng(5))
    out["amp_ew_above"] = float((A > realmax).mean())
    out["amp_ew_clip_hi"] = float(C.amp_bounds(pri_s1, ["EW"])["EW"][1])
    out["amp_ew_above_clip"] = float((A > out["amp_ew_clip_hi"]).mean())
    out["amp_ew_max"] = float(A.max())
    out["amp_ew_realmax"] = realmax
    # ruler: theta at the drawn period against its local-grid minimum
    r = pr.d.theta_synth / pr.d.theta_snap
    out["ruler_curves_high"] = float((r > 1 + 1e-12).mean())
    g = pr.d.groupby("cls")
    cm = g.theta_synth.median() / g.theta_snap.median()
    out["ruler_median_hi"], out["ruler_median_cls"] = float(cm.max()), cm.idxmax()
    return out


def selection_examples(tag):
    """The selection-rule alternatives Appendix I rejects, re-run on the
    adopted search grid, and the HADS scatter floor."""
    g = pd.read_parquet(O / f"calibration_grid_{tag}.parquet")
    g = g[g.stage <= 6]
    rp = pd.read_parquet(O / f"calibration_report_{tag}.parquet").set_index("cls")
    ct = pd.read_parquet(O / "char_table.parquet").set_index("cls")
    out = {}

    def prep(c):
        x = g[g.cls == c].copy()
        r = rp.loc[c]
        iq = float(ct.theta_p75[c] - ct.theta_p25[c])
        x["tr"] = x.theta / ct.theta_med[c]
        x["sr"] = x.scatter / r.scatter_real
        x["ir"] = x.theta_iqr / iq
        x["ok"] = x.rec >= 0.9 * r.rec_real * (1 + UNDER_MARGIN)
        lo = np.log1p(UNDER_MARGIN)
        x["short"] = (np.minimum(np.log(x.tr) - lo, 0) ** 2
                      + np.minimum(np.log(x.sr) - lo, 0) ** 2)
        x["over"] = (np.maximum(np.log(x.tr), 0) ** 2
                     + np.maximum(np.log(x.sr), 0) ** 2)
        x["ishort"] = np.minimum(np.log(x.ir), 0) ** 2
        x["iover"] = np.maximum(np.log(x.ir), 0) ** 2
        return x

    def pick(x, order, short="short"):
        cand = x[x.ok] if x.ok.any() else x
        tier = cand[cand[short] <= cand[short].min() + 1e-12]
        band = tier[tier.over <= tier.over.min() + 2 * np.log1p(OVER_TOL) ** 2]
        return band.sort_values(order, kind="stable").iloc[0]

    def desc(p):
        return dict(theta=float(p.tr), scatter=float(p.sr), iqr=float(p.ir),
                    rec=float(p.rec))

    band = 2 * np.log1p(OVER_TOL) ** 2
    out["band_budget"] = float(band)
    out["band_empty"] = {}
    out["penalty_changes"] = []
    for c in rp.index:
        x = prep(c)
        cand = x[x.ok] if x.ok.any() else x
        tier = cand[cand.short <= cand.short.min() + 1e-12]
        if tier.over.min() > band:
            out["band_empty"][c] = float(tier.over.min())
        a_, f_ = pick(x, ["ishort", "iover", "over"]), pick(x, ["ishort", "over"])
        if abs(a_.ir - f_.ir) > 0.05:
            out["penalty_changes"].append(c)
    x = prep("HADS")
    f = x[x.ok & (x.tr >= 1 + UNDER_MARGIN)]
    out["hads_min_scatter"] = float(f.sr.min())
    out["hads_adopted"] = desc(pick(x, ["ishort", "iover", "over"]))
    out["hads_free_excess"] = desc(pick(x, ["ishort", "over"]))
    x = prep("Cepheids")
    x["short_sum"] = x.short + x.ishort
    out["ceph_adopted"] = desc(pick(x, ["ishort", "iover", "over"]))
    out["ceph_summed"] = desc(pick(x, ["ishort", "iover", "over"], "short_sum"))
    return out


DEX = 0.1              # period-histogram bin width, decades
LONG_P = 8.0           # "long period" for the rate ratio, days
SHORT_P = 0.3          # the over-sampled short-period scale, days


def period_marginal(pr):
    """How equal counts per class distort the delivered period distribution.

    The product is class-balanced by design; the real cohort is 84% rotators
    and gamma Cas, hence long-period.  Binning is FIXED and stated so the
    divergence is reproducible: `DEX`-wide bins in log10 P over the real
    cohort's own support, restricted to bins the real cohort occupies (an
    empty real bin makes the divergence infinite and says nothing about the
    design choice), both histograms renormalised on that set.

    Also reports what weighting classes by sqrt(N_c) instead would give, as a
    normalised mixture of the per-class synthetic period distributions.
    """
    real = pd.read_parquet(O / "s1_refine.parquet")
    real = real[(real.P_refined > 0) & real.foldable]
    d = pr.d
    lo, hi = np.log10(real.P_refined.min()), np.log10(real.P_refined.max())
    bins = np.arange(lo, hi + DEX, DEX)

    def hist(x):
        h, _ = np.histogram(np.log10(np.asarray(x, float)), bins=bins)
        return h.astype(float)

    hr, hs = hist(real.P_refined), hist(d.P)
    keep = hr > 0                                   # the real cohort's support
    prl, psy = hr[keep] / hr[keep].sum(), hs[keep] / hs[keep].sum()
    ok = psy > 0
    kl = float(np.sum(psy[ok] * np.log(psy[ok] / prl[ok])))

    n = real.groupby("cls").size()
    w = np.sqrt(n) / np.sqrt(n).sum()
    mix = np.zeros(keep.sum())
    for c, wc in w.items():
        h = hist(d.P[d.cls == c])[keep]
        if h.sum():
            mix += wc * h / h.sum()
    mix = mix / mix.sum()
    ok2 = mix > 0
    kl_w = float(np.sum(mix[ok2] * np.log(mix[ok2] / prl[ok2])))

    centres = 0.5 * (bins[:-1] + bins[1:])[keep]
    rate = lambda p, m: float(p[m].sum())
    long_m = centres > np.log10(LONG_P)
    short_m = np.abs(centres - np.log10(SHORT_P)) <= DEX
    return {"dex": DEX, "n_bins": int(keep.sum()),
            "long_share": float(real.cls.isin(("ROT", "GCAS")).mean()),
            "kl": kl, "kl_sqrtn": kl_w,
            "long_x": rate(psy, long_m) / rate(prl, long_m),
            "long_x_sqrtn": rate(mix, long_m) / rate(prl, long_m),
            "short_x": rate(psy, short_m) / rate(prl, short_m),
            "long_p": LONG_P, "short_p": SHORT_P}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="global_v4")
    ap.add_argument("--product", default="synth_v4")
    a = ap.parse_args(argv)
    pr = Product(a.product)
    res = dict(tag=a.tag, product=a.product, env_eta=ENV_ETA)
    res["bootstrap_se"] = bootstrap_se(pr)
    res["bootstrap_se_confirm"] = bootstrap_se(pr, n=4000)
    print("bootstrap", res["bootstrap_se"], flush=True)
    res["invariant"] = invariant_rows(pr)
    print("invariant", res["invariant"], flush=True)
    res["selection"] = selection_examples(a.tag)
    print("selection", json.dumps(res["selection"], indent=1), flush=True)
    res["het_zero"] = het_zero(pr)
    res["envelope"] = envelope_table(pr)
    res["period_marginal"] = period_marginal(pr)
    print("period marginal", res["period_marginal"], flush=True)
    p = O / f"design_numbers_{a.tag}.json"
    p.write_text(json.dumps(res, indent=2))
    print("->", p)


if __name__ == "__main__":
    main()
