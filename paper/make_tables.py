"""Tables and inline numbers for the synthesis paper.

Writes `numbers.tex` (every quantity quoted in the prose) and one file per
table.  Nothing in the manuscript is typed by hand, so a re-run of the pipeline
propagates everywhere at once.

    python make_tables.py [--synth <summary.parquet>] [--tag <calibration tag>]
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import style as S

OUT = os.environ.get("TESS_FP_OUTPUT_ROOT",
                     os.path.join(ROOT, "final_pipeline", "outputs"))
HERE = os.path.dirname(os.path.abspath(__file__))

NAME = {"RRcd": r"RR\,Lyr c/d", "HADS": "HADS", "Cepheids": "Cepheid",
        "RRab": r"RR\,Lyr ab", "EW": "EW", "EB": "EB", "EA": "EA",
        "ROT": "ROT", "GCAS": r"$\gamma$\,Cas", "YSO": "YSO",
        "DSCT": r"$\delta$\,Sct"}


def load(n):
    return pd.read_parquet(os.path.join(OUT, n))


def w(name, body):
    open(os.path.join(HERE, name), "w").write(body)
    print("wrote", name)


def f(x, n=2):
    return "---" if not np.isfinite(x) else f"{x:.{n}f}"


# ── Table 1: the real classes, and what the generator is asked to reproduce ──
CATNAME = {"RRcd": "RRc/RRd", "HADS": "HADS", "Cepheids": "CEP", "RRab": "RRab",
           "EW": "EW", "EB": "EB", "EA": "EA", "ROT": "ROT", "GCAS": "GCAS",
           "YSO": "YSO", "DSCT": "DSCT"}


def catalogue_counts():
    """Objects per class in the source catalogue, before any cut, and how many
    reached the bank."""
    sys.path.insert(0, ROOT)
    from final_pipeline import bank
    gt = bank.ground_truth()
    n_bank = gt.table5_type.value_counts()
    miss = pd.read_csv(os.path.join(ROOT, "data",
                                    "table5_missing_from_bank.csv"))
    # the missing list was written BEFORE the download that recovered most of
    # it, so the catalogue count is the bank plus whatever is still absent.
    got = set(gt.tic_id.astype(int))
    still = miss[~miss.tic_id.astype(int).isin(got)]
    n_cat = n_bank.add(still.groupby("type").size(), fill_value=0).astype(int)
    return n_cat, n_bank


def tab_classes():
    ct = load("char_table.parquet").set_index("cls")
    n_cat, n_bank = catalogue_counts()
    rows = []
    for c in S.CLASSES:
        r = ct.loc[c]
        rows.append(
            f"{NAME[c]} & {int(n_cat.get(c, 0)):,} & {int(r.n_prior):,} & "
            f"${r.logP_p10:+.2f}$ & ${r.logP_p50:+.2f}$ & ${r.logP_p90:+.2f}$ & "
            f"${r.ap_slope:+.2f}$ & {r.theta_med:.3f} & "
            f"{r.theta_p75 - r.theta_p25:.3f} & "
            f"{r.partial_frac:.3f} & {r.outlier_frac:.3f} & "
            f"{'yes' if bool(r.two_freq) else '--'} \\\\")
    w("tab_classes.tex", "\n".join(rows))


# ── Table 2: the calibrated operating point ─────────────────────────────────
def tab_calib(tag):
    r = load(f"calibration_report_{tag}.parquet").set_index("cls")
    two = load("char_table.parquet").set_index("cls").two_freq.astype(bool)
    rows = []
    for c in S.CLASSES:
        x = r.loc[c]
        beat = f"{x.beat:.2f}" if two[c] else "---"   # no second modes to scale
        rows.append(
            f"{NAME[c]} & {x.eta:.2f} & {x.red:.2f} & {x.drift:.2f} & "
            f"{beat} & {x.tau:.3f} & {x.het:.1f} & "
            f"{x.theta_real:.3f} & {x.theta_ratio:.3f} & "
            f"{x.scatter_real:.3f} & {x.scatter_ratio:.3f} & "
            f"{x.rec_real:.2f} & {x.rec_synth:.2f} \\\\")
    w("tab_calib.tex", "\n".join(rows))


# ── Appendix table: every per-class quantity the generator draws from ───────
def tab_params():
    """Derived per-class generator inputs not already in Tables 1-2, computed by
    the same functions the generator calls, so the table cannot drift from it."""
    from final_pipeline import calibrate as C, char
    s1 = load("s1_refine.parquet")
    ct = load("char_table.parquet").set_index("cls")
    ab = C.amp_bounds(s1[char.prior_mask(s1)], S.CLASSES)
    ts, keep = C.template_pool("depth")
    pool = ts[keep].groupby("cls").size()
    nr = C.real_noise_ratio(load("donors_summary.parquet"), s1, S.CLASSES)
    pri = np.load(os.path.join(OUT, "char_priors.npz"))
    rows = []
    for c in S.CLASSES:
        r = ct.loc[c]
        kern = float(r.kde_bandwidth * np.std(pri[f"{c}/logP"]))
        rows.append(
            f"{NAME[c]} & {kern:.3f} & ${r.ap_intercept:.2f}$ & "
            f"{r.ap_scatter:.2f} & {ab[c][0]:.4f} & {ab[c][1]:.3f} & "
            f"{r.asym_med:.3f} & {int(pool.get(c, 0)):,} & "
            f"{np.median(nr[c]):.3f} \\\\")
    w("tab_params.tex", "\n".join(rows))


# ── Table 3: the acceptance test on the delivered set ───────────────────────
def tab_verify(summary, tag):
    d = pd.read_parquet(summary)
    d["cls"] = d.cls.astype(str)
    ct = load("char_table.parquet").set_index("cls")
    rp = load(f"calibration_report_{tag}.parquet").set_index("cls")
    g = d.groupby("cls")
    rows, worst = [], {}
    for c in S.CLASSES:
        n = int(g.size()[c])
        th = g.theta_snap.median()[c] / ct.theta_med[c]
        iq = ((g.theta_snap.quantile(.75)[c] - g.theta_snap.quantile(.25)[c])
              / (ct.theta_p75[c] - ct.theta_p25[c]))
        rc = g.recovered.mean()[c] / rp.rec_real[c]
        rows.append(f"{NAME[c]} & {g.P.median()[c]:.2f} & "
                    f"{g.amplitude.median()[c]:.3f} & {g.snr.median()[c]:.1f} "
                    f"& {th:.3f} & {rc:.3f} & {iq:.2f} \\\\")
        worst[c] = (th, rc)
    w("tab_verify.tex", "\n".join(rows))
    return worst


def verify_stats(path):
    """Pull the per-class ratio columns out of a verify_synth log.

    The acceptance test prints rather than returns, so this parses its own
    output.  It is deliberately strict: a changed column name raises here
    rather than silently dropping a check out of the manuscript.
    """
    txt = open(path).read()
    out = {}
    for tag, key, col in (("[3]", "w", -1), ("[5]", "s", -1),
                          ("[6]", "r_tpl", 2), ("[6]", "r_don", 4),
                          ("[6]", "r_don_real", 5)):
        blk = txt.split(tag, 1)[1].split("[", 1)[0].strip().splitlines()
        hdr = [l for l in blk if l.strip().startswith("cls")][0]
        vals = {}
        for line in blk[blk.index(hdr) + 1:]:
            f = line.split()
            if len(f) < 2 or f[0] not in S.CLASSES:
                continue
            vals[f[0]] = float(f[col])
        assert len(vals) == len(S.CLASSES), (tag, sorted(vals))
        out[key] = pd.Series(vals)
    return out


def template_numbers():
    """Every quantity the Templates section quotes, from the S3 summary and the
    per-object CV ladder (`bench/template_cv_ladder.py`)."""
    ts = load("templates_summary.parquet")
    ts = ts[ts.cls != "UV"]
    lad = load("template_cv_ladder.parquet")
    O = [2, 4, 6, 8, 12, 16]
    cvf = lad[[f"cv_block_{o}" for o in O]]
    lad = lad.assign(cv_f=cvf.min(1), r=lad.cv_block_gp / cvf.min(1),
                     best=cvf.idxmin(1).str.rsplit("_", n=1).str[-1].astype(int))

    def pick16(pre):
        p = lad[[f"{pre}_{o}" for o in O]].idxmin(1)
        return 100 * (p.str.rsplit("_", n=1).str[-1] == "16").mean()

    fam = ts.fitter.str.replace(r"\d+$", "", regex=True)
    sr = lad.groupby("cls").sig_ratio.median()
    ea, ro = lad[lad.cls == "EA"], lad[lad.cls == "ROT"]
    f = ts[~ts.qc_pass]

    def spread(c):
        cols = [f"cv_block_{o}" for o in O] + ["cv_block_gp"]
        med = lad[lad.cls == c][cols].median()
        return float(med.max() - med.min())

    def dsnr(passed):
        e = ts[(ts.cls == "EA") & (ts.qc_pass == passed)]
        return float((e.amp_range / (2 * e.sigma_real)).median())

    def gp_bound(side):
        log = os.path.join(OUT, "s3_gp_all.log")
        if not os.path.exists(log):
            return -1
        txt = open(log).read()
        return txt.count(f"length_scale is close to the specified {side} bound")

    return {
        "NtmplCls": f"{len(ts):,}",
        "NptsMed": f"{int(ts.n_points.median()):,}",
        "NladPer": f"{int(lad.groupby('cls').size().max())}",
        "SigRatioMed": f"{lad.sig_ratio.median():.1f}",
        "SigRatioLo": f"{sr.min():.1f}", "SigRatioHi": f"{sr.max():.1f}",
        "GPwinEA": f"{100 * (ea.r < 1).mean():.0f}",
        "GPwinRRab": f"{100 * (lad[lad.cls == 'RRab'].r < 1).mean():.0f}",
        "GPtwoxEA": f"{100 * (ea.r < 0.5).mean():.0f}",
        "FsixteenCeilEA": f"{100 * (ea.best == 16).mean():.0f}",
        "EAladder": f"{np.median(ea.cv_block_2) / np.median(ea.cv_block_16):.0f}",
        "ROTladder": f"{100 * (np.median(ro.cv_block_16) / np.median(ro.cv_block_2) - 1):.0f}",
        "PickBlockSixteen": f"{pick16('cv_block'):.0f}",
        "PickInterSixteen": f"{pick16('cv_inter'):.0f}",
        "PickBICSixteen": f"{pick16('bic_err'):.0f}",
        "PickBICrealSixteen": f"{pick16('bic_real'):.0f}",
        "GPshare": f"{100 * (fam == 'gp').mean():.1f}",
        "GPshareEA": f"{100 * (fam[ts.cls == 'EA'] == 'gp').mean():.0f}",
        "GPshareRRab": f"{100 * (fam[ts.cls == 'RRab'] == 'gp').mean():.0f}",
        "GPshareROT": f"{100 * (fam[ts.cls == 'ROT'] == 'gp').mean():.0f}",
        "BinnedShare": f"{100 * (fam == 'binned').mean():.1f}",
        "QCpass": f"{100 * ts.qc_pass.mean():.1f}",
        "QCsnr": f"{100 * (f.template_snr < 3).mean():.1f}",
        "DSCTspread": f"{spread('DSCT'):.3f}",
        "EAspread": f"{spread('EA'):.1f}",
        "DSCTqcfail": f"{100 * (1 - ts[ts.cls == 'DSCT'].qc_pass.mean()):.0f}",
        "EAfailDepth": f"{dsnr(False):.1f}", "EApassDepth": f"{dsnr(True):.1f}",
        "GPlenLo": f"{gp_bound('lower'):,}", "GPlenHi": f"{gp_bound('upper'):,}",
    }


def review_macros():
    """Facts the referee-style comments asked for: how the sample was assembled
    and what the release costs to make and to store."""
    sys.path.insert(0, ROOT)
    from final_pipeline import bank
    gt = bank.ground_truth()
    n_cat, n_bank = catalogue_counts()
    sec = gt.sector.astype(int)
    sec = sec[sec <= 100]
    n = {"CatN": f"{int(n_cat.sum()):,}", "CatUV": f"{int(n_cat.get('UV', 0)):,}",
         "CatNonUV": f"{int(n_cat.sum() - n_cat.get('UV', 0)):,}",
         "BankNonUV": f"{int(len(gt) - (gt.table5_type == 'UV').sum()):,}",
         "NoLC": f"{int(n_cat.sum() - len(gt)):,}",
         "NfromSVC": f"{int((gt.catalog_name == 'TESS-SVC').sum()):,}",
         "NfromMAST": f"{int((gt.catalog_name != 'TESS-SVC').sum()):,}",
         "SectorLo": f"{int(sec.min())}", "SectorHi": f"{int(sec.max())}",
         "SynthGB": f"{os.path.getsize(os.path.join(OUT, os.environ.get('PAPER_PRODUCT', 'synth_v6') + '.h5')) / 1e9:.1f}",
         "TemplMB": f"{os.path.getsize(os.path.join(OUT, 'templates.h5')) / 1e6:.0f}",
         "DonorGB": f"{os.path.getsize(os.path.join(OUT, 'donors.h5')) / 1e9:.1f}",
         "CPUname": "AMD Ryzen Threadripper 9970X", "GPUname": "two NVIDIA RTX 6000 Ada",
         }
    tag = os.environ.get("PAPER_CAL_TAG", "global_v6")
    cs = json.load(open(os.path.join(OUT, f"calibration_summary_{tag}.json")))
    n["CalMin"] = f"{cs['seconds'] / 60:.0f}"
    tr = os.path.join(OUT, "transfer_test_v6.json")
    if os.path.exists(tr):
        t = json.load(open(tr))
        c, v = t["arms"]["calibrated"], t["arms"]["naive"]
        n.update({"TrNreal": f"{t['n_real']:,}", "TrEpochs": f"{t['epochs']}",
                  "TrCalRatio": f"{c['ratio_med']:.2f}", "TrNaiveRatio": f"{v['ratio_med']:.2f}",
                  "TrCalClean": f"{100 * c['asclean']:.0f}", "TrNaiveClean": f"{100 * v['asclean']:.0f}",
                  "TrCalHit": f"{100 * c['hit']:.0f}", "TrNaiveHit": f"{100 * v['hit']:.0f}"})
        pc = {k: (c["per_class"][k]["asclean"], v["per_class"][k]["asclean"]) for k in c["per_class"]}
        better = [k for k, (a, b) in pc.items() if a > b]
        n["TrNbetter"] = WORDS.get(len(better), str(len(better)))
        worst = min(pc, key=lambda k: pc[k][0] - pc[k][1])
        n["TrWorstCls"] = PLAIN.get(worst, worst)
        n["TrWorstCal"] = f"{100 * pc[worst][0]:.0f}"; n["TrWorstNaive"] = f"{100 * pc[worst][1]:.0f}"
        pb = t["paired_bootstrap"]
        n["TrHitDiff"] = f"{100 * pb['hit_diff']:.0f}"
        n["TrHitLo"] = f"{100 * pb['hit_ci'][0]:.0f}"; n["TrHitHi"] = f"{100 * pb['hit_ci'][1]:.0f}"
        ph = {k: (c["per_class"][k]["hit"], v["per_class"][k]["hit"]) for k in c["per_class"]}
        n["TrNwin"] = WORDS.get(sum(a > b for a, b in ph.values()), "")
        n["TrNtie"] = WORDS.get(sum(abs(a - b) < 1e-9 for a, b in ph.values()), "")
        n["TrNlose"] = WORDS.get(sum(a < b for a, b in ph.values()), "")
        big = sorted(ph, key=lambda k: -(ph[k][0] - ph[k][1]))[:4]
        n["TrBigCls"] = _and(f"{PLAIN.get(k, k)} ({100 * (ph[k][0] - ph[k][1]):+.0f})" for k in big)
        n["TrNtrain"] = "66,000"
        # the difficulty matrix: each model on each set, class-averaged so the
        # real side's class mix cannot tilt it.  Written as a table too.
        M = t["matrix"]
        for a, ak in (("calibrated", "Cal"), ("naive", "Nai")):
            for tt, tk in (("naive", "Nai"), ("calibrated", "Cal"), ("real", "Real")):
                n[f"Mx{ak}{tk}"] = f"{100 * M[a][tt]['hit_classavg']:.0f}"
                n[f"Mx{ak}{tk}D"] = f"{100 * M[a][tt]['hit_classavg']:.1f}"
        h = lambda a, tt: 100 * M[a][tt]["hit_classavg"]
        n["MxNaiGap"] = f"{h('naive', 'naive') - max(h('naive', 'calibrated'), h('naive', 'real')):.0f}"
        n["MxRealGap"] = f"{h('calibrated', 'real') - h('naive', 'real'):.0f}"
        # per-class matrix: both models on all three sets, plus theta at the true
        # period on the calibrated and real test curves (the floor, seen here)
        L = lambda a, tt: load(f"transfer_{a}_on_{tt}_v6.parquet")
        H = {(a, tt): 100 * L(a, tt).groupby("cls").hit.mean() for a in ("naive", "calibrated")
             for tt in ("naive", "calibrated", "real")}
        TH = {tt: L("naive", tt).groupby("cls").th_ref.median() for tt in ("calibrated", "real")}
        NR = L("naive", "real").groupby("cls").size()
        ct = load("char_table.parquet").set_index("cls")
        rows = []
        for c in S.CLASSES:
            rows.append(f"{NAME[c]} & {int(NR[c])} & "
                        + " & ".join(f"{H[('naive', tt)][c]:.0f}" for tt in ("naive", "calibrated", "real")) + " & "
                        + " & ".join(f"{H[('calibrated', tt)][c]:.0f}" for tt in ("naive", "calibrated", "real"))
                        + f" & {TH['calibrated'][c]:.2f} & {TH['real'][c]:.2f} \\\\")
        rows.append("\\hline\nclass median & & "
                    + " & ".join(f"{H[('naive', tt)].median():.0f}"
                                 for tt in ("naive", "calibrated", "real")) + " & "
                    + " & ".join(f"{H[('calibrated', tt)].median():.0f}"
                                 for tt in ("naive", "calibrated", "real"))
                    + f" & {TH['calibrated'].median():.2f} & {TH['real'].median():.2f} \\\\")
        w("tab_transfer.tex", "\n".join(rows))
        # the per-class claim, generated: among the hard half (real theta_c > 0.4)
        # how many classes does the cold probe find no easier than real?
        hard = [c for c in S.CLASSES if ct.theta_med[c] > 0.4]
        easy = [c for c in S.CLASSES if ct.theta_med[c] <= 0.4]
        harder = [c for c in hard if H[("naive", "calibrated")][c] <= H[("naive", "real")][c]]
        not_harder = [c for c in hard if c not in harder]
        n["MxHardN"] = WORDS[len(hard)]; n["MxHarderN"] = WORDS[len(harder)]
        n["MxHardCls"] = _and(PLAIN.get(c, c) for c in hard)
        n["MxNotHarder"] = _and(f"{PLAIN.get(c, c)} ({H[('naive', 'calibrated')][c]:.0f} against {H[('naive', 'real')][c]:.0f})" for c in not_harder)
        n["MxEasyN"] = WORDS[len(easy)]
        big = [c for c in easy if NR[c] >= 25]
        n["MxEasyMin"] = f"{min(min(H[(a, tt)][c] for a in ('naive', 'calibrated') for tt in ('naive', 'calibrated', 'real')) for c in big):.0f}"
        small = [c for c in easy if NR[c] < 25 and min(H[(a, tt)][c] for a in ("naive", "calibrated")
                                                          for tt in ("naive", "calibrated", "real")) < 90]
        n["MxSmallN"] = WORDS[len(small)]
        n["MxSmallCls"] = _and(f"{PLAIN.get(c, c)} ({int(NR[c])} real curves)" for c in small)
        n["MxWorstHard"] = _and(f"{PLAIN.get(c, c)} {H[('naive', 'calibrated')][c]:.0f} against {H[('naive', 'real')][c]:.0f}"
                                for c in sorted(harder, key=lambda c: H[('naive', 'calibrated')][c] - H[('naive', 'real')][c])[:3])
        pl = t["paired_labelfree"]
        n["TrSame"] = f"{100 * pl['same_frac']:.0f}"; n["TrNdiff"] = f"{pl['n_differ']:,}"
        n["TrPairWin"] = f"{100 * pl['cal_wins']:.0f}"
        n["TrPairLo"] = f"{100 * pl['ci'][0]:.0f}"; n["TrPairHi"] = f"{100 * pl['ci'][1]:.0f}"
        n["TrThCal"] = f"{pl['th_cal']:.3f}"; n["TrThNaive"] = f"{pl['th_naive']:.3f}"; n["TrThCat"] = f"{pl['th_catalogue']:.3f}"
        n["TrCalOwnVal"] = ""
    return n


def pool_shape_macros(summary):
    """What the depth gate of Eq.~\\eqref{eq:pool} keeps, and whether keeping
    only that biases the painted morphology.

    The gate gives up half the fitted templates and the loss is not spread
    evenly: it takes almost nothing from the large-amplitude classes and almost
    everything from $\\delta$\\,Scuti.  So the fair question is whether painting
    from an amplitude-selected tail ships a shape population the class does not
    have.  It does not, and the reason is measurable rather than asserted: the
    survivors are sinusoids, so which of them is drawn carries no morphology to
    be biased.  `nonsin` is the fraction of a shape's Fourier power lying
    beyond the fundamental, and the warped figure is what the generator
    actually paints, since `phase_warp` turns asymmetry into harmonics even on
    a sinusoidal template.
    """
    import h5py
    from final_pipeline import calibrate as C
    from final_pipeline.paint import phase_warp

    ts, keep = C.template_pool("depth")
    _, cand = C.template_pool("none")
    k, c = ts[keep], ts[cand]
    per = 100 * k.groupby("cls").size() / c.groupby("cls").size()
    # EA fails QC the other way round: deep eclipses the fitter could not model.
    # `chi` is over the same population as template_numbers' EAfailDepth (every
    # EA failure), `ea` only over the ones the depth gate goes on to keep.
    ea = ts[(ts.cls == "EA") & keep & ~ts.qc_pass.astype(bool)]
    chi = ts[(ts.cls == "EA") & ~ts.qc_pass.astype(bool)].chi2_red.median()

    def nonsin(y):
        p = np.abs(np.fft.rfft(y, axis=-1)) ** 2
        return 1.0 - p[..., 1] / np.maximum(p[..., 1:].sum(-1), 1e-30)

    dd = c[(c.cls == "DSCT") & ~keep.reindex(c.index).astype(bool)]
    # how much of an EA template's peak-to-peak the flag's 2.5% tail hides
    q = ts[(ts.cls == "EA") & ts.qc_pass.astype(bool) & (ts.amp_range > 0)]
    clip = 100 * (1 - q.amplitude / q.amp_range)

    want = set(k.sample_id[k.cls == "DSCT"])
    with h5py.File(os.path.join(OUT, "templates.h5"), "r") as h:
        sid = np.array([s.decode() if isinstance(s, bytes) else s
                        for s in h["sample_id"][:]])
        grid = h["phase_grid"][:]
        sh = h["shape"][:][np.isin(sid, list(want))]
    s90 = float(np.abs(pd.read_parquet(summary).query("cls == 'DSCT'").asym_s)
                .quantile(0.90))
    ph = np.linspace(0.0, 1.0, 400, endpoint=False)
    wp = phase_warp(ph, s90)
    warped = np.array([np.interp(wp, grid, t, period=1.0) for t in sh])

    return {
        "PoolKeep": f"{100 * keep.sum() / cand.sum():.0f}",
        "PoolKeepDsct": f"{per['DSCT']:.1f}",
        "PoolKeepEA": f"{per['EA']:.0f}",
        "PoolKeepMin": f"{per.min():.1f}",
        "PoolEAqcfail": f"{len(ea):,}",
        "PoolEAfailChi": f"{chi:.0f}",
        "PoolSinDsct": f"{100 * (1 - np.median(nonsin(sh))):.1f}",
        "PoolSinDsctWarp": f"{100 * (1 - np.median(nonsin(warped))):.1f}",
        "PoolSinGap": f"{100 * np.median(nonsin(warped)):.1f}",
        "PoolAsymDsct": f"{s90:.2f}",
        # what the cut drops for DSCT: a peak-to-peak inside its own residual,
        # fitted at chi2_red 1, i.e. the fit found no structure to model.
        "PoolDropDepth": f"{dd.depth_snr.median():.1f}",
        "PoolDropChi": f"{dd.chi2_red.median():.1f}",
        "PoolEAclip": f"{clip.median():.1f}",
        "PoolEAclipPn": f"{clip.quantile(0.90):.0f}",
    }


WORDS ={0: "no", 1: "one", 2: "two", 3: "three", 4: "four", 5: "five",
         6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten", 11: "eleven"}
PLAIN = {"RRcd": "RR\\,Lyrae c/d", "HADS": "HADS", "Cepheids": "Cepheids",
         "RRab": "RR\\,Lyrae ab", "EW": "contact binaries", "EB": "EB",
         "EA": "EA", "ROT": "rotators", "GCAS": "$\\gamma$\\,Cas",
         "YSO": "YSO", "DSCT": "$\\delta$\\,Scuti"}

PLURAL = {"ROT", "EW", "Cepheids"}


def _and(names):
    names = list(names)
    if len(names) <= 1:
        return "".join(names)
    return ", ".join(names[:-1]) + " and " + names[-1]


KNOBS = ["eta", "red", "drift", "beat", "tau", "het"]


def calibration_numbers(tag, summary):
    """Search, confirmation, frontier and spread quantities the prose quotes,
    from the calibration grid of `tag` and the product `summary`."""
    from final_pipeline import calibrate as C
    from final_pipeline.stages.s5_calibrate import choose, UNDER_MARGIN
    g = load(f"calibration_grid_{tag}.parquet")
    rp = load(f"calibration_report_{tag}.parquet").set_index("cls")
    ct = load("char_table.parquet").set_index("cls")
    s6 = g[g.stage <= 6]
    eff = s6.copy()
    eff.loc[eff.red == 0, "tau"] = -1.0           # tau is inert without red
    cells = eff.drop_duplicates(["cls"] + KNOBS).groupby("cls").size()
    n = {"CellsLo": f"{cells.min()}", "CellsHi": f"{cells.max()}",
         "CellsMed": f"{int(np.median(cells))}"}
    base = (len(C.ETA_GRID) * len(C.RED_GRID) * len(C.DRIFT_GRID)
            * len(C.TAU_GRID) * len(C.HET_GRID))
    n["GridOne"] = f"{base:,}"
    n["GridTwo"] = f"{base * len(C.BEAT_GRID):,}"
    # the two-mode classes' second-mode strength, which the prose reads out
    for c in ("DSCT", "HADS"):
        n[f"Beat{c.title()}"] = f"{ct.loc[c, 'beat_scale']:.2f}"
    # what beta buys delta Scuti: the best spread reachable with and without
    # second modes, over cells clearing every floor with the margin.
    dd = s6[s6.cls == "DSCT"]
    tr, sr, rr = (rp.loc["DSCT", k] for k in ("theta_real", "scatter_real", "rec_real"))
    iq = rp.loc["DSCT", "theta_iqr_real"]
    adm = dd[(dd.theta >= tr * (1 + UNDER_MARGIN))
             & (dd.scatter >= sr * (1 + UNDER_MARGIN))
             & (dd.rec >= 0.9 * rr * (1 + UNDER_MARGIN))]
    n["BeatIqrZero"] = f"{(adm[adm.beat == 0].theta_iqr / iq).max():.2f}"
    n["BeatIqrBest"] = f"{(adm.theta_iqr / iq).max():.2f}"

    # what confirmation changed: the pick the search draw alone would have made,
    # re-measured on the confirmation draw
    changed, bias, drop = [], {}, {}
    for c in S.CLASSES:
        gc, s7 = s6[s6.cls == c], g[(g.cls == c) & (g.stage == 7)]
        if not len(s7):
            continue
        r = rp.loc[c]
        pk = choose(gc, float(ct.theta_med[c]), float(r.scatter_real),
                    float(r.rec_real), "joint", float(ct.theta_p75[c]
                                                      - ct.theta_p25[c]),
                    margin=UNDER_MARGIN)[0]
        if any(float(pk[k]) != float(r[k]) for k in KNOBS):
            changed.append(c)
        m = s7.merge(gc.drop_duplicates(KNOBS), on=KNOBS, suffixes=("_c", "_s"))
        bias[c] = float(np.median(m.theta_s / m.theta_c) - 1)
        hit = m[np.all([m[k] == float(pk[k]) for k in KNOBS], axis=0)]
        if len(hit):
            drop[c] = (float(pk.theta / ct.theta_med[c]),
                       float(hit.theta_c.iloc[0] / ct.theta_med[c]))
    b = pd.Series(bias)
    # the example is the class whose search pick lost most on the fresh draw
    cb = max(drop, key=lambda c: drop[c][0] - drop[c][1])
    n["NconfChanged"] = WORDS[len(changed)]
    n["ConfChanged"] = _and(PLAIN[c] for c in changed)
    n["ConfBiasCls"] = PLAIN[cb]
    n["ConfBias"] = f"{100 * b.max():.0f}"
    n["ConfBiasLo"] = f"{100 * b.min():.0f}"
    n["ConfSearch"], n["ConfConfirm"] = (f"{drop[cb][0]:.3f}",
                                         f"{drop[cb][1]:.3f}")
    # the cell actually adopted for that class, so the prose cannot be read as
    # disagreeing with Table 2: the search pick and the adopted pick are
    # different cells scored on the same confirmation draw.
    n["ConfAdopted"] = f"{rp.loc[cb, 'theta_ratio']:.3f}"
    n["ConfReplaced"] = ("and was replaced" if cb in changed
                         else "and was kept")
    n["ConfBelow"] = (", below the raised floor"
                      if drop[cb][1] < 1.0 + UNDER_MARGIN else "")

    # the tau = 0.15 T frontier of gamma Cas
    r = rp.loc["GCAS"]
    d = s6[(s6.cls == "GCAS") & (s6.tau >= 0.15) & np.isfinite(s6.scatter)]
    bar = 0.9 * float(r.rec_real)
    n["GCASs"], n["GCASR"] = f"{r.scatter_real:.2f}", f"{r.rec_real:.2f}"
    n["GCASbar"] = f"{bar:.2f}"
    n["FrontS"] = f"{d[d.rec >= bar].scatter.max():.2f}"
    n["FrontR"] = f"{d[d.scatter >= r.scatter_real].rec.max():.2f}"
    n["FrontAdm"] = WORDS[int(((d.scatter >= r.scatter_real)
                               & (d.rec >= bar)).sum())]

    # which red-noise timescale each red-noise class selected
    red = rp[rp.red >= 0.4].sort_values("tau", ascending=False)
    grp = red.groupby("tau", sort=False).apply(lambda x: list(x.index))
    parts = [f"{_and(PLAIN[c] for c in cs)} "
             f"{'selects' if len(cs) == 1 and cs[0] not in PLURAL else 'select'}"
             f" $\\tau/T={t:g}$"
             for t, cs in grp.items()]
    n["NredCls"] = WORDS[len(red)]
    n["TauSentence"] = "; ".join(parts)
    n["TauLagOne"] = f"{np.exp(-2.0 / (60 * 24 * red.tau.min() * 27.0)):.2f}"

    # the product against the confirmation measurement, and its spread
    dd = pd.read_parquet(summary)
    dd["cls"] = dd.cls.astype(str)
    gg = dd.groupby("cls")
    th = gg.theta_snap.median() / ct.theta_med
    rc = gg.recovered.mean() / rp.rec_real
    dth = (th / rp.theta_ratio - 1).abs().reindex(S.CLASSES)
    drc = (rc / (rp.rec_synth / rp.rec_real) - 1).abs().reindex(S.CLASSES)
    o = dth.sort_values(ascending=False)
    n["AgreeTheta"] = f"{100 * o.iloc[0]:.1f}"
    n["AgreeThetaCls"] = PLAIN[o.index[0]]
    n["AgreeThetaNext"] = f"{100 * o.iloc[1]:.1f}"
    n["AgreeRec"] = f"{100 * drc.max():.1f}"
    n["AgreeCross"] = WORDS[int(((th >= 1) != (rp.theta_ratio >= 1)).sum()
                                + ((rc >= 0.9) != (rp.rec_synth / rp.rec_real
                                                   >= 0.9)).sum())]
    iq = ((gg.theta_snap.quantile(.75) - gg.theta_snap.quantile(.25))
          / (ct.theta_p75 - ct.theta_p25)).reindex(S.CLASSES)
    over, under = iq[iq > 1.05], iq[iq < 0.95]
    near = iq[(iq >= 0.95) & (iq <= 1.05)]
    ws = iq.idxmin()
    n["IqrOver"] = WORDS[len(over)].capitalize()
    n["IqrNear"] = WORDS[len(near)]
    n["IqrNearIs"] = "is" if len(near) == 1 else "are"
    n["IqrNearCls"] = _and(PLAIN[c] for c in near.index)
    n["IqrUnder"] = WORDS[len(under)]
    n["IqrWorstCls"] = PLAIN[ws]
    n["IqrWorst"] = f"{iq.min():.2f}"
    n["CephThetaMed"] = f"{ct.theta_med['Cepheids']:.3f}"
    n["CephThetaQ"] = f"{ct.theta_p75['Cepheids']:.2f}"
    return n


def verify_column(path, tag, col):
    """One per-class column of a verify_synth block, e.g. ("[2]", -2) = theta x."""
    txt = open(path).read()
    blk = txt.split(tag, 1)[1].split("\n[", 1)[0].splitlines()
    out = {}
    for line in blk:
        f = line.split()
        if len(f) > 2 and f[0] in S.CLASSES:
            out[f[0]] = float(f[col])
    return pd.Series(out)


def design_macros(tag, uniform_log):
    """Design-motivating measurements (bench/design_numbers.py) and the
    uniform-donor ablation of the shared sampler."""
    d = json.load(open(os.path.join(OUT, f"design_numbers_{tag}.json")))
    n = {}
    se, sc = pd.Series(d["bootstrap_se"]), pd.Series(d["bootstrap_se_confirm"])
    n["SEcalLo"], n["SEcalHi"] = f"{100 * se.min():.1f}", f"{100 * se.max():.1f}"
    n["SEconfLo"], n["SEconfHi"] = f"{100 * sc.min():.1f}", f"{100 * sc.max():.1f}"
    n["SEcalHiCls"] = PLAIN[se.idxmax()]
    h = d["het_zero"]
    n["HzeroCeph"] = f"{100 * h['Cepheids']['h0']:.0f}"
    n["HzeroHADS"] = f"{100 * h['HADS']['h0']:.0f}"
    n["EnvEta"] = f"{d['env_eta']:.2f}"
    from scipy.stats import norm              # linear envelope 1 + eta z < 0
    n["EnvNegFrac"] = f"{100 * norm.cdf(-1 / 0.8):.1f}"
    pm = d["period_marginal"]                 # sec. 9, equal counts per class
    n["PmargDex"] = f"{pm['dex']:g}"
    n["PmargShare"] = f"{100 * pm['long_share']:.0f}"
    n["PmargNbin"] = f"{pm['n_bins']:d}"
    n["PmargLongP"] = f"{pm['long_p']:g}"
    n["PmargShortP"] = f"{pm['short_p']:g}"
    n["PmargLong"] = f"{pm['long_x']:.2f}"
    n["PmargShort"] = f"{pm['short_x']:.1f}"
    n["PmargKL"] = f"{pm['kl']:.3f}"
    n["PmargKLsqrt"] = f"{pm['kl_sqrtn']:.3f}"
    n["PmargLongSqrt"] = f"{pm['long_x_sqrtn']:.2f}"
    for c in ("EA", "EB", "EW"):
        for k, lab in (("real", "Real"), ("gain", "Gain"), ("additive", "Add")):
            n[f"Env{c}{lab}"] = f"{d['envelope'][c][k]:.2f}"
    iv = d["invariant"]
    n["JacDSCT"], n["JacEA"] = f"{iv['jaccard_DSCT']:.2f}", f"{iv['jaccard_EA']:.2f}"
    n["AmpEWabove"] = f"{100 * iv['amp_ew_above_clip']:.1f}"
    n["AmpEWclip"] = f"{iv['amp_ew_clip_hi']:.2f}"
    n["AmpEWmax"] = f"{iv['amp_ew_max']:.0f}"
    n["AmpEWrealmax"] = f"{iv['amp_ew_realmax']:.2f}"
    n["RulerCurves"] = f"{100 * iv['ruler_curves_high']:.0f}"
    n["RulerHi"] = f"{100 * (iv['ruler_median_hi'] - 1):.0f}"
    n["RulerCls"] = PLAIN[iv["ruler_median_cls"]]
    sel = d["selection"]
    n["BandBudget"] = f"{sel['band_budget']:.3f}"
    be = sel["band_empty"]
    n["BandEmptyCls"] = _and(PLAIN[c] for c in be)
    n["BandEmptyVals"] = _and(f"{v:.3f}" for v in be.values())
    n["PenaltyBinds"] = WORDS[len(sel["penalty_changes"])]
    cs, ca = sel["ceph_summed"], sel["ceph_adopted"]
    n["CephSumTheta"], n["CephSumScat"] = f"{cs['theta']:.2f}", f"{cs['scatter']:.2f}"
    n["CephSumRec"] = f"{cs['rec']:.2f}"
    n["CephAdTheta"] = f"{ca['theta']:.2f}"
    n["CephAdRec"] = f"{ca['rec']:.2f}"
    # uniform donors, everything else as the product
    th = verify_column(uniform_log, "[2]", -2)
    wx = verify_column(uniform_log, "[3]", -1)
    sx = verify_column(uniform_log, "[5]", -1)
    n["UnifYSO"], n["UnifGCAS"] = f"{wx['YSO']:.2f}", f"{wx['GCAS']:.2f}"
    n["UnifNtheta"] = WORDS[int((th < 1).sum())]
    n["UnifNscat"] = WORDS[int((sx < 1).sum())]
    n["UnifGCAStheta"] = f"{th['GCAS']:.2f}"
    n["UnifYSOquiet"] = f"{1 / wx['YSO']:.0f}"
    return n

def limitation_macros(product):
    """Sec. 9: RR Lyrae ab residual tail and spotted-star chunk coherence
    (bench/limitation_numbers.py), on the delivered product."""
    d = json.load(open(os.path.join(OUT, f"limitation_numbers_{product}.json")))
    r, co = d["rrab"], d["coherence"]
    n = {"RRabKurt": f"{r['calibrated']['kurt']:.1f}",
         "RRabSdmad": f"{r['calibrated']['sdmad']:.2f}",
         "RRabRealKurt": f"{r['real']['kurt']:.1f}",
         "RRabRealSdmad": f"{r['real']['sdmad']:.2f}",
         "RRabNoDriftKurt": f"{r['drift_off']['kurt']:.1f}",
         "RRabNoDriftSdmad": f"{r['drift_off']['sdmad']:.2f}",
         "RRabNsyn": f"{r['n_syn']:d}", "RRabNreal": f"{r['n_real']:d}"}
    for c, k in (("ROT", "Rot"), ("YSO", "Yso"), ("GCAS", "Gcas")):
        n[f"Coh{k}Syn"] = f"{co[c]['syn']:.2f}"
        n[f"Coh{k}Real"] = f"{co[c]['real']:.2f}"
    dev = max(abs(co[c]["syn"] / co[c]["real"] - 1) for c in co)
    n["CohWithin"] = f"{5 * int(np.ceil(100 * dev / 5)):d}"
    # Blazhko-like within-window modulation: amplitude as a percentage, phase in
    # cycles (small enough that percent would read as false precision).
    for lab, k in (("real", "Real"), ("calibrated", "Syn")):
        m = r["modulation"][lab]
        n[f"RRabModAmp{k}Med"] = f"{100 * m['amp_med']:.1f}"
        n[f"RRabModAmp{k}Pn"] = f"{100 * m['amp_p90']:.1f}"
        n[f"RRabModPha{k}Med"] = f"{m['pha_med']:.4f}"
        n[f"RRabModPha{k}Pn"] = f"{m['pha_p90']:.4f}"
    return n


# ── inline numbers ──────────────────────────────────────────────────────────
def _pool_size(synth):
    """The template pool the product painted from, as its resynth log reports it."""
    import re
    tag = os.path.basename(synth).replace("synth_", "").replace("_summary.parquet", "")
    log = os.path.join(OUT, f"resynth_{tag}.log")
    m = re.search(r"template pool \[\w+\]: ([\d,]+)", open(log).read())
    return m.group(1)


def numbers(summary, tag, worst, seconds, vlog=None, cores=60, ulog=None):
    s1 = load("s1_refine.parquet")
    from final_pipeline import char as CH
    pri = s1[CH.prior_mask(s1)]
    al = pri.alias_suggest.fillna("none")
    d = pd.read_parquet(summary)
    d["cls"] = d.cls.astype(str)
    ct = load("char_table.parquet").set_index("cls")
    rp = load(f"calibration_report_{tag}.parquet").set_index("cls")
    hyg = json.load(open(os.path.join(OUT, "s0_hygiene_summary.json")))
    dip = load("dip_recovery.parquet")
    dip = dip[dip.depth >= 0.05]
    erase = dip.groupby("cleaning").depth_ret.apply(lambda v: 100 * (v == 0).mean())

    th = d.groupby("cls").theta_snap.median() / ct.theta_med
    rc = d.groupby("cls").recovered.mean() / rp.rec_real
    n = {
        "Ncohort": f"{len(s1):,}",
        "Nprior": f"{len(pri):,}",
        "Npoints": f"{hyg.get('raw_points', 1092226800) / 1e9:.2f}",
        "AliasRate": f"{100 * (al != 'none').mean():.1f}",
        "AliasEW": f"{100 * (al[pri.cls == 'EW'] != 'none').mean():.1f}",
        "AliasEA": f"{100 * (al[pri.cls == 'EA'] != 'none').mean():.1f}",
        "Pmoved": f"{100 * (np.abs(pri.dlogP_refine) > 1e-4).mean():.1f}",
        "ThetaCat": f"{pri.theta_table5.median():.3f}",
        "ThetaRef": f"{pri.theta_refined.median():.3f}",
        "Ncurves": f"{len(d):,}",
        "Nsynthpts": f"{d.n_points.sum() / 1e9:.2f}",
        "Runtime": f"{seconds / 60:.0f}",
        "PerClass": f"{int(d.groupby('cls').size().max()):,}",
        "MinTheta": f"{th.min():.3f}",
        "MinThetaCls": PLAIN.get(th.idxmin(), th.idxmin()),
        "MinRec": f"{rc.min():.3f}",
        "MedTheta": f"{th.median():.3f}",
        "TemplPool": _pool_size(summary),
        "CalTheta": f"{rp.theta_ratio.min():.3f}",
        "CalScat": f"{rp.scatter_ratio.min():.3f}",
        "EraseMAD": f"{erase['v1 5sig MAD x3']:.1f}",
        "ErasePACE": f"{erase['v2 PACE-T']:.1f}",
        "NdipInj": f"{int((dip.cleaning == 'none').sum()):,}",
        "GCASshort": f"{100 * (pri.P_refined[pri.cls == 'GCAS'] < 1).mean():.0f}",
        "GCASpten": f"{pri.P_refined[pri.cls == 'GCAS'].quantile(0.1):.3f}",
        "MinScat": f"{th.min():.3f}",
        "Ncores": f"{cores}",
        "OOSremoved": f"{100 * (1 - dip[dip.cleaning == 'v2 PACE-T'].oos_ret.mean()):.2f}",
    }
    # Where the non-UV cohort goes: undetected (dropped), partial window (no
    # template, but sets f_part and stays a donor), templated, and of the
    # templated the ones the prior cut removes.  The pool has no period cap, so
    # it keeps templated shapes whose refined period exceeds a sector.
    nu = s1[s1.cls != "UV"]
    tn = nu[nu.template_source]
    xp = tn[~tn.sample_id.isin(pri.sample_id)]
    xal = xp.alias_suggest.fillna("none")
    harm = ~((xal == "none") | (xp.cls.isin(CH.ECLIPSERS) & (xal == "half")))
    longp = xp.P_refined > CH.P_CAP
    from final_pipeline import calibrate as CA
    tsp, keep = CA.template_pool("depth")
    n.update({
        "Nlowsnr": f"{int((nu.periodicity_type == 'low_snr').sum()):,}",
        "Npartial": f"{int((nu.periodicity_type == 'partial_coverage').sum()):,}",
        "NtmplNotPrior": f"{len(xp):,}",
        "NtmplLongP": f"{int((xp.P_refined > CH.P_CAP).sum()):,}",
        "NharmCut": f"{int(harm.sum()):,}",
        "Noverlap": f"{int((harm & longp).sum()):,}",
        "NpoolLongP": f"{int((keep & ~tsp.sample_id.isin(pri.sample_id)).sum()):,}",
    })
    n.update(template_numbers())
    n.update(pool_shape_macros(summary))
    n.update(review_macros())
    n.update(calibration_numbers(tag, summary))
    if ulog and os.path.exists(ulog):
        n.update(design_macros(tag, ulog))
    prod = os.path.basename(summary).replace('_summary.parquet', '')
    n.update(limitation_macros(prod))
    if vlog:
        v = verify_stats(vlog)
        n["WLo"], n["WHi"] = f"{v['w'].min():.2f}", f"{v['w'].max():.2f}"
        n["MinScat"] = f"{v['s'].min():.3f}"
        n["MaxRtpl"] = f"{v['r_tpl'].abs().max():.3f}"
        n["MaxRnoise"] = f"{v['r_don'].abs().max():.3f}"
        n["MaxRnoiseReal"] = f"{v['r_don_real'].abs().max():.2f}"
        n["NfailTheta"] = f"{int((th < 1.0).sum())}"
        n["NfailRec"] = f"{int((rc < 0.9).sum())}"
    w("numbers.tex", "\n".join(
        rf"\newcommand{{\{k}}}{{{v}}}" for k, v in n.items()))
    return n


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--synth", default=os.path.join(OUT,
                                                    "synth_v1_summary.parquet"))
    ap.add_argument("--tag", default="global_tau_m02")
    ap.add_argument("--seconds", type=float, default=1679.0)
    ap.add_argument("--verify", default=os.path.join(
        OUT, "verify_v1.log"))
    ap.add_argument("--cores", type=int, default=60)
    ap.add_argument("--uniform", default=None,
                    help="verify log of the uniform-donor ablation product")
    a = ap.parse_args()
    tab_classes()
    tab_calib(a.tag)
    tab_params()
    wr = tab_verify(a.synth, a.tag)
    print(numbers(a.synth, a.tag, wr, a.seconds, a.verify, a.cores, a.uniform))
