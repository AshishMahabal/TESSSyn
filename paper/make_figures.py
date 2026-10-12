"""Figures for the synthesis paper.  Every panel is drawn from a pipeline
artifact in final_pipeline/outputs; nothing here is hand-entered except the
uniform-donor column of Fig. 3, which is quoted from the ablation run recorded
in S5_RESYNTH.md and is reproduced by `--donor-match uniform`.

    python make_figures.py [name ...]
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, LogLocator, NullFormatter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import style as S

OUT = os.environ.get("TESS_FP_OUTPUT_ROOT",
                     os.path.join(ROOT, "final_pipeline", "outputs"))


# Which calibration and which delivered product the figures show.  Defaults are
# the run the current draft quotes; `refresh.sh` switches them together.
CAL_TAG = os.environ.get("PAPER_CAL_TAG", "global_tau_m02")
PRODUCT = os.environ.get("PAPER_PRODUCT", "synth_v1")
# the frontier needs a grid that holds both tau regimes; the pre-final run kept
# its tau search in a separate tag
FRONT_GRID, FRONT_REP = (("global_tau", "global_tau_reselect")
                         if CAL_TAG == "global_tau_m02" else (CAL_TAG, CAL_TAG))


def load(name):
    return pd.read_parquet(os.path.join(OUT, name))


# ── Fig. 2 ── two statistics that cannot see a narrow feature ───────────────
def fig_estimators():
    a = load("amplitude_bench.parquet")
    a = a[a.estimator == "multiscale_ptp (proposed)"]
    inj, null = a[a.truth > 0], a[a.truth == 0]
    A0 = 0.2                                       # injected amplitude, mag

    fig, ax = plt.subplots(1, 2, figsize=(S.FULL, 2.35))

    # (a) amplitude recovery against eclipse duty cycle
    for sh, ls, mfc, lab in (("box", "-", "#1b3a6b", "box eclipse"),
                             ("vee", "--", "w", "V eclipse")):
        g = inj[inj.shape_ == sh]
        q = g.groupby("duty").apply(
            lambda x: np.percentile(x.amp / x.truth, [16, 50, 84]),
            include_groups=False)
        lo, med, hi = (np.array([v[i] for v in q.values]) for i in range(3))
        if sh == "box":
            ax[0].fill_between(q.index, lo, hi, color="#1b3a6b", alpha=0.10,
                               lw=0, label="16–84% of hosts")
        ax[0].plot(q.index, med, marker="o" if sh == "box" else "s", ms=2.8,
                   color="#1b3a6b", ls=ls, mfc=mfc, mew=0.8, label=lab)
    n = np.median(null.amp) / A0
    ax[0].axhline(n, color="#a03020", lw=0.8, ls=":")
    ax[0].text(1.7e-3, n + 0.03, "no eclipse injected", color="#a03020",
               fontsize=6, ha="left", va="bottom")
    ax[0].axhline(1.0, color="0.35", lw=0.6)
    ax[0].set_xscale("log")
    ax[0].set_xlabel("eclipse duty cycle")
    ax[0].set_ylabel(r"recovered $\hat{A}/A$")
    ax[0].set_ylim(-0.08, 1.35)
    ax[0].set_xlim(1.5e-3, 0.6)
    ax[0].legend(loc="center right", ncol=1, handlelength=1.8,
                 borderaxespad=0.3)
    ax[0].set_title("(a) multiscale amplitude", loc="left")

    # (b) the cleaner's resolution limit: eclipse floor kept vs measurements/eclipse
    d = load("dip_recovery_npe.parquet")
    d = d[(d.axis == "npe") & (d.cleaning == "v2 PACE-T")].copy()
    d["npe"] = (d.duty * d.P / (2.0 / 1440.0)).round().astype(int)
    cols = {0.05: "#6f8fbf", 0.2: "#1b3a6b", 0.8: "#0a1a33"}
    for dep, col in cols.items():
        g = d[np.isclose(d.depth, dep)].groupby("npe").core_ret.median()
        g = g[g.index <= 40]
        ax[1].plot(g.index, g.values, marker="o", ms=2.6, color=col,
                   label=f"depth {dep:g} mag")
    ax[1].axvline(7, color="0.4", lw=0.6, ls="--")
    ax[1].text(7.6, 0.08, "7 measurements", fontsize=6, color="0.3")
    ax[1].set_xscale("log")
    ax[1].set_xlim(0.9, 40)
    ax[1].set_xticks([1, 2, 4, 7, 10, 20, 40])
    ax[1].set_xticklabels(["1", "2", "4", "7", "10", "20", "40"])
    ax[1].minorticks_off()
    ax[1].set_ylim(-0.04, 1.08)
    ax[1].set_xlabel("measurements inside one eclipse")
    ax[1].set_ylabel("eclipse floor retained")
    ax[1].legend(loc="center right", handlelength=1.8, borderaxespad=0.4)
    ax[1].set_title("(b) cleaning", loc="left")
    for x in ax:
        x.tick_params(which="both", length=2.6)
    fig.subplots_adjust(wspace=0.28)
    S.save(fig, "estimators")


# ── Fig. 7 ── the donor factor: matched product vs the same knobs, uniform donors


def _vcol(path, tag, col):
    txt = open(path).read()
    blk = txt.split(tag, 1)[1].split("\n[", 1)[0].splitlines()
    return {f.split()[0]: float(f.split()[col]) for f in blk
            if len(f.split()) > 2 and f.split()[0] in S.CLASSES}


def fig_donor():
    """Both products share every knob; only the donor draw differs."""
    vm = os.path.join(OUT, f"verify_{PRODUCT.replace('synth_', '')}.log")
    vu = os.path.join(OUT, f"verify_uniform_{PRODUCT.replace('synth_', '')}.log")
    MATCH_W, UNIFORM_W = _vcol(vm, "[3]", -2), _vcol(vu, "[3]", -2)
    REAL_W = _vcol(vm, "[3]", -3)
    MATCH_TH, UNIFORM_TH = _vcol(vm, "[2]", -2), _vcol(vu, "[2]", -2)
    cls = S.CLASSES
    y = np.arange(len(cls))[::-1]
    fig, ax = plt.subplots(1, 2, figsize=(S.FULL, 2.6),
                           gridspec_kw=dict(width_ratios=[1.35, 1]))

    for i, c in zip(y, cls):
        ax[0].plot([UNIFORM_W[c], REAL_W[c]], [i, i], color="0.75", lw=0.8,
                   zorder=1)
    ax[0].scatter([UNIFORM_W[c] for c in cls], y, s=13, marker="o",
                  facecolor="w", edgecolor="#a03020", lw=0.9, zorder=3,
                  label="donor drawn uniformly")
    ax[0].scatter([MATCH_W[c] for c in cls], y, s=13, marker="s",
                  color="#1b3a6b", zorder=3, label="donor drawn noise-matched")
    ax[0].scatter([REAL_W[c] for c in cls], y, s=90, marker="|",
                  color="k", lw=1.4, zorder=4, label="real cohort")
    ax[0].set_yticks(y)
    ax[0].set_yticklabels([S.SHORT[c] for c in cls])
    for t, c in zip(ax[0].get_yticklabels(), cls):
        t.set_color(S.gcol(c))
    ax[0].set_xscale("log")
    ax[0].set_xlabel(r"noise-to-amplitude ratio  $w=\sigma_{\rm w}/(A/2)$")
    ax[0].set_xlim(2e-3, 1.6)
    ax[0].set_ylim(-0.7, len(cls) - 0.3)
    ax[0].legend(loc="upper right", handletextpad=0.3, borderaxespad=0.4)
    ax[0].set_title("(a) the window a synthetic star is placed in", loc="left")

    for i, c in zip(y, cls):
        ax[1].plot([UNIFORM_TH[c], MATCH_TH[c]], [i, i], color="0.75", lw=0.8,
                   zorder=1)
    ax[1].axvspan(0.0, 1.0, color="#a03020", alpha=0.07, lw=0)
    ax[1].axvline(1.0, color="#a03020", lw=0.8)
    ax[1].scatter([UNIFORM_TH[c] for c in cls], y, s=13, marker="o",
                  facecolor="w", edgecolor="#a03020", lw=0.9, zorder=3)
    ax[1].scatter([MATCH_TH[c] for c in cls], y, s=13, marker="s",
                  color="#1b3a6b", zorder=3)
    ax[1].set_yticks(y)
    ax[1].set_yticklabels([])
    ax[1].set_xlabel(r"$\theta_{\rm syn}/\theta_c$")
    ax[1].set_xlim(0.84, 1.56)
    ax[1].set_ylim(-0.7, len(cls) - 0.3)
    ax[1].text(0.995, -0.45, "too easy  ", color="#a03020",
               fontsize=6.5, ha="right", va="bottom")
    ax[1].set_title("(b) and what it costs in fold quality", loc="left")
    for x in ax:
        x.tick_params(which="both", length=2.6)
        x.grid(axis="y", color="0.92", lw=0.5, zorder=0)
        x.set_axisbelow(True)
    fig.subplots_adjust(wspace=0.06)
    S.save(fig, "donor")


# ── Fig. 4 ── the achievable frontier, and the knob that moved it ───────────
def fig_frontier():
    g = load(f"calibration_grid_{FRONT_GRID}.parquet")
    if "stage" in g:                     # the search grid; stage 7 is the
        g = g[g.stage <= 6]              # confirmation re-measurement
    rep = load(f"calibration_report_{FRONT_REP}.parquet").set_index("cls")
    fig, ax = plt.subplots(1, 2, figsize=(S.FULL, 2.5), sharey=True)
    XR, YR = (0.40, 1.85), (0.35, 1.03)
    for a, c in zip(ax, ("GCAS", "YSO")):
        r = rep.loc[c]
        d = g[(g.cls == c) & np.isfinite(g.scatter) & np.isfinite(g.rec)].copy()
        d["sr"] = d.scatter / r.scatter_real   # the grid stores s, the axis s/s_real
        long_, short_ = d[d.tau >= 0.15], d[d.tau <= 0.02]
        a.scatter(long_.sr, long_.rec, s=7, marker="o", facecolor="w",
                  edgecolor="#a03020", lw=0.6, label=r"$\tau=0.15\,T$"
                  " (instrumental)")
        a.scatter(short_.sr, short_.rec, s=7, marker="s", color="#1b3a6b",
                  alpha=0.85, lw=0, label=r"$\tau\leq 0.02\,T$ (astrophysical)")
        a.axvspan(1.0, XR[1], ymin=(0.9 * r.rec_real - YR[0]) / (YR[1] - YR[0]),
                  color="#2e6b3a", alpha=0.10, lw=0)
        a.axvline(1.0, color="k", lw=0.7, ls="--")
        a.axhline(0.9 * r.rec_real, color="k", lw=0.7, ls=":")
        a.plot([r.scatter_ratio], [r.rec_synth], marker="*", ms=9,
               color="#c8a000", mec="k", mew=0.5, ls="none", zorder=5,
               label="adopted")
        a.set_xlim(*XR)
        a.set_ylim(*YR)
        a.set_xlabel(r"$s_{\rm syn}/s_{\rm real}$  (residual scatter)")
        a.set_title(f"{c}", loc="left")
        a.tick_params(which="both", length=2.6)
    ax[0].set_ylabel("period recovery $R_{\\rm syn}$")
    ax[0].text(1.02, 0.56, "scatter floor", fontsize=6, rotation=90,
               va="bottom")
    for a, c in zip(ax, ("GCAS", "YSO")):
        a.text(XR[1] - 0.02, 0.995, "admissible", fontsize=6, color="#2e6b3a",
               ha="right", va="top")
    ax[0].text(XR[0] + 0.01, 0.9 * rep.loc["GCAS"].rec_real + 0.014,
               r"$0.9\,R_{\rm real}$", fontsize=6)
    ax[0].legend(loc="lower left", handletextpad=0.2, borderaxespad=0.4)
    fig.subplots_adjust(wspace=0.06)
    S.save(fig, "frontier")


# ── Fig. 5 ── the acceptance test on the delivered set ──────────────────────
def fig_verify(summary=None, tag="verify"):
    summary = summary or os.path.join(OUT, f"{PRODUCT}_summary.parquet")
    df = pd.read_parquet(summary)
    df["cls"] = df.cls.astype(str)
    ct = load("char_table.parquet").set_index("cls")
    rep = load(f"calibration_report_{CAL_TAG}.parquet").set_index("cls")

    cls = S.CLASSES
    y = np.arange(len(cls))[::-1]
    g = df.groupby("cls")
    th = g.theta_snap.median() / ct.theta_med
    iqr = (g.theta_snap.quantile(.75) - g.theta_snap.quantile(.25)) / \
          (ct.theta_p75 - ct.theta_p25)
    rec = g.recovered.mean() / rep.rec_real
    w = pd.Series(_vcol(os.path.join(OUT, f"verify_{PRODUCT.replace('synth_', '')}.log"),
                        "[3]", -1))            # w_syn / w_real, delivered set

    fig, ax = plt.subplots(1, 4, figsize=(S.FULL, 2.45), sharey=True)
    panels = [(th, r"$\theta_{\rm syn}/\theta_c$", 1.0,
               (0.86, 1.34), "(a) fold quality"),
              (w, r"$w_{\rm syn}/w_{\rm real}$", "band", (0.80, 1.20),
               "(b) noise-to-amplitude"),
              (rec, r"$R_{\rm syn}/R_{\rm real}$", 0.9, (0.84, 1.06),
               "(c) period recoverability"),
              (iqr, r"IQR$_{\rm syn}$/IQR$_{\rm real}$", "target", (0.0, 2.4),
               "(d) spread")]
    for a, (v, lab, floor, xl, ttl) in zip(ax, panels):
        vals = np.array([v.get(c, np.nan) for c in cls])
        if floor == "band":
            a.axvspan(0.9, 1.1, color="#2e6b3a", alpha=0.08, lw=0)
            a.axvline(1.0, color="#2e6b3a", lw=0.8)
        elif floor == "target":
            a.axvline(1.0, color="0.55", lw=0.8, ls=(0, (3, 2)))
        elif floor is not None:
            a.axvspan(xl[0], floor, color="#a03020", alpha=0.07, lw=0)
            a.axvline(floor, color="#a03020", lw=0.8)
        a.scatter(vals, y, s=16, marker="o",
                  color=[S.gcol(c) for c in cls], zorder=3)
        a.set_xlim(*xl)
        a.set_xlabel(lab)
        a.set_title(ttl, loc="left", fontsize=7.5)
        a.grid(axis="y", color="0.92", lw=0.5, zorder=0)
        a.set_axisbelow(True)
        a.tick_params(which="both", length=2.6)
    ax[0].set_yticks(y)
    ax[0].set_yticklabels([S.SHORT[c] for c in cls])
    for t, c in zip(ax[0].get_yticklabels(), cls):
        t.set_color(S.gcol(c))
    ax[0].set_ylim(-0.7, len(cls) - 0.3)
    handles = [plt.Line2D([], [], ls="none", marker="o", ms=4,
                          color=S.GCOL[i], label=S.GNAME[i].replace(" / ", " /\n"))
               for i in range(3)]
    ax[3].legend(handles=handles, loc="lower right", handletextpad=0.1,
                 borderaxespad=0.2, labelspacing=0.3, frameon=False)
    fig.subplots_adjust(wspace=0.09)
    S.save(fig, tag)


FIGS = dict(estimators=fig_estimators, donor=fig_donor, frontier=fig_frontier,
            verify=fig_verify)



# ── Fig. 6 ── what a synthetic star looks like next to a real one ───────────
EXAMPLES = ["RRab", "EW", "EA", "ROT", "DSCT"]


def fig_examples(seed=7):
    import h5py
    sys.path.insert(0, ROOT)
    from final_pipeline.hygiene_switch import prepare_lc
    from final_pipeline import bank

    from final_pipeline import char
    s1 = load("s1_refine.parquet")
    s1 = s1[char.prior_mask(s1)]
    synth = os.path.join(OUT, f"{PRODUCT}.h5")
    donors = os.path.join(OUT, "donors.h5")
    rng = np.random.default_rng(seed)

    fig, ax = plt.subplots(2, len(EXAMPLES), figsize=(S.FULL, 2.95),
                           sharex=True)
    with h5py.File(synth, "r") as fs, h5py.File(donors, "r") as fd:
        scls = np.array([c.decode() for c in fs["cls"][:]])
        soff, sP = fs["offsets"][:], fs["P"][:]
        srow, sth = fs["donor_sample_row"][:], fs["theta_snap"][:]
        sA = fs["amplitude"][:]
        doff = fd["offsets"][:]
        for j, c in enumerate(EXAMPLES):
            # a real member of the class, near the class median fold quality
            # The real example is a typical member: nearest the class median
            # fold quality, then nearest the class median amplitude.  Objects
            # whose light curve folds better at P/2 are excluded, so that a
            # panel never shows a fold the pipeline itself disputes.
            r = s1[(s1.cls == c) & (s1.P_refined > 0) & (s1.amplitude > 0)
                   & (s1.alias_suggest.fillna("none") == "none")].copy()
            near = r.loc[(r.theta_refined - r.theta_refined.median())
                         .abs().nsmallest(300).index]
            row = near.loc[np.abs(np.log(near.amplitude
                                         / near.amplitude.median()))
                           .nsmallest(20).index].sample(
                1, random_state=seed).iloc[0]
            t, m, e, fx = bank.read_raw(row.sample_id, flux=True)
            p = prepare_lc(t, m, e, periods=[float(row.P_refined)], flux=fx)
            _fold(ax[0, j], p.t, p.m, float(row.P_refined), S.gcol(c))
            ax[0, j].set_title(f"{S.SHORT[c]}   $P={row.P_refined:.3f}$ d",
                               loc="left", fontsize=7)

            # a synthetic member drawn at the same fold quality
            k = np.where(scls == c)[0]
            d2 = (np.abs(np.log(sA[k] / float(row.amplitude)))
                  + np.abs(sth[k] - float(row.theta_refined))
                  / max(float(row.theta_refined), 1e-3))
            i = int(k[np.argsort(d2)[int(rng.integers(0, 10))]])
            mg = fs["mag"][soff[i]:soff[i + 1]]
            dr = int(srow[i])
            tt = (fd["time_offset"][doff[dr]:doff[dr + 1]]).astype(float)
            _fold(ax[1, j], tt, mg, float(sP[i]), S.gcol(c))
            ax[1, j].set_title(f"$P={sP[i]:.3f}$ d", loc="left", fontsize=7)

    for j in range(len(EXAMPLES)):        # one magnitude scale per column
        lo = min(ax[r, j].get_ylim()[0] for r in (0, 1))
        hi = max(ax[r, j].get_ylim()[1] for r in (0, 1))
        h = 0.5 * max(hi - lo, 1e-6)
        for r in (0, 1):
            c0 = 0.5 * sum(ax[r, j].get_ylim())
            ax[r, j].set_ylim(c0 - h, c0 + h)
    for a in ax.ravel():
        a.invert_yaxis()
        a.set_xlim(0, 2)
        a.set_xticks([0, 1, 2])
        a.tick_params(which="both", length=2.4, labelsize=6)
        a.yaxis.set_major_locator(plt.MaxNLocator(3))
        a.tick_params(axis="y", pad=1.2)
    for a in ax[1]:
        a.set_xlabel("phase", labelpad=1)
    ax[0, 0].set_ylabel(r"real     $\Delta m$ (mag)", fontsize=7.5)
    ax[1, 0].set_ylabel(r"synthetic     $\Delta m$ (mag)", fontsize=7.5)
    fig.subplots_adjust(wspace=0.42, hspace=0.32)
    S.save(fig, "examples")


def _fold(a, t, m, P, col, nb=180):
    ph = np.mod(t, P) / P
    m = m - np.median(m)
    o = np.argsort(ph)
    ph, m = ph[o], m[o]
    step = max(1, len(ph) // 4000)
    a.plot(np.concatenate([ph[::step], ph[::step] + 1]),
           np.concatenate([m[::step], m[::step]]), ".", ms=0.5, color="0.7",
           rasterized=True)
    e = np.linspace(0, 1, nb + 1)
    k = np.clip(np.digitize(ph, e) - 1, 0, nb - 1)
    md = np.array([np.median(m[k == i]) if (k == i).any() else np.nan
                   for i in range(nb)])
    x = 0.5 * (e[1:] + e[:-1])
    a.plot(np.concatenate([x, x + 1]), np.concatenate([md, md]), "-",
           color=col, lw=0.9)
    lo, hi = np.nanpercentile(m, [0.5, 99.5])
    pad = 0.12 * (hi - lo)
    a.set_ylim(lo - pad, hi + pad)


FIGS["examples"] = fig_examples




# ── Fig. 1 ── the two sample-drawing paths, and what they must share ────────
def fig_schematic():
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

    fig, ax = plt.subplots(figsize=(S.FULL, 2.20))
    ax.set_xlim(-1.5, 101.5); ax.set_ylim(1, 36); ax.axis("off")

    def box(x, y, w, h, title, body, fc="#f4f6f9", ec="#4a5568"):
        ax.add_patch(FancyBboxPatch((x, y), w, h,
                                    boxstyle="round,pad=0.5,rounding_size=1.2",
                                    fc=fc, ec=ec, lw=0.7, zorder=2))
        ax.text(x + w / 2, y + h - 1.8, title, ha="center", va="top",
                fontsize=7.2, fontweight="bold", zorder=3)
        ax.text(x + w / 2, y + h - 5.2, body, ha="center", va="top",
                fontsize=6.1, linespacing=1.35, zorder=3)

    def arrow(pts, col="#4a5568", lw=0.8, ls="-"):
        for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:-1] + [pts[-1]]):
            pass
        for i in range(len(pts) - 1):
            head = "-|>" if i == len(pts) - 2 else "-"
            ax.add_patch(FancyArrowPatch(pts[i], pts[i + 1], lw=lw, color=col,
                                         ls=ls, arrowstyle=head,
                                         mutation_scale=7, shrinkA=0,
                                         shrinkB=0, zorder=1))

    box(0, 15, 19, 19, "real cohort",
        "68,818 periodic targets\n11 classes\n2-min cadence", fc="#eef2f7")
    box(24, 24, 22, 10, "what is reused",
        "template: shape in phase\nwindow: $t$, $\\sigma$, $\\sigma_{\\rm ex}$",
        fc="#eef2f7")
    box(24, 12, 22, 10, "what is measured",
        "63,458: priors, $\\theta_c$, $s$\nclass $w$ distributions; $R$", fc="#eef2f7")

    box(52, 23, 21, 12, "calibration",
        "800 curves / cell, pick\nconfirmed on 4000;\nmeets floors + constraints",
        fc="#fdf3ee", ec="#a03020")
    box(52, 8, 21, 12, "product",
        "165,000 curves\nsame six knobs", fc="#eef3ee", ec="#2e6b3a")
    box(78, 16, 22, 12, "acceptance test",
        "re-measure $\\theta$, $s$,\n$w$, $R$ on the paint")

    arrow([(19, 27), (24, 29)])
    arrow([(19, 21), (24, 17)])
    arrow([(46, 29), (52, 29)])
    arrow([(46, 19), (52, 26)])
    arrow([(46, 15), (52, 14)])
    arrow([(62.5, 23), (62.5, 20)], col="#a03020")
    ax.text(63.8, 21.5, "knobs", fontsize=6.2, color="#a03020", va="center")
    arrow([(73, 14), (78, 20)], col="#2e6b3a")
    arrow([(89, 16), (89, 4.0), (35, 4.0), (35, 12)])
    ax.text(62, 4.9, "verified against the floors it was calibrated to",
            fontsize=6.2, ha="center", va="bottom")

    # the four draws both paths must make identically
    ax.plot([50.2, 49.2, 49.2, 50.2], [35, 34, 21.5, 20.5], color="#c8a000",
            lw=0.9, solid_joinstyle="miter", zorder=1)
    ax.text(47.9, 27.75, "same draw", fontsize=6.2, color="#b08c00",
            ha="center", va="center", rotation=90, fontweight="bold")


    S.save(fig, "schematic")


FIGS["schematic"] = fig_schematic

# ── Fig. T ── template selection: the ladder, the winners, two fits ─────────
LADDER_CLS = ["RRab", "EA", "EW", "ROT", "GCAS", "DSCT"]


def _cv(v):
    """Held-out CV score to three significant figures."""
    if v >= 1e4:
        e = int(np.floor(np.log10(v)))
        return f"${v / 10 ** e:.1f}\\times10^{{{e}}}$"
    return f"{v:.3g}"


def fig_templates(seed=11):
    sys.path.insert(0, ROOT)
    from final_pipeline import templates as T
    from final_pipeline.stages.s3_templates import fold_one, seed_of
    lad = load("template_cv_ladder.parquet")
    ts = load("templates_summary.parquet")
    ts = ts[ts.cls != "UV"]
    orders = list(T.ORDERS)

    fig = plt.figure(figsize=(S.FULL, 4.4))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.05], hspace=0.62,
                          wspace=0.30)

    # (a) median blocked CV along the ladder, relative to each class's best
    a = fig.add_subplot(gs[0, 0])
    for c in LADDER_CLS:
        d = lad[lad.cls == c]
        cv = np.array([np.median(d[f"cv_block_{o}"]) for o in orders])
        a.plot(orders, cv / np.nanmin(cv), marker="o", ms=2.6,
               color=S.gcol(c), ls="-" if S.GROUP[c] != 2 else "--",
               label=S.SHORT[c])

    a.set_yscale("log")
    a.set_xticks(orders)
    a.set_xlim(1, 17)
    a.legend(loc="upper right", fontsize=5.8, ncol=2, handlelength=1.4,
             columnspacing=0.8, borderaxespad=0.3)
    a.set_xlabel("Fourier order $o$")
    a.set_ylabel(r"median CV$(o)$ / best order")
    a.set_title("(a) blocked CV along the ladder", loc="left")

    # (b) which order each scoring rule picks, pooled over classes
    b = fig.add_subplot(gs[0, 1])
    rules = [("cv_block", "blocked CV (adopted)", "#1b3a6b"),
             ("cv_inter", "interleaved CV", "#a03020"),
             ("bic_err", "BIC, formal errors", "#c8a000")]
    w = 0.26
    for k, (pre, lab, col) in enumerate(rules):
        pick = lad[[f"{pre}_{o}" for o in orders]].idxmin(1)
        pick = pick.str.rsplit("_", n=1).str[-1].astype(int)
        fr = pick.value_counts(normalize=True).reindex(orders, fill_value=0)
        b.bar(np.arange(len(orders)) + (k - 1) * w, 100 * fr.values, w,
              color=col, label=lab, lw=0)
    b.set_xticks(np.arange(len(orders)))
    b.set_xticklabels(orders)
    b.set_xlabel("selected order")
    b.set_ylabel("objects (%)")
    b.legend(loc="upper left", handlelength=1.0, borderaxespad=0.2, frameon=False)
    b.set_title("(b) what each rule selects", loc="left")

    # (c) the winner by class, over the whole cohort
    c_ = fig.add_subplot(gs[0, 2])
    fam = ts.fitter.str.replace(r"\d+$", "", regex=True)
    lo = ts.fitter.isin(["fourier2", "fourier4"])
    mid = ts.fitter.isin(["fourier6", "fourier8"])
    hi = ts.fitter.isin(["fourier12", "fourier16"])
    parts = [(r"Fourier $o\leq4$", lo, "#9fb3cf"),
             ("$o=6,8$", mid, "#5b7aa8"),
             (r"$o\geq12$", hi, "#1b3a6b"),
             ("GP", fam == "gp", "#2e6b3a"),
             ("binned", fam == "binned", "0.7")]
    cls = S.CLASSES
    y = np.arange(len(cls))[::-1]
    left = np.zeros(len(cls))
    for lab, msk, col in parts:
        v = np.array([100 * msk[ts.cls == k].mean() for k in cls])
        c_.barh(y, v, left=left, color=col, lw=0, height=0.72, label=lab)
        left += v
    c_.set_yticks(y)
    c_.set_yticklabels([S.SHORT[k] for k in cls], fontsize=6.3)
    for tl, k in zip(c_.get_yticklabels(), cls):
        tl.set_color(S.gcol(k))
    c_.set_xlim(0, 100)
    c_.set_xlabel("winning model (%)")
    c_.legend(loc="upper right", bbox_to_anchor=(1.0, -0.27), ncol=5,
              fontsize=5.8, handlelength=0.9, handletextpad=0.3,
              columnspacing=0.8, borderaxespad=0.0, frameon=False)
    c_.set_title("(c) winner, all 64,812 curves", loc="left")

    # (d)-(f) three real folds and what the ladder does to them
    ex = [("EA", "gp"), ("ROT", "gp"), ("DSCT", None)]
    for j, (c, win) in enumerate(ex):
        a = fig.add_subplot(gs[1, j])
        if c == "EA":
            # a narrow eclipse, where order 16 is the binding ceiling: the
            # benchmark objects whose GP held-out error is under half the
            # best Fourier order's (16% of EA), nearest their median SNR
            cvf = lad[[f"cv_block_{o}" for o in orders]].min(1)
            nar = lad[(lad.cls == "EA") & (lad.cv_block_gp < 0.5 * cvf)]
            d = ts[ts.sample_id.isin(nar.sample_id) & ts.qc_pass]
        else:
            d = ts[(ts.cls == c) & ts.qc_pass] if win else ts[(ts.cls == c)]
            if win:
                d = d[d.fitter == win]
            d = d[d.n_points.between(14000, 19000)]
        row = d.loc[(d.template_snr - d.template_snr.median()).abs()
                    .nsmallest(min(15, len(d))).index].sample(
                        1, random_state=seed).iloc[0]
        t, m, e, ph = fold_one(row.sample_id, float(row.P_refined))
        sig = T.real_sigma(ph, m)
        cvs, tm = T.fourier_cv_and_fit(ph, m, sig)
        m0 = np.median(m)
        st = max(1, m.size // 3000)
        o_ = np.argsort(ph)[::st]
        a.plot(ph[o_], m[o_] - m0, ".", ms=0.5, color="0.72", rasterized=True)
        g = T.GRID
        a.plot(g, tm[2] - m0, color="#c8a000", lw=0.9,
               label=f"$o{{=}}2$: {_cv(cvs[2])}")
        a.plot(g, tm[16] - m0, color="#a03020", lw=0.8,
               label=f"$o{{=}}16$: {_cv(cvs[16])}")
        if True:                       # the GP now contests every class
            cvg = T.gp_cv(ph, m, sig, seed=seed_of(row.sample_id))
            gp = T.gp_predict(ph, m, sig, g, seed=seed_of(row.sample_id))
            a.plot(g, gp - m0, color="#2e6b3a", lw=1.1,
                   label=f"GP: {_cv(cvg)}")
        a.invert_yaxis()
        a.set_xlim(0, 1)
        lo_, hi_ = np.percentile(m - m0, [0.3, 99.7])
        pad = 0.15 * (hi_ - lo_)
        a.set_ylim(hi_ + pad, lo_ - pad)
        a.yaxis.set_major_locator(plt.MaxNLocator(3))
        a.set_xlabel("phase")
        if j == 0:
            a.set_ylabel(r"$\Delta m$ (mag)")
        # below the axis, never on the fold
        a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.30), ncol=3,
                 fontsize=5.6, handlelength=0.9, handletextpad=0.3,
                 columnspacing=0.7, borderaxespad=0.0, frameon=False)
        a.set_title(f"({'def'[j]}) {S.SHORT[c]}, SNR {row.template_snr:.0f}",
                    loc="left")
        if c == "EA":                   # the eclipse, not the whole cycle
            k = np.argmax(tm[16])
            a.set_xlim(max(0, g[k] - 0.06), min(1, g[k] + 0.06))
            ez = np.abs(g - g[k]) < 0.06
            lo2 = min(tm[16][ez].min(), gp[ez].min()) - m0
            hi2 = max(tm[16][ez].max(), gp[ez].max()) - m0
            pad2 = 0.12 * (hi2 - lo2)
            a.set_ylim(hi2 + pad2, lo2 - pad2)
    for a in fig.axes:
        a.tick_params(which="both", length=2.4)
    S.save(fig, "templates")


FIGS["templates"] = fig_templates


def fig_transfer():
    """Transfer to real photometry: one regressor trained on the calibrated set
    and on the naive control, scored on real hold-out curves."""
    import json
    import matplotlib.pyplot as plt
    c = load("transfer_calibrated_v6.parquet"); v = load("transfer_naive_v6.parquet")
    fig, ax = plt.subplots(1, 2, figsize=(S.FULL, 2.3))
    y = np.arange(len(S.CLASSES))
    for k, (col, lab, key) in enumerate([(0, "recovered within 10%", "hit"),
                                          (1, r"median $\bar\theta(\hat P)/\bar\theta(P_{\rm ref})$", "ratio")]):
        a = ax[col]
        for j, cls in enumerate(S.CLASSES):
            cc, vv = c[c.cls == cls], v[v.cls == cls]
            f = (lambda d: d[key].mean()) if key == "hit" else (lambda d: d[key].median())
            a.plot([f(vv), f(cc)], [j, j], color="0.7", lw=1.2, zorder=1)
            a.plot(f(vv), j, "o", mfc="white", mec=S.gcol(cls), ms=4.5, zorder=2)
            a.plot(f(cc), j, "o", color=S.gcol(cls), ms=4.5, zorder=3)
        a.set_yticks(y); a.set_yticklabels([S.SHORT[x] for x in S.CLASSES]); a.invert_yaxis()
        a.set_xlabel(lab); a.grid(axis="x", lw=0.3, alpha=0.5)
        n = c.groupby("cls").size()
        if col == 0:
            for j, cls in enumerate(S.CLASSES):
                a.text(1.02, j, f"{int(n[cls])}", va="center", fontsize=6, color="0.4",
                       transform=a.get_yaxis_transform())
            a.set_xlim(0.3, 1.02)
        else:
            a.axvline(1, color="k", lw=0.6, ls=":"); a.set_xlim(0.95, 2.05)
    ax[0].plot([], [], "o", color="k", ms=4.5, label="trained on the calibrated set")
    ax[0].plot([], [], "o", mfc="white", mec="k", ms=4.5, label="trained on the naive set")
    ax[0].legend(loc="upper left", fontsize=6.5, frameon=False)
    ax[0].set_title("(a) real hold-out curves, harmonic-aware", loc="left")
    ax[1].set_title("(b) fold quality at the predicted period", loc="left")
    fig.tight_layout(w_pad=1.5)
    S.save(fig, "transfer")


FIGS["transfer"] = fig_transfer


def fig_buildup(cls="DSCT", seed=3):
    """One delivered curve, built up mechanism by mechanism with the same
    template, window, period, amplitude and random stream as the product."""
    import h5py
    import matplotlib.pyplot as plt
    from final_pipeline import calibrate as C, paint as PA
    from final_pipeline.stages import s5_resynth as R
    ct = load("char_table.parquet").set_index("cls"); row = ct.loc[cls]
    d = load(f"{os.environ.get('PAPER_PRODUCT', 'synth_v6')}_summary.parquet")
    d = d[(d.cls == cls) & ~d.is_partial]
    d = d[np.abs(np.log10(d.P) - np.log10(d.P.median())) < 0.1]   # a typical period
    d = d[np.abs(np.log(d.het_mult)) < 0.25]                        # and a typical multiplier
    # the class-median amplitude, so the panel is typical rather than loud
    x = d.iloc[(d.amplitude - d.amplitude.median()).abs().argsort().values[seed]]
    with h5py.File(os.path.join(OUT, "templates.h5")) as tf, \
         h5py.File(os.path.join(OUT, "donors.h5")) as df:
        shape = tf["shape"][int(x.template_index)]; grid = tf["phase_grid"][:].astype(float)
        m0 = float(tf["m0"][int(x.template_index)])
        off = df["offsets"][:]; dr = int(x.donor_sample_row)
        t = df["time_offset"][off[dr]:off[dr + 1]].astype(float); t = t - t[0]
        e = df["magerr"][off[dr]:off[dr + 1]].astype(float)
        sx = float(np.nan_to_num(df["sigma_excess"][dr]))
    u = float(x.het_mult); P, A = float(x.P), float(x.amplitude)
    kind = C.amod_kind_for(cls)
    steps = [("template on the real window", dict(eta=0, red=0, drift=0, asym=0, two=False, out=0, e=0, sx=0)),
             (r"+ rise/fall warp $\kappa$", dict(eta=0, red=0, drift=0, asym=x.asym_s, two=False, out=0, e=0, sx=0)),
             (r"+ amplitude envelope $\eta$", dict(eta=row.drift_amp * u, red=0, drift=0, asym=x.asym_s, two=False, out=0, e=0, sx=0)),
             (r"+ second modes $\beta$", dict(eta=row.drift_amp * u, red=0, drift=0, asym=x.asym_s, two=bool(row.two_freq), out=0, e=0, sx=0)),
             (r"+ phase wander $\delta$, red noise $\rho$", dict(eta=row.drift_amp * u, red=row.red_frac * u, drift=row.phase_drift * u, asym=x.asym_s, two=bool(row.two_freq), out=0, e=0, sx=sx)),
             ("+ white noise, outliers: delivered", dict(eta=row.drift_amp * u, red=row.red_frac * u, drift=row.phase_drift * u, asym=x.asym_s, two=bool(row.two_freq), out=x.outlier_frac, e=1, sx=sx))]
    ncyc = 8; win = t < ncyc * P
    fig, ax = plt.subplots(len(steps), 1, figsize=(S.COL, 4.6), sharex=True)
    for a, (lab, k) in zip(ax, steps):
        rng = np.random.default_rng(R.SEED * R.WORKER_STRIDE + int(x.job))
        kn = C.knobs_for(x.route, k["eta"], k["red"], k["drift"], k["asym"], k["two"], k["out"],
                         beat=row.beat_scale, red_tau_frac=row.red_tau_frac, amod_kind=kind)
        m = PA.paint(rng, shape, grid, P, A, m0, t, e * k["e"], k["sx"], x.route, kn)
        a.plot(t[win] / P, m[win] - m0, ".", ms=1.2 if k["e"] else 0, lw=0.6, color=S.gcol(cls),
               ls="-" if not k["e"] else "none")
        a.set_ylim(-1.6 * A, 1.6 * A) if k["e"] else a.set_ylim(-0.8 * A, 0.8 * A)
        a.invert_yaxis(); a.text(0.01, 0.92, lab, transform=a.transAxes, fontsize=6.5, va="top")
        a.set_yticks([-0.5 * A, 0, 0.5 * A]); a.set_yticklabels([f"{-0.5*A:+.3f}", "0", f"{0.5*A:+.3f}"], fontsize=5.5)
        a.tick_params(length=2)
    ax[-1].set_xlabel("time / $P$"); ax[2].set_ylabel(r"$\Delta m$ (mag)")
    ax[0].set_title(f"{S.SHORT[cls]}, $P={P:.4f}$ d, $A={A:.4f}$ mag", loc="left", fontsize=7)
    fig.tight_layout(h_pad=0.15)
    S.save(fig, "buildup")


FIGS["buildup"] = fig_buildup


if __name__ == "__main__":
    S.setup()
    want = sys.argv[1:] or list(FIGS)
    for k in want:
        FIGS[k]()
