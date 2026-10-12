#!/usr/bin/env python3
"""The S3 figure: which fitter won, which templates pass QC, and what a template
looks like when the eclipse survived to be fitted.

Panels (a) and (b) are the stage's own accounting.  Panel (c) is the one that
matters for this pipeline: the same real detached eclipsers, folded at the same
refined period and fitted by the same code, differing only in whether the
photometry went through the old 5-sigma-MAD clip or PACE-T.  The template is
the object S5 paints, so this is where the hygiene decision finally becomes
visible as a shape.

Run (after stages/s3_templates.py):
  python -m final_pipeline.bench.plot_templates
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt          # noqa: E402
import numpy as np                       # noqa: E402
import pandas as pd                      # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from final_pipeline import bank, hygiene_switch, templates as T   # noqa: E402
from final_pipeline.config import OUTPUT_ROOT                     # noqa: E402

GOOD, WARN, CRIT = "#0ca30c", "#fab219", "#d03b3b"
BLUES = ["#dbe8fa", "#9ec5f4", "#5a9bea", "#2c6fc4", "#184f95", "#0d3161"]
INK, MUTED, GRID = "#1a1a19", "#5c5c58", "#d8d8d4"


def _refit(sid, P, cls, version):
    raw = bank.read_raw(sid, flux=True)
    p = hygiene_switch.prepare_lc(*raw[:3], periods=[P], flux=raw[3],
                                  version_=version)
    t, m, e = p.t, p.m, p.e
    ph = ((t - t[0]) % P) / P
    sig = T.real_sigma(ph, m)
    cvs, tmpls = T.fourier_cv_and_fit(ph, m, sig)
    fin = {k: v for k, v in cvs.items() if np.isfinite(v)}
    k = min(fin, key=fin.get) if fin else 2
    return ph, m, tmpls[k], k, m.size


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", type=Path,
                    default=OUTPUT_ROOT / "templates_summary.parquet")
    ap.add_argument("--n-examples", type=int, default=3)
    ap.add_argument("--n-candidates", type=int, default=40,
                    help="EA objects refitted under both hygienes "
                         "to choose the three shown")
    ap.add_argument("--out", type=Path, default=OUTPUT_ROOT / "figures")
    a = ap.parse_args(argv)

    tm = pd.read_parquet(a.summary)
    fam = tm.fitter.str.replace(r"\d+$", "", regex=True)
    tm = tm.assign(family=np.where(fam == "fourier",
                                   "Fourier k=" + tm.fitter.str[7:], fam))

    fig = plt.figure(figsize=(14.2, 8.4))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.05], hspace=0.42,
                          wspace=0.26, left=0.055, right=0.985, top=0.87,
                          bottom=0.075)
    ax = fig.add_subplot(gs[0, :2])
    bx = fig.add_subplot(gs[0, 2])

    # ── (a) fitter chosen, by class ─────────────────────────────────────────
    ct = pd.crosstab(tm.cls, tm.family, normalize="index") * 100
    cols = [c for c in ["Fourier k=2", "Fourier k=4", "Fourier k=6",
                        "Fourier k=8", "Fourier k=12", "Fourier k=16"]
            if c in ct.columns]
    ct = ct.reindex(columns=cols + [c for c in ("gp", "binned", "supersmoother")
                                    if c in ct.columns], fill_value=0)
    order = ct.sort_values("gp" if "gp" in ct else cols[0]).index
    left = np.zeros(len(order))
    palette = dict(zip(cols, BLUES[:len(cols)]))
    palette["gp"] = GOOD
    palette["binned"] = WARN
    palette["supersmoother"] = CRIT
    for c in ct.columns:
        v = ct.loc[order, c].values
        ax.barh(np.arange(len(order)), v, left=left, height=0.72,
                color=palette.get(c, MUTED), edgecolor="white", lw=0.6,
                label=c if c != "gp" else "periodic GP")
        left += v
    ax.set_yticks(np.arange(len(order)))
    ax.set_yticklabels(order, fontsize=9)
    ax.set_xlim(0, 100)
    ax.set_xlabel("% of the class", fontsize=9, color=MUTED)
    ax.set_title("(a)  which fitter blocked-CV chose", fontsize=10.5, color=INK,
                 pad=8, loc="left")
    ax.legend(frameon=False, fontsize=7.6, ncol=5, loc="upper center",
              bbox_to_anchor=(0.5, -0.17))
    for s in ax.spines.values():
        s.set_color(GRID)

    # ── (b) qc_pass ─────────────────────────────────────────────────────────
    q = tm.groupby("cls").qc_pass.mean().reindex(order) * 100
    bx.barh(np.arange(len(order)), q.values, height=0.72, color="#9ec5f4",
            edgecolor="#184f95", lw=0.8)
    bx.set_yticks(np.arange(len(order)))
    bx.set_yticklabels([])
    bx.set_xlim(0, 100)
    bx.set_xlabel("% qc_pass", fontsize=9, color=MUTED)
    bx.set_title("(b)  QC", fontsize=10.5, color=INK, pad=8, loc="left")
    bx.axvline(100 * tm.qc_pass.mean(), color=CRIT, ls=":", lw=1.2)
    bx.text(100 * tm.qc_pass.mean() + 2, len(order) - 0.6,
            f"cohort {100*tm.qc_pass.mean():.0f}%", fontsize=7.5, color=CRIT)
    for s in bx.spines.values():
        s.set_color(GRID)

    # ── (c) the same eclipsers under both hygienes ──────────────────────────
    s1 = pd.read_parquet(OUTPUT_ROOT / "s1_refine.parquet",
                         columns=["sample_id", "cls", "P_refined", "amplitude",
                                  "periodicity_type"])
    ea = s1[(s1.cls == "EA") & (s1.periodicity_type == "clean_periodic")
            & (s1.amplitude > 0.15)]
    cand = ea.sample(min(a.n_candidates, len(ea)), random_state=3)

    # Choose the examples by measured damage rather than at random, and span the
    # distribution deliberately: the effect is real but NOT universal, and three
    # arbitrary draws would either oversell it or hide it depending on the seed.
    # A wide-duty eclipse survives the clip intact and belongs in the figure.
    scored = []
    for _, r in cand.iterrows():
        try:
            _, _, t1, _, _ = _refit(r.sample_id, r.P_refined, r.cls, "v1")
            _, _, t2, _, _ = _refit(r.sample_id, r.P_refined, r.cls, "v2")
        except Exception:
            continue
        # Scored on the robust amplitude the shape is actually normalised by,
        # not raw peak-to-peak: a sparser v1 fit rings, and raw ptp would rank a
        # Gibbs overshoot as v1 "preserving more signal".
        d1, d2 = T.norm_amplitude(t1), T.norm_amplitude(t2)
        if d1 > 0:
            scored.append((d2 / d1, r))
    scored.sort(key=lambda x: -x[0])
    if not scored:
        picks = []
    else:
        q = [0.05, 0.5, 0.95][:a.n_examples]      # worst damage -> none
        picks = [scored[min(int(x * (len(scored) - 1)), len(scored) - 1)]
                 for x in q]
    print("  panel (c) examples, depth ratio v2/v1: "
          + ", ".join(f"{r:.2f}x" for r, _ in picks))

    for j, (ratio, row) in enumerate(picks):
        cx = fig.add_subplot(gs[1, j])
        for ver, col, lab in (("v1", CRIT, "5$\\sigma$-MAD clip"),
                              ("v2", GOOD, "PACE-T")):
            try:
                ph, m, tmpl, k, n = _refit(row.sample_id, row.P_refined,
                                           row.cls, ver)
            except Exception:
                continue
            if ver == "v2":
                cx.plot(ph, m - np.median(m), ".", ms=1.0, color="#c8c8c4",
                        zorder=1, rasterized=True)
            cx.plot(T.GRID, tmpl - np.median(tmpl), lw=2.0, color=col,
                    zorder=3, label=f"{lab}  (k={k})")
        cx.invert_yaxis()
        cx.set_xlabel("phase", fontsize=9, color=MUTED)
        if j == 0:
            cx.set_ylabel("template, mag (fainter up)", fontsize=9, color=MUTED)
        # Annotate with PHASE SUPPORT, not just the depth ratio.  Depth alone
        # is misleading here: where the clip empties the eclipse window the
        # order-16 fit extrapolates, and it can overshoot as easily as collapse,
        # so a v1 template that looks deeper is not preserving anything.
        sup = np.nan
        try:
            j = int(np.argmax(tmpl - np.median(tmpl)))
            phi0 = T.GRID[j]
            ph1, _, _, _, _ = _refit(row.sample_id, row.P_refined, row.cls, "v1")
            inw = lambda q: np.abs((q - phi0 + 0.5) % 1.0 - 0.5) < 0.05
            sup = 100 * inw(ph1).sum() / max(inw(ph).sum(), 1)
        except Exception:
            pass
        cx.set_title(f"{row.sample_id[-10:]}   EA, P={row.P_refined:.3f} d",
                     fontsize=9, color=INK, pad=6)
        cx.text(0.02, 0.04,
                f"depth $\\times${ratio:.2f} under PACE-T\n"
                + (f"the clip left {sup:.0f}% of the eclipse window"
                   if np.isfinite(sup) else ""),
                transform=cx.transAxes, fontsize=7.6, va="bottom",
                color=CRIT if (np.isfinite(sup) and sup < 30) else MUTED)
        cx.legend(frameon=False, fontsize=7.5, loc="lower right")
        cx.grid(color=GRID, lw=0.5)
        cx.set_axisbelow(True)
        for s in cx.spines.values():
            s.set_color(GRID)

    fig.text(0.055, 0.505, "(c)  the same detached eclipsers, same period, same "
             "fitter — only the hygiene differs; chosen to span the range of "
             "damage, worst first", fontsize=10.5, color=INK)
    fig.suptitle("S3 templates: the folded morphology S5 paints",
                 fontsize=12.5, color=INK, x=0.055, ha="left", y=0.955)
    fig.text(0.055, 0.912,
             f"{len(tm):,} template-source curves  ·  blocked time CV over "
             "Fourier orders {2,4,6,8,12,16}, contested by a periodic GP on the "
             "smooth classes", fontsize=8.5, color=MUTED, ha="left")

    a.out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(a.out / f"templates.{ext}", dpi=185, facecolor="white")
    print(f"wrote {a.out / 'templates.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
