#!/usr/bin/env python3
"""The characterization figure: the theta target per class, and where it came from.

Panel (a) is the spec's figure (§Characterization step 4): the per-class theta
distribution on the prior population, whose median is the number S4 calibration
matches.  Panel (b) is not in the spec and exists because the target moved: it
splits each class's shift away from the frozen pipeline's value into the part
caused by changing the estimator and the part caused by preserving the eclipse.

Run (after stages/s2_characterize.py and bench/char_theta_provenance.py):
  python -m final_pipeline.bench.plot_char
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt              # noqa: E402
import numpy as np                           # noqa: E402
import pandas as pd                          # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from final_pipeline import char              # noqa: E402
from final_pipeline.config import OUTPUT_ROOT  # noqa: E402

GOOD, WARN, CRIT = "#0ca30c", "#fab219", "#d03b3b"
BOX_FILL, BOX_EDGE = "#9ec5f4", "#184f95"
INK, MUTED, GRID = "#1a1a19", "#5c5c58", "#d8d8d4"

# The spec's published theta_c, for the classes it lists.  Drawn so the move is
# visible rather than asserted in prose.
SPEC_THETA = dict(RRcd=0.044, HADS=0.061, Cepheids=0.076, RRab=0.093, EW=0.149,
                  ROT=0.531, EA=0.567, GCAS=0.584, YSO=0.595, DSCT=0.752)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--s1", type=Path, default=OUTPUT_ROOT / "s1_refine.parquet")
    ap.add_argument("--table", type=Path, default=OUTPUT_ROOT / "char_table.parquet")
    ap.add_argument("--prov", type=Path,
                    default=OUTPUT_ROOT / "char_theta_provenance.parquet")
    ap.add_argument("--out", type=Path, default=OUTPUT_ROOT / "figures")
    a = ap.parse_args(argv)

    df = pd.read_parquet(a.s1)
    prior = df[char.prior_mask(df)]
    ct = pd.read_parquet(a.table).set_index("cls")
    order = ct.sort_values("theta_med").index.tolist()

    fig = plt.figure(figsize=(13.8, 5.2))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.55, 1], wspace=0.20,
                          left=0.052, right=0.985, top=0.80, bottom=0.145)
    ax, bx = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])

    # ── (a) the spec figure ─────────────────────────────────────────────────
    data = [prior.loc[prior.cls == c, "theta_refined"].dropna().values for c in order]
    bp = ax.boxplot(data, positions=np.arange(len(order)), widths=0.62,
                    patch_artist=True, showfliers=False, whis=(10, 90))
    for b in bp["boxes"]:
        b.set(facecolor=BOX_FILL, edgecolor=BOX_EDGE, lw=1.0)
    for k in ("whiskers", "caps"):
        for w in bp[k]:
            w.set(color=BOX_EDGE, lw=1.0)
    for md in bp["medians"]:
        md.set(color=INK, lw=2.0)

    sx = [i for i, c in enumerate(order) if c in SPEC_THETA]
    sy = [SPEC_THETA[c] for c in order if c in SPEC_THETA]
    ax.plot(sx, sy, "v", ms=7, color=CRIT, zorder=5, ls="none",
            label=r"frozen pipeline's $\theta_c$")
    ax.plot(np.arange(len(order)), [ct.theta_med[c] for c in order], "o", ms=5,
            color=BOX_EDGE, zorder=6, ls="none",
            label=r"$\theta_c$ — the calibration target")
    for i, c in enumerate(order):
        if c in SPEC_THETA:
            ax.plot([i, i], [ct.theta_med[c], SPEC_THETA[c]], color=CRIT, lw=0.9,
                    ls=":", zorder=4)
    ax.set_xticks(np.arange(len(order)))
    ax.set_xticklabels([f"{c}\n{int(ct.n_prior[c]):,}" for c in order], fontsize=8.5)
    ax.set_ylabel(r"$\theta_{\rm refined}$ on the prior population", fontsize=9.5,
                  color=MUTED)
    ax.set_title(r"(a)  the class $\theta$ target S4 must match", fontsize=10.5,
                 color=INK, pad=8, loc="left")
    ax.set_ylim(-0.03, 1.02)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    for s in ax.spines.values():
        s.set_color(GRID)

    # ── (b) attribution ─────────────────────────────────────────────────────
    if a.prov.exists():
        d = pd.read_parquet(a.prov)
        cols = [c for c in d.columns if " | " in c]
        med = d.groupby("cls")[cols].median()
        sp = [c for c in cols if c.startswith("v1 | spec")][0]
        pr = [c for c in cols if c.startswith("v1 | prod")][0]
        hy = [c for c in cols if c.startswith("v2 | spec")][0]
        cl = med.index.tolist()
        cl = [c for c in order if c in cl]
        d_ruler = [med[pr][c] - med[sp][c] for c in cl]
        d_hyg = [med[hy][c] - med[sp][c] for c in cl]
        y = np.arange(len(cl))
        bx.barh(y + 0.19, d_ruler, height=0.36, color=BOX_FILL,
                edgecolor=BOX_EDGE, lw=0.8, label="finer bins + origin averaging")
        bx.barh(y - 0.19, d_hyg, height=0.36, color=GOOD, edgecolor="#0a7a0a",
                lw=0.8, label="PACE-T keeping the eclipse")
        bx.set_yticks(y)
        bx.set_yticklabels(cl, fontsize=8.5)
        bx.axvline(0, color=INK, lw=0.9)
        bx.set_xlabel(r"shift in median $\theta$ from the frozen pipeline",
                      fontsize=9.5, color=MUTED)
        bx.set_title(r"(b)  why the target moved", fontsize=10.5, color=INK,
                     pad=8, loc="left")
        bx.legend(frameon=False, fontsize=8.5, loc="lower left")
        bx.grid(axis="x", color=GRID, lw=0.6)
        bx.set_axisbelow(True)
        for s in bx.spines.values():
            s.set_color(GRID)
        bx.text(0.025, 0.985,
                "the green bar is zero for every class\n"
                "without a narrow eclipse, and only\n"
                "EA and EB move — the dip experiment's\n"
                "result arriving by another route",
                transform=bx.transAxes, ha="left", va="top", fontsize=8,
                color=MUTED)

    fig.suptitle("S2 characterization: the per-class description synthesis draws from",
                 fontsize=12.5, color=INK, x=0.052, ha="left", y=0.945)
    fig.text(0.052, 0.885,
             f"{len(prior):,} prior objects over {len(order)} classes  ·  "
             r"box = quartiles, whiskers = 10–90%  ·  "
             "UV dropped  ·  the median is a target, not a cut",
             fontsize=8.5, color=MUTED, ha="left")

    a.out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(a.out / f"char_theta_by_class.{ext}", dpi=190, facecolor="white")
    print(f"wrote {a.out / 'char_theta_by_class.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
