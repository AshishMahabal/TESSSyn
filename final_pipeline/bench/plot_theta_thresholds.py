#!/usr/bin/env python3
"""Per-class theta box plot, to set the routing thresholds at n_b = 15.

The successor to
`generalization_tess/data_analysis/pipeline_analysis/plot_theta_threshold_boxes.py`,
with three changes forced by what S1 now computes:

*   it plots `theta_cross`, the OUT-OF-SAMPLE statistic `characterize` actually
    routes on, not `theta_refined` (the minimised one).  See S1_REFINE.md,
    "The circularity objection".
*   theta is averaged over 1440/n_b bin origins, so a box is no longer partly a
    picture of where the bin edges happened to fall.
*   n_b = 15, not 10.  theta falls monotonically with n_b, so the inherited
    0.40 / 0.70 cuts do not mean here what they meant in the old figure.  Both
    the inherited cuts and the class structure are drawn so the gap is visible.

Run (after stages/s1_refine.py):
  python -m final_pipeline.bench.plot_theta_thresholds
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
from final_pipeline import pdm, s1                    # noqa: E402
from final_pipeline.config import OUTPUT_ROOT         # noqa: E402

# validated tokens: status palette for the three routing regimes, sequential
# blue for the boxes (one series -- the x axis carries identity, not the hue)
GOOD, WARN, CRIT = "#0ca30c", "#fab219", "#d03b3b"
BOX_FILL, BOX_EDGE = "#9ec5f4", "#184f95"
INK, MUTED = "#1a1a19", "#5c5c58"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", type=Path,
                    default=OUTPUT_ROOT / "s1_refine.parquet")
    ap.add_argument("--out", type=Path, default=OUTPUT_ROOT / "figures")
    ap.add_argument("--column", default="theta_fine")
    a = ap.parse_args(argv)

    df = pd.read_parquet(a.parquet)
    df = df[np.isfinite(df[a.column])]
    # the theta cut only ever applies to objects the drift test called stable
    df = df[df["drift"] < s1.DRIFT_QUASI]
    med = df.groupby("cls")[a.column].median().sort_values()
    classes = med.index.tolist()
    data = [df.loc[df.cls == c, a.column].to_numpy() for c in classes]
    ns = [len(x) for x in data]

    fig, ax = plt.subplots(figsize=(13.0, 5.6))
    for lo, hi, col in ((0.0, s1.THETA_COMPLEX, GOOD),
                        (s1.THETA_COMPLEX, 1.08, CRIT)):
        ax.axhspan(lo, hi, color=col, alpha=0.07, zorder=0, lw=0)

    bp = ax.boxplot(data, positions=np.arange(len(classes)), widths=0.55,
                    patch_artist=True, showfliers=False,
                    medianprops=dict(color=INK, lw=1.6),
                    whiskerprops=dict(color=MUTED, lw=1.0),
                    capprops=dict(color=MUTED, lw=1.0),
                    boxprops=dict(edgecolor=BOX_EDGE, lw=1.0))
    for b in bp["boxes"]:
        b.set_facecolor(BOX_FILL)

    ax.axhline(s1.THETA_COMPLEX, ls="--", c=CRIT, lw=1.6,
               label=rf"$\theta_{{\mathrm{{fine}}}}={s1.THETA_COMPLEX:.2f}$  "
                     rf"clean / complex (fitted, macro-F1 0.747)")
    ax.axhline(s1.THETA_CLEAN, ls=":", c=MUTED, lw=1.2,
               label=rf"$\theta={s1.THETA_CLEAN:.2f}$ / ${s1.THETA_QUASI:.2f}$  "
                     rf"the inherited $n_b=10$ cuts (0.603)")
    ax.axhline(s1.THETA_QUASI, ls=":", c=MUTED, lw=1.2)

    # the number that decides where a cut belongs: how many objects each class
    # would move if the cut shifted, read straight off the box
    ax.set_xticks(np.arange(len(classes)))
    ax.set_xticklabels([f"{c}\n$n$={n:,}" for c, n in zip(classes, ns)],
                       fontsize=9, color=INK)
    ax.set_ylabel(r"fold coherence at fine bins  $\theta_{\mathrm{fine}}$",
                  color=INK)
    ax.set_ylim(-0.02, 1.08)
    ax.set_title(
        rf"Per-class $\theta_{{\mathrm{{fine}}}}$, real TESS cohort "
        rf"($n$={len(df):,}) — the clean / complex cut"
        "\nquasi-periodic objects are separated first by waveform drift, "
        "not by $\\theta$; boxes here are objects with drift $<$ "
        rf"{s1.DRIFT_QUASI:.2f}", fontsize=11, color=INK)
    ax.legend(loc="upper left", frameon=True, fontsize=9)
    ax.grid(axis="y", alpha=0.22, lw=0.6)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.tight_layout()

    a.out.mkdir(parents=True, exist_ok=True)
    stem = a.out / f"theta_by_class_nb{pdm.N_BINS}"
    fig.savefig(stem.with_suffix(".png"), dpi=160)
    fig.savefig(stem.with_suffix(".pdf"))
    plt.close(fig)
    print(f"wrote {stem}.png / .pdf")

    print(f"\n{'class':10s} {'n':>7s} {'q25':>7s} {'median':>7s} {'q75':>7s} "
          f"{'%clean':>7s}  routed")
    for c, x in zip(classes, data):
        band = "clean" if np.median(x) < s1.THETA_COMPLEX else "complex"
        print(f"{c:10s} {len(x):7,d} {np.percentile(x,25):7.3f} "
              f"{np.median(x):7.3f} {np.percentile(x,75):7.3f} "
              f"{100*(x<s1.THETA_COMPLEX).mean():6.1f}%  {band}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
