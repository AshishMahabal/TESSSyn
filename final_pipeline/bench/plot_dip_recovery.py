#!/usr/bin/env python3
"""The dip experiment as one figure: what survives, and where the real EBs are.

Three panels.  The two heatmaps are the same measurement under the two cleanings
and share a colour scale, so the comparison is read off directly rather than
inferred from two differently-scaled images.  The third panel is the honest
part: PACE-T does have a failure boundary, it is a cadences-per-eclipse
boundary, and the panel puts the real cohort's distribution on the same axis so
the reader can see how far the population sits from it.

Run (after bench/dip_recovery.py):
  python -m final_pipeline.bench.plot_dip_recovery
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt                       # noqa: E402
import numpy as np                                    # noqa: E402
import pandas as pd                                   # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from final_pipeline.config import OUTPUT_ROOT         # noqa: E402

GOOD, WARN, CRIT = "#0ca30c", "#fab219", "#d03b3b"
INK, MUTED, GRID = "#1a1a19", "#5c5c58", "#d8d8d4"
CAD = 2.0 / 1440.0

# Diverging red -> amber -> green on "fraction of the eclipse that survives":
# the quantity has a meaningful bad end and a meaningful good end, and 0.5 is
# not a neutral midpoint, so the amber is placed at 0.5 only as a waypoint.
CMAP = LinearSegmentedColormap.from_list("ret", [CRIT, "#e8a33d", "#f0e6c8",
                                                 "#7ec97e", GOOD])


def _heat(ax, piv, title, show_y):
    im = ax.imshow(piv.values, origin="lower", aspect="auto", cmap=CMAP,
                   vmin=0, vmax=1)
    ax.set_xticks(range(len(piv.columns)))
    ax.set_xticklabels([f"{c:g}" for c in piv.columns], fontsize=8)
    ax.set_yticks(range(len(piv.index)))
    ax.set_yticklabels([f"{r*100:g}%" for r in piv.index] if show_y else [],
                       fontsize=8)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            v = piv.values[i, j]
            if np.isfinite(v):
                ax.text(j, i, f"{v:.2f}".lstrip("0") if v < 1 else "1.0",
                        ha="center", va="center", fontsize=7,
                        color="white" if v < 0.30 else INK)
    ax.set_title(title, fontsize=10, color=INK, pad=8)
    ax.set_xlabel("injected eclipse depth (mag)", fontsize=9, color=MUTED)
    if show_y:
        ax.set_ylabel("eclipse duration (% of period)", fontsize=9, color=MUTED)
    for s in ax.spines.values():
        s.set_color(GRID)
    return im


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", type=Path,
                    default=OUTPUT_ROOT / "dip_recovery.parquet")
    ap.add_argument("--anchor", type=Path,
                    default=OUTPUT_ROOT / "dip_recovery_anchor.parquet")
    ap.add_argument("--npe", type=Path,
                    default=OUTPUT_ROOT / "dip_recovery_npe.parquet",
                    help="the boundary sweep; falls back to deriving the axis "
                         "from the plane, which covers it far more thinly")
    ap.add_argument("--metric", default="depth_ret")
    ap.add_argument("--out", type=Path, default=OUTPUT_ROOT / "figures")
    a = ap.parse_args(argv)

    df = pd.read_parquet(a.parquet)
    pl = df[df.axis == "plane"]
    anch = pd.read_parquet(a.anchor) if a.anchor.exists() else None

    fig = plt.figure(figsize=(14.6, 5.0))
    gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 0.055, 0.95], wspace=0.30,
                          left=0.052, right=0.972, top=0.795, bottom=0.155)
    axes = [fig.add_subplot(gs[0, i]) for i in (0, 1, 3)]
    cax = fig.add_subplot(gs[0, 2])

    for k, (cname, label) in enumerate([
            ("v1 5sig MAD x3", "v1  —  iterative 5$\\sigma$-MAD clip (the old pipeline)"),
            ("v2 PACE-T", "v2  —  PACE-T (what ships now)")]):
        piv = pl[pl.cleaning == cname].pivot_table(
            index="duty", columns="depth", values=a.metric, aggfunc="median")
        im = _heat(axes[k], piv, label, show_y=(k == 0))

    cb = fig.colorbar(im, cax=cax)
    cb.ax.yaxis.set_ticks_position("left")
    cb.ax.yaxis.set_label_position("left")
    cb.set_label("measured depth / true depth", fontsize=8, color=MUTED,
                 labelpad=4)
    cb.ax.tick_params(labelsize=7)
    cb.outline.set_edgecolor(GRID)

    # Panel 3: the boundary, and where the cohort sits relative to it.
    ax = axes[2]
    if a.npe.exists():
        d = pd.read_parquet(a.npe)
        d = d[d.axis == "npe"].copy()
    else:
        d = df[df.axis == "plane"].copy()
    d["npe"] = (d.duty * d.P / CAD).round()
    for cname, col, lab in [("v1 5sig MAD x3", CRIT, "v1 5$\\sigma$-MAD"),
                            ("v2 PACE-T", GOOD, "v2 PACE-T")]:
        g = (d[(d.cleaning == cname) & (d.depth >= 0.20)]
             .groupby("npe").core_ret.median().dropna())
        ax.plot(g.index.values, g.values, "-o", ms=3.5, lw=1.8,
                color=col, label=lab, zorder=3)
    ax.set_xscale("log")
    ax.set_xlim(1.6, 420)
    ax.set_ylim(-0.04, 1.08)
    ax.set_xlabel("cadences on the floor of ONE eclipse   "
                  "(eclipses $\\geq$0.2 mag)", fontsize=9, color=MUTED)
    ax.set_ylabel("eclipse floor retained", fontsize=9, color=MUTED)
    ax.set_title("v1 has no boundary; PACE-T's is at 7 cadences", fontsize=10,
                 color=INK, pad=8)
    ax.axvline(7, color=MUTED, ls=":", lw=1.2, zorder=1)
    ax.text(7.7, 0.10, "PACE-T's limit\n$\\approx$7 cadences", fontsize=7.5,
            color=MUTED, va="bottom")

    if anch is not None and len(anch):
        npe = (anch.duty_floor * anch.P / CAD).replace([np.inf, -np.inf], np.nan).dropna()
        tw = ax.twinx()
        tw.hist(npe, bins=np.geomspace(1.5, 400, 40), color="#9ec5f4",
                alpha=0.55, zorder=0, edgecolor="none")
        tw.set_ylabel(f"real EA/EB/EW (n={len(npe)})", fontsize=8,
                      color="#184f95", labelpad=1)
        tw.tick_params(labelsize=7, colors="#184f95")
        tw.set_yticks([])
        tw.set_zorder(0)
        ax.set_zorder(1)
        ax.patch.set_visible(False)
        below = 100 * float((npe < 7).mean())
        ax.text(0.97, 0.34,
                f"{below:.1f}% of real eclipsers fall\nbelow it; the median sits at\n"
                f"{npe.median():.0f} cadences, {npe.median()/7:.0f}$\\times$ clear",
                transform=ax.transAxes, ha="right", fontsize=8, color="#184f95")
    ax.legend(frameon=False, fontsize=8, loc="center left",
              bbox_to_anchor=(0.30, 0.72))
    for s in ax.spines.values():
        s.set_color(GRID)
    ax.grid(axis="y", color=GRID, lw=0.6, zorder=0)

    fig.suptitle("Injected eclipses of known depth on real TESS light curves: "
                 "what each cleaning leaves behind",
                 fontsize=12.5, color=INK, x=0.055, ha="left", y=0.945)
    fig.text(0.055, 0.885,
             f"{df.sid.nunique()} real host light curves  ·  "
             f"{df[df.axis=='plane'].groupby(['duty','depth']).ngroups} "
             "eclipse geometries  ·  median over hosts  ·  "
             "host variability differenced out  ·  "
             "the eclipse is the only thing that is synthetic",
             fontsize=8.5, color=MUTED, ha="left")

    a.out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(a.out / f"dip_recovery.{ext}", dpi=190,
                    facecolor="white")
    print(f"wrote {a.out / 'dip_recovery.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
