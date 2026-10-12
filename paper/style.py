"""Shared figure style for the synthesis paper.

One place for the column widths, the class order and the palette, so every
figure lands at the same physical size and the classes keep one colour and one
order across the paper.  AASTeX twocolumn letter: \columnwidth = 245.26 pt,
\textwidth = 513.12 pt.
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

COL = 245.26 / 72.27          # 3.394 in, one column
FULL = 513.12 / 72.27         # 7.100 in, both columns

# Ordered by real fold quality (theta_med), easiest first: the order every
# per-class panel uses, so a reader tracking one class finds it in one place.
CLASSES = ["RRcd", "HADS", "Cepheids", "RRab", "EW", "EB",
           "EA", "ROT", "GCAS", "YSO", "DSCT"]

SHORT = {"Cepheids": "Cep", "RRab": "RRab", "RRcd": "RRc/d", "HADS": "HADS",
         "DSCT": r"$\delta$Sct", "EA": "EA", "EB": "EB", "EW": "EW",
         "ROT": "ROT", "GCAS": "GCAS", "YSO": "YSO"}

# Morphology groups: pulsators, eclipsers, spotted/stochastic.
GROUP = {"RRcd": 0, "HADS": 0, "Cepheids": 0, "RRab": 0, "DSCT": 0,
         "EW": 1, "EB": 1, "EA": 1,
         "ROT": 2, "GCAS": 2, "YSO": 2}
GCOL = ["#1b3a6b", "#a03020", "#2e6b3a"]
GNAME = ["pulsator", "eclipser", "spotted / stochastic"]


def gcol(c):
    return GCOL[GROUP[c]]


def setup():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["DejaVu Serif"],
        "mathtext.fontset": "dejavuserif",
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "legend.frameon": False,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.minor.width": 0.45,
        "ytick.minor.width": 0.45,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "lines.linewidth": 1.0,
        "figure.dpi": 200,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.01,
        "pdf.fonttype": 42,
    })


def save(fig, name):
    import os
    d = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
    fig.savefig(os.path.join(d, name + ".pdf"))
    fig.savefig(os.path.join(d, name + ".png"), dpi=180)
    plt.close(fig)
    print("wrote", name + ".pdf")
