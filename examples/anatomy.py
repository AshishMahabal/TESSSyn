#!/usr/bin/env python
"""Anatomy of a synthetic light curve, class by class.

Every curve in synth_v6.h5 is a real template painted onto a real TESS
observing window and then passed through the calibrated mechanisms one after
another.  This script takes delivered curves, rebuilds each from its recorded
recipe, and shows the curve after each mechanism is added:

    template -> rise/fall warp -> phase wander -> amplitude envelope
    -> extra pulsation modes -> correlated noise -> white noise -> outliers

The rebuild is not an illustration.  It draws from the same random stream as
the production run (stages/s5_resynth.py), and `build` checks that the last
step equals the stored curve bit for bit before anything is plotted.

    python examples/anatomy.py                       # one figure per class
    python examples/anatomy.py --cls DSCT,EA         # selected classes
    python examples/anatomy.py --cls RRab --row 123456 # one specific curve
    python examples/anatomy.py --gallery             # all classes, one page

Reads synth_v6.h5, synth_v6_summary.parquet, templates.h5, donors.h5 and
char_table.global_v6.parquet from --data (default: $TESS_FP_OUTPUT_ROOT, else
final_pipeline/outputs).  Figures go to --out (default: examples/figures).
"""
from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from final_pipeline import calibrate as C, paint as PA, pdm   # noqa: E402
from final_pipeline.stages import s5_resynth as R             # noqa: E402

# Ordered by real fold quality, easiest first (the paper's order).
CLASSES = ["RRcd", "HADS", "Cepheids", "RRab", "EW", "EB",
           "EA", "ROT", "GCAS", "YSO", "DSCT"]
NAME = {"Cepheids": "Cepheids", "RRab": "RR Lyrae ab", "RRcd": "RR Lyrae c/d",
        "HADS": "HADS", "DSCT": r"$\delta$ Scuti", "EA": "Algol-type (EA)",
        "EB": r"$\beta$ Lyrae-type (EB)", "EW": "W UMa-type (EW)",
        "ROT": "Rotational", "GCAS": r"$\gamma$ Cas", "YSO": "Young stellar object"}
GROUP_COLOUR = {**dict.fromkeys(["RRcd", "HADS", "Cepheids", "RRab", "DSCT"], "#1b3a6b"),
                **dict.fromkeys(["EW", "EB", "EA"], "#a03020"),
                **dict.fromkeys(["ROT", "GCAS", "YSO"], "#2e6b3a")}


def default_data() -> Path:
    return Path(os.environ.get("TESS_FP_OUTPUT_ROOT",
                               ROOT / "final_pipeline" / "outputs"))


class Product:
    """The released files, opened once."""

    def __init__(self, data=None, product="synth_v6", tag="global_v6"):
        self.data = Path(data) if data else default_data()
        self.synth = self.data / f"{product}.h5"
        self.summary = pd.read_parquet(self.data / f"{product}_summary.parquet")
        self.char = pd.read_parquet(self.data / f"char_table.{tag}.parquet").set_index("cls")
        with h5py.File(self.data / "templates.h5", "r") as f:
            self.grid = f["phase_grid"][:].astype(np.float64)

    def typical(self, cls: str, k: int = 0) -> int:
        """Row of the k-th most typical complete curve of `cls`: period near
        the class median, knob multiplier near 1, amplitude nearest the median."""
        d = self.summary[(self.summary.cls == cls) & ~self.summary.is_partial]
        near = d[(np.abs(np.log10(d.P / d.P.median())) < 0.1)
                 & (np.abs(np.log(d.het_mult)) < 0.25)]
        d = near if len(near) > k else d
        return int(d.index[(d.amplitude - d.amplitude.median()).abs().argsort().values[k]])


@dataclass
class Step:
    key: str
    label: str
    dm: np.ndarray            # magnitude minus the template zero point
    active: bool = True
    theta: float = np.nan


@dataclass
class Curve:
    row: int
    cls: str
    split: str
    P: float
    A: float
    t: np.ndarray             # days from the first cadence
    stored: np.ndarray        # the float32 magnitudes in synth_v6.h5
    steps: list = field(default_factory=list)

    @property
    def delivered(self) -> Step:
        return self.steps[-1]


def _layers(rng, shape, grid, P, amp, m0, t, e, sx, route, knobs):
    """`paint.paint` with every intermediate kept.

    Same operations, same order, same random draws: the returned `mag` is
    identical to `PA.paint(...)` for the same generator state, which `build`
    asserts.  Only the non-legacy path is mirrored, as that is what ships.
    """
    s, eta = float(knobs["asym_s"]), float(knobs["amod"])
    drift, red_frac = float(knobs["phase_drift"]), float(knobs["red_frac"])
    beat = float(knobs.get("beat", 1.0))
    cycles = knobs.get("amod_cycles", PA.AMOD_CYCLES)
    tau_p = knobs.get("amod_tau_p", None)
    tau = None if tau_p is None else float(tau_p) * P
    kind = str(knobs.get("amod_kind", "gain"))

    dphi = drift * PA.smooth_lowfreq(t, rng, cycles=cycles, tau=tau)
    z = PA.smooth_lowfreq(t, rng, cycles=cycles, tau=tau)
    ph = (t / P) % 1.0
    out = dict(template=0.5 * amp * PA.circ_interp(shape, grid, ph),
               warp=0.5 * amp * PA.circ_interp(shape, grid, PA.phase_warp(ph, s)))
    core = 0.5 * amp * PA.circ_interp(shape, grid, PA.phase_warp(ph + dphi, s))
    out["phase"] = core
    if kind == "additive":
        sig = core + eta * float(np.std(core)) * z
    else:
        sig = PA.amod_envelope(z, eta) * core
    out["envelope"] = sig

    if knobs.get("two_freq", False):
        extra, power = np.zeros_like(sig), 0.0
        for _ in range(rng.integers(PA.TWO_FREQ_NMODES[0], PA.TWO_FREQ_NMODES[1] + 1)):
            df2 = rng.uniform(*PA.TWO_FREQ_DF2_RANGE) * rng.choice([-1.0, 1.0])
            r2 = beat * rng.uniform(*PA.TWO_FREQ_R2_RANGE)
            f2 = (1.0 / P) * (1.0 + df2)
            extra = extra + 0.5 * amp * r2 * np.sin(2 * np.pi * f2 * t
                                                    + rng.uniform(0, 2 * np.pi))
            power += r2 * r2
        sig = (sig + extra) / np.sqrt(1.0 + power)
    out["modes"] = sig

    white = rng.normal(0.0, np.sqrt(e ** 2 + sx ** 2))
    tau_red = float(knobs.get("red_tau_frac", PA.RED_TAU_FRAC)) * (t[-1] - t[0] + 1e-9)
    red = PA.ar1_red(t, rng, red_frac * 0.5 * amp, tau_red)
    out["red"] = sig + red
    mag = m0 + sig + white + red
    out["white"] = mag - m0

    n_out = int(float(knobs.get("outlier_frac", 0.0)) * len(mag))
    if n_out:
        idx = rng.choice(len(mag), n_out, replace=False)
        ns = np.sqrt(e[idx] ** 2 + sx ** 2)
        mag[idx] += rng.uniform(4.0, 8.0, n_out) * ns * rng.choice([-1.0, 1.0], n_out)
    out["outliers"] = mag - m0
    return out, mag, n_out


def build(prod: Product, row: int, with_theta: bool = True) -> Curve:
    """Rebuild synth_v6 row `row` step by step and check it against the file."""
    x = prod.summary.loc[row]
    c, job = str(x.cls), int(x.job)
    k = prod.char.loc[c]

    with h5py.File(prod.synth, "r") as f:
        a, b = (int(v) for v in f["offsets"][row:row + 2])
        stored = f["mag"][a:b]
    with h5py.File(prod.data / "templates.h5", "r") as f:
        shape = f["shape"][int(x.template_index)]
        m0 = float(f["m0"][int(x.template_index)])
    with h5py.File(prod.data / "donors.h5", "r") as f:
        dr = int(x.donor_sample_row)
        lo, hi = int(f["offsets"][dr]), int(f["offsets"][dr + 1])
        t = f["time_offset"][lo:hi].astype(np.float64)
        e = f["magerr"][lo:hi].astype(np.float64)
        sx = float(np.nan_to_num(f["sigma_excess"][dr]))
    t = t - t[0]

    # The recipe, exactly as s5_resynth._one assembles it.
    het = float(k.knob_het) if np.isfinite(k.knob_het) else 0.0
    u = C.het_multiplier(het, job, seed=R.SEED + 991)
    assert u == float(x.het_mult), "knob multiplier does not match the summary"
    knobs = C.knobs_for(x.route, float(k.drift_amp) * u, float(k.red_frac) * u,
                        float(k.phase_drift) * u, float(x.asym_s), bool(k.two_freq),
                        float(x.outlier_frac), beat=float(k.beat_scale),
                        red_tau_frac=float(k.red_tau_frac), amod_kind=C.amod_kind_for(c))
    P, A, route = float(x.P), float(x.amplitude), str(x.route)

    seed = R.SEED * R.WORKER_STRIDE + job
    lay, mag, n_out = _layers(np.random.default_rng(seed), shape, prod.grid, P, A,
                              m0, t, e, sx, route, knobs)
    ref = PA.paint(np.random.default_rng(seed), shape, prod.grid, P, A, m0, t, e, sx,
                   route, knobs)
    if not np.array_equal(mag, ref):
        raise AssertionError("step-by-step rebuild differs from paint()")
    if not np.array_equal(mag.astype(np.float32), stored):
        raise AssertionError(f"row {row}: rebuilt curve differs from {prod.synth.name}")

    kn = knobs
    two = bool(kn["two_freq"]) and kn["beat"] > 0
    steps = [
        Step("template", "template on the real window", lay["template"]),
        Step("warp", rf"+ rise/fall warp  $\kappa$ = {kn['asym_s']:+.3f}",
             lay["warp"], kn["asym_s"] != 0),
        Step("phase", rf"+ phase wander  $\delta$ = {kn['phase_drift']:.3f}",
             lay["phase"], kn["phase_drift"] > 0),
        Step("envelope", rf"+ amplitude envelope  $\eta$ = {kn['amod']:.3f} ({kn['amod_kind']})",
             lay["envelope"], kn["amod"] > 0),
        Step("modes", rf"+ extra pulsation modes  $\beta$ = {kn['beat']:.2f}",
             lay["modes"], two),
        Step("red", rf"+ correlated noise  $\rho$ = {kn['red_frac']:.3f}, "
                    rf"$\tau$ = {kn['red_tau_frac']:.3f} T", lay["red"], kn["red_frac"] > 0),
        Step("white", r"+ white noise  (donor $\sigma_i$ and $\sigma_{\rm excess}$)", lay["white"]),
        Step("outliers", f"+ outliers  ({n_out} points)  =  delivered" if n_out
             else "delivered  (no outliers drawn for this curve)", lay["outliers"]),
    ]
    if with_theta:
        for s in steps:
            s.theta = float(pdm.theta(t, s.dm + m0, P))
        if not np.isclose(steps[-1].theta, float(x.theta_synth), rtol=1e-9, atol=0):
            raise AssertionError("theta of the rebuilt curve differs from theta_synth")
    return Curve(row, c, str(x.split), P, A, t, stored, steps)


def plot(cv: Curve, show_inactive: bool = False):
    """Rows = cumulative steps; columns = full window, a few cycles, phase fold."""
    import matplotlib.pyplot as plt
    steps = [s for s in cv.steps if s.active or show_inactive]
    off = [s.key for s in cv.steps if not s.active and s not in steps]
    col = GROUP_COLOUR[cv.cls]
    T = float(cv.t[-1])
    span = max(min(3 * cv.P, T / 4), 0.1)
    zoom = cv.t <= span
    ph = (cv.t / cv.P) % 1.0
    lo, hi = np.percentile(cv.delivered.dm, [0.2, 99.8])
    pad = 0.08 * (hi - lo)

    with plt.rc_context(_STYLE):
        fig, ax = plt.subplots(len(steps), 3, figsize=(11, 1.05 * len(steps) + 0.9),
                               sharex="col", sharey=True, gridspec_kw=dict(width_ratios=[3.2, 1.3, 1.3]))
        for i, s in enumerate(steps):
            c = col if s.active else "#9aa3ad"
            kw = dict(s=0.6, lw=0, color=c, rasterized=True)
            ax[i, 0].scatter(cv.t, s.dm, alpha=0.5, **kw)
            ax[i, 1].scatter(cv.t[zoom], s.dm[zoom], alpha=0.8, **{**kw, "s": 2.5})
            ax[i, 2].scatter(ph, s.dm, alpha=0.25, **kw)
            ax[i, 0].text(0.008, 0.9, s.label + ("" if s.active else "   (off for this class)"),
                          transform=ax[i, 0].transAxes, va="top", fontsize=8.5,
                          bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.2))
            if np.isfinite(s.theta):
                ax[i, 2].text(0.97, 0.9, rf"$\bar\theta$ = {s.theta:.3f}",
                              transform=ax[i, 2].transAxes, ha="right", va="top", fontsize=8,
                              bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.2))
            for a in ax[i]:
                a.set_ylim(hi + pad, lo - pad)            # magnitudes: bright is up
                if i < len(steps) - 1:
                    a.tick_params(labelbottom=False)
        ax[0, 0].set_xlim(-0.01 * T, 1.01 * T)
        ax[0, 1].set_xlim(-0.02 * span, span * 1.02)
        ax[0, 2].set_xlim(0, 1)
        ax[-1, 0].set_xlabel("time (d)")
        ax[-1, 1].set_xlabel(f"time (d), first {span / cv.P:.1f} cycles")
        ax[-1, 2].set_xlabel(f"phase at P = {cv.P:.5g} d")
        ax[len(steps) // 2, 0].set_ylabel(r"$\Delta m$ (mag)")
        title = (f"{NAME[cv.cls]}   ·   synth_v6 row {cv.row} ({cv.split})   ·   "
                 f"P = {cv.P:.5g} d,  A = {cv.A:.4f} mag,  {cv.t.size:,} points over {T:.1f} d")
        fig.suptitle(title, x=0.01, ha="left", fontsize=10.5, y=1.0)
        note = "Last row is the stored curve, reproduced bit for bit."
        if off:
            note += "  Not used for this class: " + ", ".join(off) + "."
        fig.text(0.01, 0.003, note, fontsize=8, color="#555")
        fig.tight_layout(rect=(0, 0.015, 1, 0.985), h_pad=0.25, w_pad=0.6)
    return fig


def gallery(prod: Product, k: int = 0):
    """All classes on one page: template (line) under the delivered curve."""
    import matplotlib.pyplot as plt
    with plt.rc_context(_STYLE):
        fig, axs = plt.subplots(3, 4, figsize=(12, 7.2))
        for a, c in zip(axs.flat, CLASSES):
            cv = build(prod, prod.typical(c, k))
            ph = (cv.t / cv.P) % 1.0
            o = np.argsort(ph)
            a.scatter(ph, cv.delivered.dm, s=0.5, lw=0, alpha=0.25,
                      color=GROUP_COLOUR[c], rasterized=True)
            a.plot(ph[o], cv.steps[0].dm[o], color="black", lw=0.9)
            lo, hi = np.percentile(cv.delivered.dm, [0.5, 99.5])
            pad = 0.1 * (hi - lo)
            a.set_ylim(hi + pad, lo - pad)
            a.set_xlim(0, 1)
            a.set_title(NAME[c], loc="left", fontsize=10)
            a.text(0.98, 0.04, rf"P = {cv.P:.4g} d   $\bar\theta$ = {cv.delivered.theta:.2f}",
                   transform=a.transAxes, ha="right", fontsize=8, color="#333")
        leg = axs.flat[-1]
        leg.axis("off")
        leg.text(0.05, 0.75, "black line: real template\n(TESS morphology, S3)",
                 fontsize=9, va="top")
        leg.text(0.05, 0.42, "points: delivered synthetic curve\non a real TESS window",
                 fontsize=9, va="top")
        leg.text(0.05, 0.12, "colour: pulsator / eclipser /\nspotted-stochastic",
                 fontsize=9, va="top", color="#555")
        for a in axs[-1]:
            a.set_xlabel("phase")
        for a in axs[:, 0]:
            a.set_ylabel(r"$\Delta m$ (mag)")
        fig.tight_layout(h_pad=1.0, w_pad=0.8)
    return fig


def show(fig, dpi=90):
    """Display a figure once in a notebook and release it.

    The inline backend does not always pick up figures drawn inside an
    `rc_context`, so the notebook displays them explicitly, at a resolution
    that keeps the stored notebook small.
    """
    import io
    import matplotlib.pyplot as plt
    from IPython.display import Image, display
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi)
    plt.close(fig)
    display(Image(buf.getvalue()))


_STYLE = {
    "font.family": "serif", "font.serif": ["DejaVu Serif"],
    "mathtext.fontset": "dejavuserif", "font.size": 9,
    "axes.linewidth": 0.6, "axes.edgecolor": "#333",
    "xtick.direction": "in", "ytick.direction": "in",
    "xtick.top": True, "ytick.right": True,
    "xtick.labelsize": 8, "ytick.labelsize": 8,
    "figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight",
}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--cls", default="all", help="comma-separated classes, or 'all'")
    ap.add_argument("--row", type=int, help="a specific synth_v6 row (one class only)")
    ap.add_argument("--k", type=int, default=0,
                    help="take the k-th most typical curve instead of the first")
    ap.add_argument("--show-inactive", action="store_true",
                    help="keep rows for mechanisms this class does not use")
    ap.add_argument("--gallery", action="store_true", help="one page with every class")
    ap.add_argument("--data", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=ROOT / "examples" / "figures")
    a = ap.parse_args(argv)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    prod = Product(a.data)
    a.out.mkdir(parents=True, exist_ok=True)
    if a.gallery:
        fig = gallery(prod, a.k)
        fig.savefig(a.out / "gallery.png")
        plt.close(fig)
        print("wrote", a.out / "gallery.png")
        return 0

    classes = CLASSES if a.cls == "all" else a.cls.split(",")
    bad = sorted(set(classes) - set(CLASSES))
    if bad:
        raise SystemExit(f"unknown class {bad}; choose from {CLASSES}")
    if a.row is not None and len(classes) != 1:
        raise SystemExit("--row needs exactly one --cls")
    for c in classes:
        row = a.row if a.row is not None else prod.typical(c, a.k)
        cv = build(prod, row)
        if cv.cls != c:
            raise SystemExit(f"row {row} is {cv.cls}, not {c}")
        fig = plot(cv, a.show_inactive)
        path = a.out / f"anatomy_{c}.png"
        fig.savefig(path)
        plt.close(fig)
        thetas = "  ".join(f"{s.key} {s.theta:.3f}" for s in cv.steps if s.active)
        print(f"{c:9s} row {row:6d}  matches the stored curve  ->  {path.name}   "
              f"theta: {thetas}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
