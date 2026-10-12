"""Does the cleaning delete the eclipse?  Measured against known truth.

`bench/template_damage.py` asked this question by comparing each cleaning's
template against the *uncleaned* template.  That comparison has no ground truth
in it anywhere: "uncleaned" is not the true eclipse, it is the true eclipse plus
every cosmic ray and scattered-light ramp in the sector, so a cleaning is
credited for damage it did not do and debited for artifacts it correctly
removed.  It also reports one number per class, which hides the only thing that
matters — *where* in eclipse-parameter space the failure lives.

This benchmark replaces that.  Real TESS light curves supply the noise, the
cadence, the downlink gaps, the systematics and the intrinsic stellar
variability; a geometric eclipse of exactly known depth, duration and shape
(`bench/eclipse_model.py`) is injected on top, in flux and magnitude
consistently.  Every cadence therefore carries a known injected displacement,
and "did the clip eat the eclipse" becomes an exact count rather than a ratio
against a contaminated reference.

Metrics, all per (host, grid cell, cleaning)
--------------------------------------------
core_ret     fraction of KEPT cadences among those inside the primary eclipse
             at >= 80% of full depth.  This is the eclipse *floor* — the part
             whose removal changes the measured depth — and it is the headline.
wing_ret     same for the ingress/egress cadences (10-80% of full depth), whose
             removal changes the measured *duration* but not the depth.
sec_ret      same for the secondary eclipse, which is shallower and is deleted
             first.
signal_ret   sum of injected displacement over kept cadences, over the same sum
             over all cadences.  One number for the whole eclipse, weighted by
             how much signal each cadence actually carries.
oos_ret      fraction kept among cadences with no injected signal — the false
             deletion rate, so a method cannot win by keeping everything.
depth_ret    measured depth after cleaning, over the injected depth.  Measured
             differentially: the host's own contribution at the same phases
             under the same keep-mask is subtracted, so host variability does
             not leak into the ratio.

Host light curves are drawn from classes with no sharp periodic feature of their
own (quiet objects, ROT, YSO, GCAS, DSCT) so the injected dip is the only
eclipse present, and are stratified by their own scatter so the depth axis is
also an SNR axis.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))

import eclipse_model as EM                                       # noqa: E402
from final_pipeline import bank                                  # noqa: E402
from final_pipeline.config import OUTPUT_ROOT                    # noqa: E402
from final_pipeline.hygiene import clean as s0_clean             # noqa: E402
from final_pipeline.hygiene import valid_mask                    # noqa: E402
from final_pipeline.hygiene_switch import _mad_clip_v1           # noqa: E402
from final_pipeline.pace_tess import pace_tess, shorth           # noqa: E402

# Hosts must not already contain an eclipse, or the injected one is not the
# only sharp feature and `depth_ret` is measuring two things at once.
HOST_CLASSES = ("ROT", "YSO", "GCAS", "DSCT", "UV")
EXCLUDE = ("EA", "EB", "EW")


# ── the parameter grid ──────────────────────────────────────────────────────
# Duty and depth are logarithmic and deliberately run past both ends of the real
# EA/EB population (measured by `--anchor`), because the question is where each
# method breaks, not whether it survives the median object.
DUTY = (0.003, 0.006, 0.012, 0.025, 0.05, 0.10, 0.20)
DEPTH = (0.005, 0.01, 0.02, 0.05, 0.10, 0.20, 0.50, 1.00)
GRAZE = (0.0, 0.3, 0.6, 0.85)
NCYC = (2.0, 3.5, 6.0, 12.0, 25.0, 60.0)
ECC = (0.0, 0.3, 0.6)

REF = dict(duty=0.012, depth=0.10, graze=0.3, ncyc=12.0, ecc=0.0)

# The boundary sweep.  Duty and period are not independent controls on whether a
# cleaning can see an eclipse: what a corroboration test actually has to work
# with is the number of cadences on the floor of ONE eclipse, `duty * P / cad`,
# and holding that fixed while duty and period each move by an order of
# magnitude is the way to show it.  Reported separately from the plane because
# it is a different question -- not "how much survives" but "at what resolution
# does survival stop".
NPE = (2, 3, 4, 6, 10, 16, 30, 60, 120)
NPE_NCYC = (4.0, 12.0, 40.0)
NPE_DEPTH = (0.05, 0.20, 0.80)


def grid_cells():
    """The cells actually evaluated: a full duty x depth plane at the reference
    shape, plus one-at-a-time marginals through the reference point.

    A full outer product of all five axes is 4,032 cells and would spend most of
    its time re-measuring the plateau.  The plane is where the failure boundary
    lives; the marginals establish that the boundary does not move when the
    other axes do, which is the claim that matters.
    """
    seen, out = set(), []
    def add(axis, **kw):
        c = dict(REF); c.update(kw)
        key = (c["duty"], c["depth"], c["graze"], c["ncyc"], c["ecc"])
        if key in seen:
            return
        seen.add(key)
        out.append(dict(c, axis=axis))
    for d in DUTY:
        for a in DEPTH:
            add("plane", duty=d, depth=a)
    for g in GRAZE:
        for a in (0.02, 0.10, 0.50):
            add("graze", graze=g, depth=a)
    for nc in NCYC:
        add("ncyc", ncyc=nc)
    for ec in ECC:
        add("ecc", ecc=ec)
    return out


def npe_cells(baseline=25.0, cad=2.0 / 1440.0):
    """Cells that hold cadences-per-eclipse fixed while duty and period vary."""
    out = []
    for npe in NPE:
        for ncyc in NPE_NCYC:
            P = baseline / ncyc
            duty = npe * cad / P
            if not (2e-4 < duty < 0.30):
                continue
            for dep in NPE_DEPTH:
                out.append(dict(REF, axis="npe", ncyc=ncyc,
                                duty=round(duty, 6), depth=dep))
    return out


# ── metrics ─────────────────────────────────────────────────────────────────
def _bands(delta, depth, phase, duty, phase2, duty2):
    """Split cadences into eclipse floor / walls / secondary / out-of-eclipse.

    Bands are cut on the injected displacement rather than on phase alone, so a
    cadence that lands mid-ingress is scored as a wall even if the phase window
    would have called it floor.  The phase windows only separate primary from
    secondary.
    """
    dph = np.abs((phase + 0.5) % 1.0 - 0.5)
    in_pri = dph <= 0.75 * duty
    win = dph <= 0.25 * duty          # the phase window a fitter would bin over
    core = in_pri & (delta >= 0.80 * depth)
    wing = in_pri & (delta >= 0.10 * depth) & (delta < 0.80 * depth)
    if np.isfinite(phase2) and duty2 > 0:
        d2 = np.abs((phase - phase2 + 0.5) % 1.0 - 0.5)
        sec = (d2 <= 0.75 * duty2) & (delta >= 0.10 * depth)
    else:
        sec = np.zeros(delta.shape, bool)
    oos = delta < 0.01 * depth
    return core, wing, sec, oos, win


def _frac(keep, mask):
    n = int(mask.sum())
    return (float(keep[mask].mean()) if n else np.nan), n


def _depth_hat(m_host, delta, keep, win, oos):
    """Depth recovered from the cleaned curve, with the host differenced out.

    `win` is a PHASE window around mid-eclipse, not a set of cadences selected
    by their injected depth.  The distinction is the whole point: a downstream
    fitter bins by phase and has no idea which cadences were in eclipse, so if
    a clip empties the window the fitter interpolates the out-of-eclipse level
    and reports **zero depth**.  Selecting the window by injected depth would
    instead make the surviving points define the window and would report a
    healthy depth from the two cadences the clip happened to miss.

    Both terms use the same keep-mask, so what is measured is the depth a fitter
    would see given exactly the cadences this cleaning left behind.  The host
    term is that fitter's answer with no eclipse present; subtracting it removes
    spot modulation and trends that happen to land in the eclipse window.
    """
    ki, ko = keep & win, keep & oos
    if ko.sum() < 10:
        return np.nan
    if ki.sum() < 3:
        return 0.0          # window emptied: the fitter sees no eclipse at all
    obs = np.median((m_host + delta)[ki]) - np.median((m_host + delta)[ko])
    hst = np.median(m_host[ki]) - np.median(m_host[ko])
    return float(obs - hst)


# ── the worker ──────────────────────────────────────────────────────────────
CELLS: list = []
PERIOD_ERR: float = 1.0


def one_host(arg):
    sid, cls = arg
    t0, m0, e0, f0 = bank.read_raw(sid, flux=True)
    g = valid_mask(np.asarray(t0, np.float64), np.asarray(m0, np.float64),
                   np.asarray(e0, np.float64))
    order = np.argsort(np.asarray(t0, np.float64)[g], kind="stable")
    t, m, e = s0_clean(t0, m0, e0)
    flux = np.asarray(f0, np.float64)[g][order]
    if t.size < 2000 or not np.all(np.isfinite(flux)) or np.any(flux <= 0):
        return []
    T = float(t[-1] - t[0])
    host_sigma = float(shorth(m)[1])

    rows = []
    for cell in CELLS:
        P = T / cell["ncyc"]
        try:
            ecl = EM.make(duty=cell["duty"], depth=cell["depth"],
                          graze=cell["graze"], e=cell["ecc"],
                          w=0.6 if cell["ecc"] > 0 else 0.0)
        except EM.Unreachable:
            continue
        # Mid-eclipse is offset a quarter cycle from the first epoch so no cell
        # gets a free eclipse sitting exactly on the well-sampled start of the
        # sector, and so the eclipse is not aligned with the downlink gap.
        t0_ep = t[0] + 0.25 * P
        delta = EM.sample_at(ecl, t, P, t0_ep)
        phase = ((t - t0_ep) / P) % 1.0
        core, wing, sec, oos, win = _bands(delta, ecl.depth, phase, ecl.duty,
                                           ecl.phase2, ecl.duty2)
        if core.sum() < 3:
            continue                      # no cadence lands on the floor
        m_inj = m + delta
        f_inj = flux * 10.0 ** (-delta / 2.5)     # keep flux and mag consistent

        P_given = P * PERIOD_ERR
        masks = {
            "none": np.ones(t.size, bool),
            "v1 5sig MAD x3": _mad_clip_v1(m_inj),
            "v2 PACE-T": pace_tess(t, m_inj, e, periods=[P_given], flux=f_inj),
            # Tier 2 is not a hypothetical: 15.7% of the real cohort, and 4.9%
            # of real EA, reach PACE-T with no period that explains enough
            # variance to be trusted.  Those objects get the time-domain model
            # and an abstaining W3, and the eclipse question has to be answered
            # for them separately -- passing the period in every benchmark row
            # would test a path 1 object in 6 never takes.
            "v2 PACE-T (no period)": pace_tess(t, m_inj, e, periods=None,
                                               flux=f_inj),
        }
        base = dict(sid=sid, host_cls=cls, host_sigma=host_sigma,
                    axis=cell["axis"], duty=cell["duty"], depth=cell["depth"],
                    graze=cell["graze"], ncyc=cell["ncyc"], ecc=cell["ecc"],
                    P=P, k=ecl.k, J=ecl.J, third_light=ecl.third_light,
                    duty_hit=ecl.duty, depth2=ecl.depth2,
                    snr=cell["depth"] / max(host_sigma, 1e-9),
                    n_core=int(core.sum()), n_wing=int(wing.sum()),
                    n_sec=int(sec.sum()))
        tot = float(delta.sum())
        # The denominator for depth is what this exact eclipse, sampled by this
        # exact cadence, yields with nothing removed.  It is not a "raw
        # reference" in the sense the old benchmark used: the host has already
        # been differenced out and the eclipse is injected, so the ceiling is
        # exactly the injected signal as the sampling can express it.  Dividing
        # by the nominal `depth` instead would charge every method a few percent
        # for the difference between the eclipse floor and its phase window.
        dh_full = _depth_hat(m, delta, np.ones(t.size, bool), win, oos)
        for name, keep in masks.items():
            keep = np.asarray(keep, bool)
            cr, _ = _frac(keep, core)
            wr, _ = _frac(keep, wing)
            sr, _ = _frac(keep, sec)
            orr, _ = _frac(keep, oos)
            dh = _depth_hat(m, delta, keep, win, oos)
            rows.append(dict(base, cleaning=name,
                             core_ret=cr, wing_ret=wr, sec_ret=sr, oos_ret=orr,
                             signal_ret=float(delta[keep].sum() / tot) if tot > 0 else np.nan,
                             depth_hat=dh, depth_hat_full=dh_full,
                             depth_ret=(dh / dh_full if np.isfinite(dh)
                                        and np.isfinite(dh_full) and dh_full > 0
                                        else np.nan),
                             n_deleted=int((~keep).sum())))
    return rows


# ── host selection ──────────────────────────────────────────────────────────
def pick_hosts(n_hosts, seed=0):
    """Class-stratified hosts, further stratified into three scatter tiers.

    The tiering is what turns the depth axis into an SNR axis: a 0.02 mag
    eclipse is trivially recoverable on a quiet star and marginal on an active
    one, and reporting the two together would average the failure away.
    """
    gt = bank.ground_truth(columns=["sample_id", "table5_type"])
    gt = gt[gt.table5_type.isin(HOST_CLASSES) & ~gt.table5_type.isin(EXCLUDE)]
    s1 = OUTPUT_ROOT / "s1_refine.parquet"
    if s1.exists():
        amp = pd.read_parquet(s1, columns=["sample_id", "amplitude"])
        gt = gt.merge(amp, on="sample_id", how="left")
        gt = gt[np.isfinite(gt.amplitude)]
        gt["tier"] = pd.qcut(gt.amplitude, 3, labels=["quiet", "typical", "active"])
    else:
        gt["tier"] = "typical"
    rng = np.random.default_rng(seed)
    out = []
    per = max(1, n_hosts // (gt.table5_type.nunique() * 3))
    for _, grp in gt.groupby(["table5_type", "tier"], observed=True):
        take = grp.iloc[rng.permutation(len(grp))[:per]]
        out += list(zip(take.sample_id, take.table5_type))
    return out[:n_hosts]


# ── the real-population anchor ──────────────────────────────────────────────
def anchor(n=400, seed=0):
    """Where the real EA/EB population actually sits on the (duty, depth) plane.

    Reported so the grid can be read against it: a method that fails only at
    0.3% duty and 0.005 mag has failed somewhere the cohort does not live, and
    saying so is part of the measurement.  Depth and duty are measured from the
    real fold at the S1-refined period with the SAME band definitions the
    injection uses, so the two are directly comparable.
    """
    s1 = pd.read_parquet(OUTPUT_ROOT / "s1_refine.parquet",
                         columns=["sample_id", "cls", "P_refined", "foldable"])
    s1 = s1[s1.foldable & s1.cls.isin(["EA", "EB", "EW"])]
    rng = np.random.default_rng(seed)
    s1 = s1.iloc[rng.permutation(len(s1))[:n]]
    rows = []
    for sid, cls, P in zip(s1.sample_id, s1.cls, s1.P_refined):
        try:
            t, m, e = s0_clean(*bank.read_raw(sid))
        except Exception:
            continue
        if t.size < 500 or not (np.isfinite(P) and P > 0):
            continue
        ph = ((t - t[0]) / P) % 1.0
        nb = 400
        b = np.minimum((ph * nb).astype(np.int64), nb - 1)
        med = np.full(nb, np.nan)
        for i in range(nb):
            s = m[b == i]
            if s.size >= 3:
                med[i] = np.median(s)
        if np.count_nonzero(np.isfinite(med)) < nb // 2:
            continue
        base = np.nanpercentile(med, 10)
        d = np.nanmax(med) - base
        if not (d > 0):
            continue
        prof = med - base
        rows.append(dict(sid=sid, cls=cls, P=P, depth=float(d),
                         duty=float(np.nanmean(prof >= 0.10 * d)),
                         duty_floor=float(np.nanmean(prof >= 0.80 * d)),
                         ncyc=float((t[-1] - t[0]) / P)))
    return pd.DataFrame(rows)


# ── reporting ───────────────────────────────────────────────────────────────
def report(df, anch=None):
    for metric, title in [("core_ret", "eclipse FLOOR retained"),
                          ("signal_ret", "total injected signal retained"),
                          ("depth_ret", "measured depth / true depth")]:
        print(f"\n### {title}  —  median over hosts, duty (rows) x depth (cols)")
        for cname in ("v1 5sig MAD x3", "v2 PACE-T", "v2 PACE-T (no period)"):
            p = df[(df.axis == "plane") & (df.cleaning == cname)].pivot_table(
                index="duty", columns="depth", values=metric, aggfunc="median")
            print(f"\n  {cname}")
            print(p.to_string(float_format=lambda v: f"{v:6.3f}"))

    print("\n### marginals at the reference cell "
          f"(duty={REF['duty']}, depth={REF['depth']}, graze={REF['graze']}, "
          f"ncyc={REF['ncyc']})")
    for axis, col in [("graze", "graze"), ("ncyc", "ncyc"), ("ecc", "ecc")]:
        d = df[df.axis == axis]
        if d.empty:
            continue
        print(f"\n  along {col}:")
        print(d.pivot_table(index=col, columns="cleaning",
                            values=["core_ret", "depth_ret"], aggfunc="median")
               .to_string(float_format=lambda v: f"{v:6.3f}"))

    npe = df[df.axis == "npe"]
    if len(npe):
        print("\n### the boundary: eclipse floor retained vs cadences on the "
              "floor of ONE eclipse")
        n = npe.copy()
        n["npe"] = (n.duty * n.P / (2.0 / 1440.0)).round().astype(int)
        print(n.pivot_table(index="npe", columns=["cleaning", "depth"],
                            values="core_ret", aggfunc="median")
               .to_string(float_format=lambda v: f"{v:6.3f}"))
        print("\n  the same, split by period decade at fixed cadences-per-"
              "eclipse (the claim that period itself does not matter):")
        print(n[n.cleaning == "v2 PACE-T"].pivot_table(
            index="npe", columns="ncyc", values="core_ret", aggfunc="median")
              .to_string(float_format=lambda v: f"{v:6.3f}"))

    print("\n### false deletion of out-of-eclipse cadences (%)")
    o = df.groupby("cleaning").oos_ret.agg(
        median=lambda v: 100 * (1 - v.median()),
        mean=lambda v: 100 * (1 - v.mean()),
        p99=lambda v: 100 * (1 - v.quantile(0.01)))
    print(o.to_string(float_format=lambda v: f"{v:7.4f}"))

    if anch is not None and len(anch):
        print("\n### where the real EA/EB/EW population sits (for reading the grid)")
        for c in anch.cls.unique():
            a = anch[anch.cls == c]
            print(f"  {c:4s} n={len(a):4d}  depth p10/50/90 = "
                  f"{a.depth.quantile(.1):.4f}/{a.depth.median():.4f}/{a.depth.quantile(.9):.4f}  "
                  f"duty = {a.duty.quantile(.1):.4f}/{a.duty.median():.4f}/{a.duty.quantile(.9):.4f}  "
                  f"ncyc = {a.ncyc.quantile(.1):.1f}/{a.ncyc.median():.1f}/{a.ncyc.quantile(.9):.1f}")


def main(argv=None):
    global CELLS, PERIOD_ERR
    ap = argparse.ArgumentParser()
    ap.add_argument("--hosts", type=int, default=120)
    ap.add_argument("--n-jobs", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--period-error", type=float, default=1.0,
                    help="multiply the period handed to PACE-T, to test what "
                         "happens when the catalogue period is a 2x alias")
    ap.add_argument("--anchor-n", type=int, default=400)
    ap.add_argument("--sweep", choices=("plane", "npe", "both"), default="both",
                    help="plane: the duty x depth grid and its marginals; "
                         "npe: the cadences-per-eclipse boundary sweep")
    ap.add_argument("--skip-anchor", action="store_true")
    ap.add_argument("--out", default=str(OUTPUT_ROOT / "dip_recovery.parquet"))
    a = ap.parse_args(argv)

    CELLS = ((grid_cells() if a.sweep in ("plane", "both") else [])
             + (npe_cells() if a.sweep in ("npe", "both") else []))
    PERIOD_ERR = a.period_error
    hosts = pick_hosts(a.hosts, a.seed)
    print(f"{len(hosts)} hosts x {len(CELLS)} cells x 3 cleanings", flush=True)

    t0 = time.time()
    rows = []
    with ProcessPoolExecutor(max_workers=a.n_jobs) as ex:
        for i, r in enumerate(ex.map(one_host, hosts, chunksize=1)):
            rows.extend(r)
            if (i + 1) % 20 == 0:
                print(f"  {i+1}/{len(hosts)} hosts, {len(rows)} rows, "
                      f"{time.time()-t0:.0f}s", flush=True)
    df = pd.DataFrame(rows)
    df.to_parquet(a.out, index=False)
    print(f"\n{len(df)} rows in {time.time()-t0:.0f}s -> {a.out}")

    anch = None
    if not a.skip_anchor:
        anch = anchor(a.anchor_n, a.seed)
        anch.to_parquet(str(a.out).replace(".parquet", "_anchor.parquet"),
                        index=False)
    report(df, anch)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
