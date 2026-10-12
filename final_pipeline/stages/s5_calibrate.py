#!/usr/bin/env python3
"""S5a — per-class calibration of `drift_amp` and `red_frac`.

Fills the last two blanks in the char table.  Reads `char_table.parquet`,
`char_priors.npz`, `templates.h5`, `donors.h5`, `holdout.parquet` and
`s1_refine.parquet`; writes

    outputs/char_table.parquet        drift_amp / red_frac / phase_drift filled
    outputs/calibration_grid.parquet  every cell of the search, per class
    outputs/calibration_report.parquet the chosen point + why
    outputs/calibration_summary.json

Protocols (`--protocol`):
  joint  the calibration described in `calibrate.py`: 3-D grid over
         (eta, red_frac, phase_drift), pipeline ruler, theta AND scatter targets.
  spec   the frozen protocol, for A/B: legacy additive amplitude modulation,
         eta-only sweep at route-default red and drift, theta target only.

Run:
  python -m final_pipeline.stages.s5_calibrate --n-jobs 30
  python -m final_pipeline.stages.s5_calibrate --protocol spec --n-jobs 30
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from final_pipeline import bank, calibrate as C, char, paint as PA  # noqa: E402
from final_pipeline.config import OUTPUT_ROOT                  # noqa: E402
from final_pipeline.hygiene import clean as s0_clean           # noqa: E402

CHAR = OUTPUT_ROOT / "char_table.parquet"
PRIORS = OUTPUT_ROOT / "char_priors.npz"
TEMPLATES = OUTPUT_ROOT / "templates.h5"
TEMPL_SUM = OUTPUT_ROOT / "templates_summary.parquet"
DONORS = OUTPUT_ROOT / "donors.h5"
HOLDOUT = OUTPUT_ROOT / "holdout.parquet"
S1 = OUTPUT_ROOT / "s1_refine.parquet"
GRID_OUT = OUTPUT_ROOT / "calibration_grid.parquet"
REPORT_OUT = OUTPUT_ROOT / "calibration_report.parquet"
SUMMARY_OUT = OUTPUT_ROOT / "calibration_summary.json"

_G: dict = {}


# ── real-side measurements ──────────────────────────────────────────────────
def _real_one(args):
    sid, P = args
    try:
        t, m, _ = s0_clean(*bank.read_raw(sid))
    except Exception:
        return None
    if t.size < C.DONOR_MIN_PTS:
        return None
    return C.harm_recovered(C.best_ratio(t - t[0], m, P))


def real_recovery(s1, classes, n_real, n_jobs, seed=0):
    """`R_c^real`: harmonic-aware recovery on real, foldable, in-scope curves."""
    df = s1[(s1.cls != "UV") & s1.foldable & (s1.P_refined > 0)
            & (s1.P_refined <= C.P_CAP)]
    out = {}
    for c in classes:
        sub = df[df.cls == c]
        if not len(sub):
            out[c] = np.nan
            continue
        ids = np.sort(sub.sample_id.values)
        rng = np.random.default_rng([seed, zlib.crc32(c.encode())])
        take = ids[rng.permutation(ids.size)[:n_real]]
        P = sub.set_index("sample_id").P_refined
        with ProcessPoolExecutor(n_jobs) as ex:
            res = [r for r in ex.map(_real_one,
                                     [(s, float(P[s])) for s in take],
                                     chunksize=2) if r is not None]
        out[c] = float(np.mean(res)) if res else np.nan
        print(f"  {c:10s} R_real = {out[c]:.3f}   ({len(res)} curves)", flush=True)
    return out


def real_scatter(s1, tsum, classes):
    """`sigma_real / (0.5 A)` per class: the scatter budget the synth must match.

    Measured on **the same population as the theta target**, which is the whole
    point.  `theta_med` is the median over the prior-eligible objects
    (`char.prior_mask`), so the scatter has to be too.  Taking it over the
    qc-pass templates instead -- the obvious thing, because that is where
    `sigma_real` is most trustworthy -- asks the generator for the theta of the
    full class and the scatter of its best-fitting third, and those are not
    jointly attainable: QC selects tight folds, so for DSCT the qc-pass subset
    has theta 0.324 against the class's 0.748 while only 13% of the class passes.
    The synthetic curve was being told to fold as loosely as a typical DSCT and
    scatter as little as a well-behaved one, and no knob can do both.

    Measured cost of the mistake: with the target on the right population, DSCT
    moves from 0.77x of its theta target to 1.00x and ROT from 0.85x to 0.99x,
    off the grid that was already searched.  `sigma_real` is available for every
    fitted template, not only the qc-pass ones, so nothing is lost by dropping
    the filter; QC governs whether a template is good enough to PAINT FROM, which
    is a separate question from what the class looks like.
    """
    keep = char.prior_mask(s1)
    a = s1.loc[keep, ["sample_id", "cls", "amplitude"]]
    m = a.merge(tsum[["sample_id", "sigma_real"]], on="sample_id", how="inner")
    m = m[(m.amplitude > 0) & (m.sigma_real > 0)]
    m["q"] = m.sigma_real / (0.5 * m.amplitude)
    g = m.groupby("cls").q
    med, cnt = g.median(), g.size()
    return ({c: float(med[c]) if c in med else np.nan for c in classes},
            {c: int(cnt[c]) if c in cnt else 0 for c in classes})


def real_theta_spread(s1, classes):
    """`IQR(theta_refined)` per class: the spread the synthetic class must match.

    Same population and same ruler as `theta_med` -- `char.prior_mask`, and
    `theta_refined`, which is S1's minimum over the local refine grid, so the
    synthetic side has to be measured with `theta_refined_like` and not with a
    bare `pdm.theta`.  Getting that wrong makes the synthetic spread look 10%
    narrower than it is.
    """
    d = s1.loc[char.prior_mask(s1)]
    d = d[np.isfinite(d.theta_refined)]
    out = {}
    for c in classes:
        v = d.loc[d.cls == c, "theta_refined"].values
        if v.size < 40:
            out[c] = np.nan
            continue
        q25, q75 = np.nanquantile(v, 0.25), np.nanquantile(v, 0.75)
        out[c] = float(q75 - q25)
    return out


# ── the synthetic cell ──────────────────────────────────────────────────────
def _syn_one(job):
    (k, ti, di, P, amp, route, s, eta, red, drift, beat, tau, het,
     two_freq, ofrac, kind, legacy) = job
    a, b = int(_G["offsets"][di]), int(_G["offsets"][di + 1])
    t = _G["time"][a:b].astype(np.float64)
    e = _G["magerr"][a:b].astype(np.float64)
    sx = float(_G["sigma_excess"][di])
    if not np.isfinite(sx):
        sx = 0.0
    t = t - t[0]
    if t.size < C.DONOR_MIN_PTS:
        return None
    rng = np.random.default_rng([_G["seed"], k])       # common random numbers
    u = C.het_multiplier(het, k)
    knobs = C.knobs_for(route, eta * u, red * u, drift * u, s, two_freq, ofrac,
                        beat=beat, red_tau_frac=tau, amod_kind=kind)
    mag = PA.paint(rng, _G["shape"][ti], _G["grid"], P, amp,
                   float(_G["m0"][ti]), t, e, sx, route, knobs, legacy=legacy)
    if _G.get("gpu"):                   # the fold statistics go to the GPUs
        return C.scatter_ratio(t, mag, P, amp), mag
    ratio = C.best_ratio(t, mag, P)
    return (C.theta_refined_like(t, mag, P), C.scatter_ratio(t, mag, P, amp),
            C.harm_recovered(ratio), ratio)


def run_cells(ex, draws, cells, legacy, k0=0):
    """Every (cell, curve) pair, evaluated with common random numbers.

    `k0` offsets the curve index that seeds the paint rng and the het
    multiplier, so a confirmation pass (k0 = CONFIRM_K0) sees noise and
    per-curve multipliers independent of the search pass.
    """
    ti, di, P, amp, routes, s, two_freq, ofr, kind = draws
    n = len(ti)
    jobs, owner = [], []
    for ci, (eta, red, drift, beat, tau, het) in enumerate(cells):
        for k in range(n):
            jobs.append((k0 + k, int(ti[k]), int(di[k]), float(P[k]), float(amp[k]),
                         routes[k], float(s[k]), eta, red, drift, beat, tau,
                         het, two_freq, float(ofr[k]), kind, legacy))
            owner.append(ci)
    acc = [[] for _ in cells]
    if _G.get("gpu"):
        # Workers paint and return the photometry; theta_snap and the
        # recovery search run on the GPUs with results identical to the CPU
        # path (tests/test_gpu_pdm.py).  The window is rebuilt from the donor
        # exactly as the worker built it.
        from final_pipeline import gpu_pdm
        own = iter(owner)
        for grp, res in gpu_pdm.pipelined(ex, _syn_one, jobs, group=4000):
            keep = [(next(own), j, r) for j, r in zip(grp, res)]
            keep = [x for x in keep if x[2] is not None]
            ts, ms, Ps = [], [], []
            for _, j, (_, mag) in keep:
                di = j[2]
                a, b = int(_G["offsets"][di]), int(_G["offsets"][di + 1])
                t = _G["time"][a:b].astype(np.float64)
                ts.append(t - t[0])
                ms.append(mag)
                Ps.append(j[3])
            ratio, snap = gpu_pdm.measure(ts, ms, Ps)
            for (o, _, (sc, _)), rt, th in zip(keep, ratio, snap):
                acc[o].append((th, sc, C.harm_recovered(rt), rt))
    else:
        for o, r in zip(owner, ex.map(_syn_one, jobs, chunksize=8)):
            if r is not None:
                acc[o].append(r)
    rows = []
    for (eta, red, drift, beat, tau, het), got in zip(cells, acc):
        if not got:
            continue
        th = np.array([g[0] for g in got], float)
        sc = np.array([g[1] for g in got], float)
        rec = np.array([g[2] for g in got], bool)
        rat = np.array([g[3] for g in got], float)
        q25, q75 = np.nanquantile(th, 0.25), np.nanquantile(th, 0.75)
        rows.append(dict(eta=eta, red=red, drift=drift, beat=beat, tau=tau,
                         het=het, n=len(got),
                         theta=float(np.nanmedian(th)),
                         theta_iqr=float(q75 - q25),
                         scatter=float(np.nanmedian(sc)),
                         rec=float(rec.mean()),
                         label_drift=float(np.nanmedian(np.abs(rat - 1.0)))))
    return pd.DataFrame(rows)


# A synthetic class may be HARDER than the real one; it must never be EASIER.
# theta_synth < theta_real means the synthetic curve folds more tightly than the
# star it is imitating, so the model is trained on a cleaner problem than the one
# it is deployed on -- the domain gap in the direction that costs real accuracy.
# Overshooting merely trains a conservative model.  Both targets are therefore
# FLOORS, not centres, and the search minimises the overshoot above them.
#
# The floor is 1.00x, and `UNDER_TOL` is NOT part of it.  Scoring the shortfall
# from `1 - UNDER_TOL` instead makes the whole band [0.98, 1.00] a plateau --
# every cell in it has zero shortfall AND zero overshoot, so nothing pulls the
# pick to the safe side and the tie is broken by row order.  Measured: with that
# rule Cepheids selected 0.99x and DSCT 0.98x/0.98x, both sitting at the BOTTOM
# of the band, which is the one direction the rule exists to forbid.  The
# tolerance survives only as the reporting threshold and as the label for a
# class that genuinely cannot reach the floor.
UNDER_TOL = 0.02        # reporting tolerance, NOT a licence to undershoot
OVER_TOL = 0.15         # how far above the median floors the spread may buy
UNDER_MARGIN = 0.02     # how far above the floors the pick must sit; see choose


# Confirmation.  The search scores every cell on ONE draw of n_cal curves
# (common random numbers), so whatever that draw's luck is, every cell shares
# it and no amount of search can see it; and choosing the best of ~250 noisy
# cells is itself biased toward cells whose noise flattered them.  Measured:
# EA picked at theta 1.07x on its 800-curve draw folded at 0.997x in the
# 15,000/class product, while every other class landed within 3% of its pick.
# The fix is the usual one for selection on a noisy score: re-measure the
# leading candidates on an independent, larger draw and choose on that alone.
CONFIRM_K0 = 1_000_000   # curve-index offset of the confirmation draw
CONFIRM_SEED = 1         # added to --seed for the confirmation draw


def candidates(grid, theta_t, scatter_t, r_real, iqr_t, margin, k):
    """The `k` cells the confirmation re-measures, in the order `choose` ranks
    them: the selection band first, then the rest of the floor-meeting tier by
    overshoot, then everything else by shortfall -- so a draw that flattered
    the whole class still leaves harder cells in the running."""
    g = grid.copy()
    bar = 0.9 * r_real if np.isfinite(r_real) else 0.0
    lo = np.log1p(margin)
    dt, ds = np.log(g.theta / theta_t), np.log(g.scatter / scatter_t)
    g["_short"] = np.minimum(dt - lo, 0) ** 2 + np.minimum(ds - lo, 0) ** 2
    g["_over"] = np.maximum(dt, 0) ** 2 + np.maximum(ds, 0) ** 2
    have = iqr_t is not None and np.isfinite(iqr_t) and iqr_t > 0
    di = np.log(g.theta_iqr.clip(lower=1e-12) / iqr_t) if have else 0.0
    g["_is"], g["_io"] = np.minimum(di, 0) ** 2, np.maximum(di, 0) ** 2
    g["_feas"] = g.rec >= bar * (1.0 + margin)
    ok = g[g._feas & (g._short <= 1e-12)]
    band = (ok._over.min() + 2.0 * np.log(1.0 + OVER_TOL) ** 2) if len(ok) else 0
    first = ok[ok._over <= band].sort_values(["_is", "_io", "_over"], kind="stable")
    second = ok[ok._over > band].sort_values("_over", kind="stable")
    rest = g.drop(ok.index).sort_values(["_feas", "_short", "_over"],
                                        ascending=[False, True, True],
                                        kind="stable")
    order = pd.concat([first, second, rest])
    cols = ["eta", "red", "drift", "beat", "tau", "het"]
    # with no red noise the correlation time does nothing, and the search
    # grid holds up to five such copies of one cell: keep the first of each
    eff = order[cols].copy()
    eff.loc[eff.red == 0, "tau"] = -1.0
    order = order[~eff.duplicated()]
    return [tuple(float(v) for v in r)
            for r in order[cols].head(k).itertuples(index=False)]


def choose(grid, theta_t, scatter_t, r_real, protocol, iqr_t=None,
           margin=UNDER_MARGIN):
    """Pick the operating point and record what bound it.

    Selection is lexicographic, which needs no arbitrary weight between the two
    targets: first get above both floors (minimise the shortfall, zero if there
    is none), then among the cells that do, sit as close above them as possible.
    """
    g = grid.copy()
    bar = 0.9 * r_real if np.isfinite(r_real) else 0.0
    # the margin applies to every floor, recovery included: measured on the
    # 15,000/class product, ROT picked at 0.902x of the bar-defining recovery
    # came back at 0.878x
    g["feasible"] = g.rec >= bar * (1.0 + margin)
    g["d_theta"] = np.log(g.theta / theta_t)
    g["d_scatter"] = np.log(g.scatter / scatter_t)
    # The spread is a floor too, and for the same reason the medians are: a
    # synthetic class narrower than the real one hides its hard tail from the
    # model.  It is ALSO minimised above that floor.  Treating spread overshoot
    # as free is wrong -- a distribution 3.5x wider than the real one does not
    # only add hard curves, it adds curves EASIER than any real member of the
    # class, which is the one direction this calibration exists to forbid.
    # Measured on HADS, "overshoot is free" selected het = 2.0 at IQR 3.46x
    # where het = 1.2 gives 1.73x at the same medians and better recovery.
    have_iqr = (iqr_t is not None and np.isfinite(iqr_t) and iqr_t > 0
                and "theta_iqr" in g.columns)
    g["d_iqr"] = (np.log(g.theta_iqr.clip(lower=1e-12) / iqr_t) if have_iqr
                  else 0.0)

    if protocol == "spec":
        # the frozen rule, kept verbatim for the A/B: theta only, and the target
        # is CAPPED by what recovery allows -- "never looser than the real class"
        ok = g[g.feasible]
        ceil = ok.theta.max() if len(ok) else g.theta.max()
        target = min(theta_t, ceil)
        cand = ok if len(ok) else g
        pick = cand.iloc[(cand.theta - target).abs().argsort().iloc[0]]
        return pick, target, ("on target"
                              if abs(np.log(pick.theta / theta_t)) < np.log(1.05)
                              else "spec-capped"), None

    # The medians are the calibration; the spread is subordinate to them.
    #
    # Summing the spread shortfall into `short` alongside the medians looks
    # symmetric and is not: `short` has no term for median OVERSHOOT, so once
    # the spread floor is out of reach the search maximises spread at any price.
    # Measured on Cepheids it walked into a red = 0.40, tau = 0.008 corner and
    # returned theta 6.31x and scatter 4.83x -- every cell meeting all three
    # floors was there, so the pick was correct and the objective was wrong.
    #
    # Cepheids is also the case that says the spread should not be chased that
    # hard.  Its real theta is bimodal, not broad: median 0.036 against a p75 of
    # 0.20, i.e. most fold cleanly and a quarter are a mess.  A unimodal
    # multiplier cannot produce that without dragging the median, and that
    # quarter is the one that is quieter than the easy quarter, drift-driven,
    # and 16% harmonic-suspect -- part of it is label impurity, which is exactly
    # what a generator must not manufacture.
    #
    # So: meet the median floors, stay within `OVER_TOL` of them, and only then
    # buy as much spread as that band allows.
    # `margin` raises the floor the shortfall is measured against, without
    # moving the floor everything is REPORTED against.  It exists because
    # "as close above 1.00x as possible" leaves a margin smaller than the
    # measurement's own noise: at n_cal = 800 the bootstrap SE of the median
    # theta ratio is 0.6-2.4%, and the calibration placed DSCT at 1.0004, EW at
    # 1.0027 and EA at 1.0052.  The product is not a bit-exact replay of the
    # calibration -- different template draw, different donors, 15,000 curves
    # instead of 800 -- so a sub-1% margin is a coin flip on the floor, and
    # measured on the 400/class product DSCT came back at 0.997x and EW at
    # 0.992x from exactly there.
    lo = np.log1p(margin)
    g["short"] = (np.minimum(g.d_theta - lo, 0.0) ** 2
                  + np.minimum(g.d_scatter - lo, 0.0) ** 2)
    g["over"] = (np.maximum(g.d_theta, 0.0) ** 2
                 + np.maximum(g.d_scatter, 0.0) ** 2)
    g["iqr_short"] = np.minimum(g.d_iqr, 0.0) ** 2
    g["iqr_over"] = np.maximum(g.d_iqr, 0.0) ** 2
    cand = g[g.feasible]
    if not len(cand):
        cand = g
    tier = cand[cand.short <= cand.short.min() + 1e-12]      # median floors
    # The band is relative to what this class can actually reach, not to 1.00x.
    # An absolute band is eaten by an overshoot the class cannot avoid: HADS
    # cannot get its scatter below 1.19x, which alone costs 0.030 of a 0.039
    # budget, so a cell at (theta 1.08, scatter 1.25, IQR 1.73, recovery 1.00)
    # -- both floors met, spread exceeded -- was excluded while a cell with the
    # same medians and IQR 0.18 was kept.  Measured on the HADS grid, that one
    # comparison is the whole difference between het being selected and not.
    band = tier.over.min() + 2.0 * np.log(1.0 + OVER_TOL) ** 2
    inband = tier[tier.over <= band]
    j = inband.sort_values(["iqr_short", "iqr_over", "over"],
                           kind="stable").index[0]
    pick = inband.loc[j]
    target = theta_t

    # the LABEL, unlike the selection, is allowed the noise tolerance: a class
    # that lands at 0.995x has met the floor to within what an 800-curve median
    # can resolve, and calling that a miss would be false precision
    lo = np.log(1.0 - UNDER_TOL)
    missed = min(pick.d_theta, pick.d_scatter) < lo
    narrow = bool(have_iqr and pick.d_iqr < lo)
    if missed:
        higher = g[(g.theta > pick.theta) | (g.scatter > pick.scatter)]
        why = "recovery-bound" if len(higher[~higher.feasible]) else "mechanism-bound"
        # which knob was pinned at the end of its grid in the hardest cell --
        # for tau that is the SHORT end, since theta rises as the correlation
        # time falls, so it is the only grid read from the bottom
        hard = g.loc[g.theta.idxmax()]
        edge = [k for k, gr in (("eta", C.ETA_GRID), ("red", C.RED_GRID),
                                ("drift", C.DRIFT_GRID), ("beat", C.BEAT_GRID))
                if hard[k] == gr[-1]]
        if hard["tau"] == C.TAU_GRID[0]:
            edge.append("tau")
        bound = "below floor: " + why + (("+grid:" + ",".join(edge)) if edge else "")
    elif pick.over < np.log(1.05) ** 2:
        bound = "on target"
    else:
        bound = "above floor"
    if narrow and not missed:
        bound += "; narrow"
    return pick, target, bound, float(pick.over)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default="joint", choices=("joint", "spec"))
    ap.add_argument("--classes", default="")
    ap.add_argument("--n-cal", type=int, default=150)
    ap.add_argument("--n-real", type=int, default=150)
    ap.add_argument("--n-donor", type=int, default=2000)
    ap.add_argument("--n-jobs", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--margin", type=float, default=UNDER_MARGIN,
                    help="require the medians this far above their floors; 0 "
                         "reproduces the zero-margin rule")
    ap.add_argument("--template-gate", default="depth",
                    choices=C.TEMPLATE_GATES,
                    help="must match what s5_resynth paints from; 'qc' is the "
                         "frozen behaviour and is kept only so the difference "
                         "stays measurable")
    ap.add_argument("--donor-match", default="noise",
                    choices=("noise", "none"),
                    help="match the donor's white noise to the class's real "
                         "noise-to-amplitude distribution (see calibrate.py)")
    ap.add_argument("--outliers", action="store_true",
                    help="inject outlier_frac while measuring; off by default "
                         "because the real theta target is post-hygiene")
    ap.add_argument("--write-char", action="store_true",
                    help="write the chosen knobs back into char_table.parquet")
    ap.add_argument("--confirm", type=int, default=0,
                    help="re-measure the leading cells on an independent draw "
                         "of this many curves and choose on it (0 = off)")
    ap.add_argument("--gpu", action="store_true",
                    help="run theta_snap and the recovery search on the GPUs "
                         "(identical results; see final_pipeline/gpu_pdm.py)")
    ap.add_argument("--confirm-k", type=int, default=24,
                    help="how many leading cells the confirmation re-measures")
    ap.add_argument("--resume-grid", type=Path, default=None,
                    help="take the search stages from this grid parquet "
                         "instead of re-running them (same seed and pool)")
    ap.add_argument("--tag", default="")
    a = ap.parse_args(argv)
    prev = (pd.read_parquet(a.resume_grid) if a.resume_grid is not None
            else None)
    if prev is not None and "stage" in prev:
        prev = prev[prev.stage <= 6]
    t0 = time.time()
    suf = f"_{a.tag}" if a.tag else ""

    ct = pd.read_parquet(CHAR).set_index("cls")
    pri = np.load(PRIORS, allow_pickle=True)
    s1 = pd.read_parquet(S1)
    tsum = pd.read_parquet(TEMPL_SUM)
    hold = set(pd.read_parquet(HOLDOUT).sample_id)
    classes = [c for c in ct.index if c != "UV"]
    if a.classes:
        classes = [c for c in classes if c in a.classes.split(",")]

    # ── template pool ───────────────────────────────────────────────────────
    with h5py.File(TEMPLATES, "r") as f:
        shape = f["shape"][:]
        grid = f["phase_grid"][:].astype(np.float64)
        m0 = f["m0"][:]
        tsid = f["sample_id"].asstr()[:]
        tcls = f["cls"].asstr()[:]
    s1i = s1.set_index("sample_id")
    tptype = s1i.periodicity_type.reindex(tsid).values
    # The SAME predicate the product paints from -- see C.template_pool.  This
    # gated on qc_pass while s5_resynth gated on depth-over-noise, so the knobs
    # were fitted on one set of shapes and applied to another.
    keep = C.template_mask_for(tsid, a.template_gate)
    print(f"template pool [{a.template_gate}]: {int(keep.sum()):,} of "
          f"{len(tsid):,}")

    # ── donor pool: eligible only, compacted ────────────────────────────────
    with h5py.File(DONORS, "r") as f:
        elig = np.where(f["eligible"][:] & (f["n_points"][:] >= C.DONOR_MIN_PTS))[0]
        rng = np.random.default_rng(7)
        pick = np.sort(rng.choice(elig, min(a.n_donor, elig.size), replace=False))
        offs = f["offsets"][:]
        sx = f["sigma_excess"][:]
        tt, ee = f["time_offset"], f["magerr"]
        tc, ec, no, sxo = [], [], [0], []
        for di in pick:
            lo, hi = int(offs[di]), int(offs[di + 1])
            tc.append(tt[lo:hi]); ec.append(ee[lo:hi])
            no.append(no[-1] + (hi - lo)); sxo.append(float(sx[di]))
    dsum = pd.read_parquet(OUTPUT_ROOT / "donors_summary.parquet")
    dw = C.donor_white(dsum.median_magerr.values[pick],
                       dsum.sigma_excess.values[pick])
    order = np.argsort(dw)
    _G.update(shape=shape, grid=grid, m0=m0, seed=a.seed,
              time=np.concatenate(tc), magerr=np.concatenate(ec),
              offsets=np.asarray(no, np.int64),
              sigma_excess=np.asarray(sxo, float),
              white_sorted=dw[order], white_order=order)
    donor_ids = np.arange(len(no) - 1)
    print(f"donor pool: {donor_ids.size:,} eligible windows, "
          f"{_G['time'].size/1e6:.1f}M points "
          f"[{time.time()-t0:.0f}s]", flush=True)

    # ── real-side targets ───────────────────────────────────────────────────
    print("\nreal harmonic-aware recovery bar:")
    r_real = real_recovery(s1, classes, a.n_real, a.n_jobs, a.seed)
    sc_real, sc_n = real_scatter(s1, tsum, classes)
    iqr_real = real_theta_spread(s1, classes)
    nr = C.real_noise_ratio(dsum, s1, classes)
    ab = C.amp_bounds(s1, classes)
    print("\namplitude bounds (real p0.5 - p99.5):")
    for c in classes:
        print(f"  {c:10s} {ab[c][0]:.4f} - {ab[c][1]:.4f} mag")
    print("\nreal scatter budget  sigma_real / (0.5 A):")
    for c in classes:
        print(f"  {c:10s} {sc_real[c]:.4f}   (n={sc_n[c]})")
    print("\nreal theta spread  IQR(theta_refined):")
    for c in classes:
        print(f"  {c:10s} {iqr_real.get(c, float('nan')):.4f}")

    legacy = a.protocol == "spec"
    print(f"\nprotocol={a.protocol}  curves/cell={a.n_cal}  "
          f"gpu={a.gpu}  legacy_paint={legacy}  two_stage={a.protocol != 'spec'}", flush=True)

    grids, reps = [], []
    _G["gpu"] = bool(a.gpu)             # set before the pool forks
    with ProcessPoolExecutor(a.n_jobs) as ex:
        for c in classes:
            tc0 = time.time()
            row = ct.loc[c]
            pool = np.where(keep & (tcls == c))[0]
            if not pool.size:
                print(f"  {c}: no templates, skipped")
                continue
            def draw(seed, n):
                rng = np.random.default_rng([seed, zlib.crc32(c.encode())])
                ti, P, amp, routes, s = C.sample_class(
                    c, row, pri.get(f"{c}/logP"), pri.get(f"{c}/bw", [0.3])[0],
                    (float(row.ap_slope), float(row.ap_intercept),
                     float(row.ap_scatter)), pool, tptype, rng, n,
                    amp_clip=ab[c])
                if (a.donor_match == "noise" and nr.get(c) is not None
                        and nr[c].size):
                    want = nr[c][rng.integers(0, nr[c].size, n)] * 0.5 * amp
                    di = C.match_donor(_G["white_sorted"], _G["white_order"],
                                       want, rng)
                else:
                    di = rng.choice(donor_ids, n, replace=True)
                ofr = (C.outlier_draw(pri.get(f"{c}/outlier_frac"), n,
                                      rng, float(row.outlier_frac))
                       if a.outliers else np.zeros(n))
                return (ti, di, P, amp, routes, s, bool(row.two_freq), ofr,
                        C.amod_kind_for(c))

            draws = draw(a.seed, a.n_cal)

            beats = C.BEAT_GRID if bool(row.two_freq) else (1.0,)
            if a.protocol == "spec":
                cl = [(e, PA.ROUTE_DEFAULTS["quasi"]["red_frac"],
                       PA.ROUTE_DEFAULTS["quasi"]["phase_drift"], 1.0,
                       C.RED_TAU_DEFAULT)
                      for e in C.ETA_GRID]
                g = run_cells(ex, draws, cl, legacy)
                g["stage"] = 1
            elif prev is not None:
                g = prev[prev.cls == c].drop(columns="cls").reset_index(drop=True)
                print(f"  {c:10s} search: {len(g)} cells from {a.resume_grid.name}",
                      flush=True)
            else:
                # Four stages, not the full five-knob outer product.  Adding
                # tau to the coarse pass would multiply every class by 3 (and
                # the beat classes by 4), for ~15 h; tau interacts with exactly
                # one other knob -- `red`, since the two together define the red
                # noise -- and is close to separable from the envelope knobs,
                # which act on the signal rather than on the noise.  So stages
                # 1-2 place (eta, red, drift, beat) at the frozen tau, stage 3
                # re-searches red against the FULL tau grid jointly (red is
                # never inherited, only eta/drift/beat are), and stage 4
                # re-refines the envelope at the winning (red, tau).
                done, parts = set(), []

                def run(cells, stage):
                    cells = [x for x in cells if x not in done]
                    if not cells:
                        return
                    done.update(cells)
                    gg = run_cells(ex, draws, cells, legacy)
                    if len(gg):
                        gg["stage"] = stage
                        parts.append(gg)

                def best():
                    gg = pd.concat(parts, ignore_index=True)
                    return choose(gg, float(row.theta_med), sc_real[c],
                                  r_real[c], a.protocol, iqr_real.get(c),
                                  margin=a.margin)[0], gg

                T0, H0 = (C.RED_TAU_DEFAULT,), (0.0,)
                run(C.cell_grid(C.coarse(C.ETA_GRID), C.coarse(C.RED_GRID),
                                C.coarse(C.DRIFT_GRID), C.coarse(beats),
                                T0, H0), 1)
                w, _ = best()
                run(C.cell_grid(C.neighbourhood(C.ETA_GRID, w.eta),
                                C.neighbourhood(C.RED_GRID, w.red),
                                C.neighbourhood(C.DRIFT_GRID, w.drift),
                                C.neighbourhood(beats, w.beat), T0, H0), 2)
                w, _ = best()
                run(C.cell_grid((w.eta,), C.RED_GRID, (w.drift,), (w.beat,),
                                C.TAU_GRID, H0), 3)
                w, _ = best()
                run(C.cell_grid(C.neighbourhood(C.ETA_GRID, w.eta),
                                C.neighbourhood(C.RED_GRID, w.red),
                                C.neighbourhood(C.DRIFT_GRID, w.drift),
                                C.neighbourhood(beats, w.beat),
                                C.neighbourhood(C.TAU_GRID, w.tau), H0), 4)
                # Stage 5: the spread.  het is swept against the FULL drift grid
                # because the two trade directly -- het widens the population
                # around whatever drift sets, so the best drift at het=0 is not
                # the best drift at het=2.  Stage 6 then re-refines the envelope
                # and the noise at the winning (drift, het).
                w, _ = best()
                run(C.cell_grid((w.eta,), (w.red,), C.DRIFT_GRID, (w.beat,),
                                (w.tau,), C.HET_GRID), 5)
                # Stage 6 refines only what stage 5 could have moved.  A
                # neighbourhood in all six knobs at once is 3^5 = 243 cells,
                # which more than doubles the class and buys refinement in
                # dimensions stage 5 held fixed anyway.
                w, _ = best()
                run(C.cell_grid(C.neighbourhood(C.ETA_GRID, w.eta),
                                C.neighbourhood(C.RED_GRID, w.red),
                                (w.drift,), (w.beat,), (w.tau,),
                                C.neighbourhood(C.HET_GRID, w.het)), 6)
                g = pd.concat(parts, ignore_index=True)
            search = g
            if a.confirm > 0 and a.protocol != "spec":
                cells = candidates(g, float(row.theta_med), sc_real[c],
                                   r_real[c], iqr_real.get(c), a.margin,
                                   a.confirm_k)
                g7 = run_cells(ex, draw(a.seed + CONFIRM_SEED, a.confirm),
                               cells, legacy, k0=CONFIRM_K0)
                g7["stage"] = 7
                g = g7                      # the choice is made on this alone
                search = pd.concat([search, g7], ignore_index=True)
            search = search.copy()
            search.insert(0, "cls", c)
            grids.append(search)

            pick, target, bound, loss = choose(
                g, float(row.theta_med), sc_real[c], r_real[c], a.protocol,
                iqr_real.get(c), margin=a.margin)
            reps.append(dict(
                cls=c, protocol=a.protocol, n_cal=a.n_cal,
                n_confirm=int(a.confirm), n_measured=int(pick.n),
                theta_real=float(row.theta_med), theta_synth=float(pick.theta),
                theta_ratio=float(pick.theta / row.theta_med),
                scatter_real=sc_real[c], scatter_synth=float(pick.scatter),
                scatter_ratio=float(pick.scatter / sc_real[c]),
                rec_real=r_real[c], rec_synth=float(pick.rec),
                eta=float(pick.eta), red=float(pick.red), drift=float(pick.drift),
                beat=float(pick.beat), tau=float(pick.tau),
                het=float(pick.het),
                theta_iqr_real=float(iqr_real.get(c, np.nan)),
                theta_iqr_synth=float(pick.theta_iqr),
                theta_iqr_ratio=float(pick.theta_iqr / iqr_real[c])
                if np.isfinite(iqr_real.get(c, np.nan)) and iqr_real[c] > 0
                else float("nan"),
                n_cells=int(len(search)),
                label_drift=float(pick.label_drift), target_theta=float(target),
                bound=bound, loss=loss, seconds=round(time.time() - tc0, 1)))
            print(f"  {c:10s} eta={pick.eta:<5.2f} red={pick.red:<5.2f} "
                  f"drift={pick.drift:<5.2f} beat={pick.beat:<4.2f} "
                  f"tau={pick.tau:<6.3f} het={pick.het:<4.1f} | theta {pick.theta:.3f}/"
                  f"{row.theta_med:.3f} = {pick.theta/row.theta_med:5.2f}x | "
                  f"scat {pick.scatter/sc_real[c]:5.2f}x | iqr "
                  f"{pick.theta_iqr/iqr_real[c] if iqr_real.get(c) else float('nan'):5.2f}x"
                  f" | rec {pick.rec:.2f}/"
                  f"{r_real[c]:.2f} | {bound}  [{time.time()-tc0:.0f}s]",
                  flush=True)

    G = pd.concat(grids, ignore_index=True)
    R = pd.DataFrame(reps)
    G.to_parquet(OUTPUT_ROOT / f"calibration_grid{suf}.parquet", index=False)
    R.to_parquet(OUTPUT_ROOT / f"calibration_report{suf}.parquet", index=False)

    pd.set_option("display.width", 250, "display.max_columns", 40)
    print("\n=== calibration ===")
    print(R[["cls", "eta", "red", "drift", "beat", "tau", "het", "theta_real",
             "theta_synth", "theta_ratio", "scatter_ratio", "theta_iqr_ratio",
             "rec_real", "rec_synth", "label_drift", "bound"]].to_string(
                 index=False, float_format=lambda v: f"{v:8.3f}"))
    summary = {
        "protocol": a.protocol, "n_cal": a.n_cal, "n_real": a.n_real,
        "n_confirm": a.confirm, "confirm_k": a.confirm_k,
        "n_donor": int(donor_ids.size),
        "cells_per_class": {r["cls"]: r["n_cells"] for r in reps},
        "median_theta_ratio": float(R.theta_ratio.median()),
        "median_scatter_ratio": float(R.scatter_ratio.median()),
        "classes_on_target": int((R.bound == "on target").sum()),
        "classes_at_or_above_theta_floor":
            int((R.theta_ratio >= 1.0 - UNDER_TOL).sum()),
        "min_theta_ratio": float(R.theta_ratio.min()),
        "median_theta_iqr_ratio": float(R.theta_iqr_ratio.median()),
        "min_theta_iqr_ratio": float(R.theta_iqr_ratio.min()),
        "classes_at_or_above_spread_floor":
            int((R.theta_iqr_ratio >= 1.0 - UNDER_TOL).sum()),
        "bounds": R.bound.value_counts().to_dict(),
        "seconds": round(time.time() - t0, 1),
    }
    (OUTPUT_ROOT / f"calibration_summary{suf}.json").write_text(
        json.dumps(summary, indent=2))
    print("\n" + json.dumps(summary, indent=2))

    if a.write_char:
        ct2 = pd.read_parquet(CHAR)
        ct2["drift_amp"] = ct2.cls.map(dict(zip(R.cls, R.eta))).astype(float)
        ct2["red_frac"] = ct2.cls.map(dict(zip(R.cls, R.red))).astype(float)
        ct2["phase_drift"] = ct2.cls.map(dict(zip(R.cls, R.drift))).astype(float)
        ct2["beat_scale"] = ct2.cls.map(dict(zip(R.cls, R.beat))).astype(float)
        ct2["red_tau_frac"] = ct2.cls.map(dict(zip(R.cls, R.tau))).astype(float)
        ct2["amod_kind"] = ct2.cls.map(C.amod_kind_for)
        ct2["knob_het"] = ct2.cls.map(dict(zip(R.cls, R.het))).astype(float)
        ct2.to_parquet(CHAR, index=False)
        print(f"\n-> wrote drift_amp / red_frac / phase_drift / beat_scale"
              f" / red_tau_frac into {CHAR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
