"""S5 resynthesis: paint the calibrated population.

A synthetic curve is a real template painted onto a real donor cadence.  The
period and amplitude are drawn from the class prior, never copied from the
source object, so the label cannot leak through the morphology or the window.

Spec: ztf_procedure.tex sec. Resynthesis.  The departures below are deliberate
and each one is measured; see S5_CALIBRATE.md and S5_RESYNTH.md.

DEPARTURES FROM THE SPEC
------------------------
1.  **The template gate.**  The spec paints every non-alias, non-hold-out,
    foldable template and says explicitly that `qc_pass` is not in the
    predicate -- 58,060 shapes here, of which only 54.5% pass QC.  Measured,
    the QC-fail half is not one population.  For most classes those templates
    have a peak-to-peak BELOW their own fit residual (DSCT 0.80, RRcd 0.93,
    GCAS 1.00, YSO 1.02, EW 1.16 in units of 2 sigma_real): the "shape" is a
    noise realisation, and painting it teaches the model a morphology no star
    has.  But EA fails QC the other way -- its QC-fail templates have HIGHER
    depth-over-noise than its QC-pass ones (29.5 vs 12.2) and fail on
    chi2_red = 15.1, i.e. they are real deep eclipses the fitter could not
    model.  A blanket keep and a blanket drop are both wrong, so the gate is on
    the quantity that matters, `amp_range / (2 sigma_real) >= MIN_DEPTH_SNR`,
    and `qc_pass` is not used.  `--template-gate` switches it back to either
    frozen behaviour so the difference stays measurable.

2.  **The knobs are not all class constants.**  The spec draws only the warp
    per curve and says phase drift "is always the small route default and is
    never overwritten".  Both are departures here: the drift is calibrated, and
    `knob_het` spreads (amod, red_frac, phase_drift) per curve.  Without it the
    synthetic theta IQR is 8% of the real one for Cepheids and 19% for HADS --
    the class is generated far too homogeneous and the model never meets the
    hard quarter of the population it is deployed on.

3.  **theta_synth uses this pipeline's ruler** (15 bins, origins averaged), not
    the spec's 10-bin single-origin copy, so it is comparable with `theta_med`
    and with everything else in the pipeline.

4.  **The donor is drawn noise-matched, not uniformly.**  The spec picks a
    donor window at random.  But the donor sets `donor_white / (0.5 A)`, and
    that ratio *is* the difficulty for every low-amplitude class -- so a
    uniform draw silently replaces the class's real noise population with the
    pool average.  s5_calibrate already draws the donor to reproduce the real
    per-class ratio, and applying its knobs under a different donor policy
    would be fitting one population and shipping another.  `--donor-match
    uniform` restores the spec draw so the size of the difference stays
    measurable; it was 0.06x the real ratio for YSO.

5.  The paint itself carries the S5 fixes: log-normal envelope, amplitude-
    sharing beat, additive envelope for eclipsers, calibrated red-noise
    correlation time, per-curve glitch rate.  See paint.py.

STORAGE
-------
Times and magerr are NOT duplicated.  Each curve stores `donor_index`, and the
window is read back from `donors.h5` -- the same decision S4 made when it stored
`t0` plus a float32 offset instead of an absolute float64 time.  Duplicating
them would add ~21 GB to buy nothing.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from final_pipeline import calibrate as C, char, paint as PA, pdm  # noqa: E402
from final_pipeline.config import OUTPUT_ROOT                      # noqa: E402

TEMPLATES = OUTPUT_ROOT / "templates.h5"
TEMPL_SUM = OUTPUT_ROOT / "templates_summary.parquet"
DONORS = OUTPUT_ROOT / "donors.h5"
CHAR = OUTPUT_ROOT / "char_table.parquet"
PRIORS = OUTPUT_ROOT / "char_priors.npz"
HOLDOUT = OUTPUT_ROOT / "holdout.parquet"
S1 = OUTPUT_ROOT / "s1_refine.parquet"

PER_CLASS = 15_000
SEED = 0
WORKER_STRIDE = 10_000_000
MIN_DEPTH_SNR = C.MIN_DEPTH_SNR
MIN_DONOR_PTS = 100
P_MIN, P_MAX = 0.02, C.P_CAP        # C.P_CAP: 27 d on TESS, FP_P_CAP for ZTF
A_MIN, A_MAX = 1e-3, 5.0
LOGP_PAD = 0.20
PARTIAL_CYCLES = 1.5
SPLIT_FRACS = (0.80, 0.10, 0.10)
SPLIT_SEED = 42

_G: dict = {}


def _init(g):
    global _G
    _G = g


def _one(job):
    """Paint one curve.  Returns (mag, provenance) or None if the job is dropped."""
    (i, ti, di, P, amp, route, s, eta, red, drift, beat, tau, het,
     two_freq, ofrac, kind) = job
    a, b = int(_G["offsets"][di]), int(_G["offsets"][di + 1])
    if b - a < MIN_DONOR_PTS:
        return None                       # spec: dropped, not retried
    t = _G["time"][a:b].astype(np.float64)
    e = _G["magerr"][a:b].astype(np.float64)
    sx = float(_G["sigma_excess"][di])
    if not np.isfinite(sx):
        sx = 0.0
    t = t - t[0]

    rng = np.random.default_rng(SEED * WORKER_STRIDE + i)
    u = C.het_multiplier(het, i, seed=SEED + 991)
    knobs = C.knobs_for(route, eta * u, red * u, drift * u, s, two_freq, ofrac,
                        beat=beat, red_tau_frac=tau, amod_kind=kind)
    m = PA.paint(rng, _G["shape"][ti], _G["grid"], P, amp,
                 float(_G["m0"][ti]), t, e, sx, route, knobs)

    Tw = float(t[-1] - t[0])
    white = np.sqrt(e ** 2 + sx ** 2)
    gpu = _G.get("gpu", False)          # theta_snap + recovery measured on GPU
    # The harmonic-aware recovery rate is the safety check the whole
    # calibration is built around -- R_synth >= 0.9 R_real -- so the product
    # carries it per curve rather than making every consumer re-derive it.
    ratio = (C.best_ratio(t, m, P) if _G.get("recovery", True) and not gpu
             else np.nan)
    return (m if gpu else m.astype(np.float32), dict(
        job=i, template_index=ti, donor_index=di, P=P, amplitude=amp,
        route=route, asym_s=s, het_mult=float(u), outlier_frac=ofrac,
        n_points=int(b - a), baseline=Tw,
        is_partial=bool(Tw < PARTIAL_CYCLES * P),
        theta_synth=float(pdm.theta(t, m, P)),
        theta_snap=np.nan if gpu else float(C.theta_refined_like(t, m, P)),
        p_ratio=float(ratio), recovered=bool(C.harm_recovered(ratio)),
        snr=float(0.5 * amp / np.median(white)) if np.median(white) > 0 else np.nan))


def gather(f, lo, hi, names):
    """Concatenate `f[name][lo[i]:hi[i]]` for every span, in span order.

    The obvious loop of 62,542 individual h5py slices costs ~275 s and is
    re-paid by every run.  90% of the file's points are eligible, so one
    sequential read per dataset and an in-memory gather is far cheaper.  The
    mask is a boolean over the point axis (~1 GB) rather than an int64 index
    array (~8 GB), and each full column is released before the next is read.

    The spans come from a partition (`offsets` is monotonic and `elig` is
    ascending), so file order IS span order and the result is byte-identical to
    the loop -- which `tests/test_resynth.py` checks, because a misalignment
    here would shift every curve's window onto the wrong star and nothing
    downstream would notice.
    """
    mask = np.zeros(int(hi[-1]), bool)
    for a, b in zip(lo, hi):
        mask[a:b] = True
    out = {}
    for name in names:
        full = f[name][:mask.size]
        out[name] = full[mask]
        del full
    return out


template_pool = C.template_pool   # one predicate, shared with s5_calibrate


def draw_logP(c, pri, lo, hi, n, rng, tries=40):
    """log10 P from the class KDE, confined to the support by RESAMPLING.

    `calibrate.draw_logP` is the one definition; the calibration calls the same
    function, so both paths draw the same period marginal.  Clipping instead put
    every rejected draw on the boundary exactly -- with the bandwidth read as an
    absolute dex, 49% of RRab and 58% of RRcd on one of two period values.
    """
    return C.draw_logP(pri.get(f"{c}/logP"), float(pri.get(f"{c}/bw", [0.3])[0]),
                       lo, hi, n, rng, tries)


def draw_jobs(c, row, pool_idx, ptypes, pri, n, rng, amp_clip=None):
    """One class's recipes: template, route, (P, A), and the per-curve knobs.

    Period and amplitude come from the class prior, never from the template, so
    the same shape appears at many labels and the morphology cannot encode the
    answer.  A partial job ignores the KDE and draws a long period instead, so
    the donor window covers under 1.5 cycles.

    `amp_clip` is the class's own real amplitude support, `calibrate.amp_bounds`.
    It is not optional in production and defaults to the global `(A_MIN, A_MAX)`
    only so the unclipped draw stays reachable for the ablation.  A|P is
    log-normal and a Gaussian in the log has no upper bound where a class of
    star does: with the global cap, 15.8% of synthetic EW came out brighter
    than the brightest real EW, at up to 5 mag against a real 1.17 (also EA
    4.0%, RRab 8.2%, YSO 6.0%, Cepheids 4.2%, HADS 4.2%).  The calibration has
    always clipped -- `s5_calibrate` passes `amp_bounds` into
    `calibrate.sample_class` -- so leaving it out here fitted the knobs on one
    amplitude distribution and shipped another, which is the same defect as the
    donor policy and the template gate.  It is also in the forbidden direction:
    amplitude is the denominator of `w = sigma_w / (0.5 A)`, so an
    over-large A makes the curve EASIER than any real member of its class.
    The support is enforced by redrawing (`calibrate.draw_amp`), not clipping:
    a clip put 15.3% of EW on one amplitude.
    """
    ti = pool_idx[rng.integers(0, pool_idx.size, n)]
    routes = np.array([PA.ROUTE_MAP[p] for p in ptypes[ti]], dtype=object)
    part = rng.random(n) < float(row.partial_frac)
    routes[part] = "partial"

    lo, hi = C.logP_support(row)
    y = np.empty(n)
    nrm = ~part
    if nrm.any():
        y[nrm] = draw_logP(c, pri, lo, hi, int(nrm.sum()), rng)
    if part.any():
        y[part] = C.partial_logP(row, int(part.sum()), rng)
    P = np.clip(10.0 ** y, P_MIN, P_MAX)

    lo_a, hi_a = amp_clip if amp_clip is not None else (A_MIN, A_MAX)
    A = C.draw_amp(P, float(row.ap_slope), float(row.ap_intercept),
                   float(row.ap_scatter), lo_a, hi_a, rng)

    s = np.clip(rng.normal(0.0, float(row.asym_med) if np.isfinite(row.asym_med)
                           else 0.0, n), -0.4, 0.4)
    ofr = C.outlier_draw(pri.get(f"{c}/outlier_frac"), n, rng,
                         float(row.outlier_frac))
    return ti, routes, P, A, s, ofr, part


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=PER_CLASS)
    ap.add_argument("--classes", default="")
    ap.add_argument("--n-jobs", type=int, default=30)
    ap.add_argument("--gpu", action="store_true",
                    help="measure theta_snap and recovery on the GPUs "
                         "(identical results; see final_pipeline/gpu_pdm.py)")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--template-gate", default="depth",
                    choices=("depth", "qc", "none"),
                    help="'depth' keeps amp_range/(2 sigma_real) >= "
                         "MIN_DEPTH_SNR (default; see departure 1), 'qc' uses "
                         "the composite qc_pass flag, 'none' reproduces the "
                         "spec's pool exactly")
    ap.add_argument("--class-weight", default="balanced",
                    choices=("balanced", "sqrt", "real"),
                    help="how the curve budget is split across classes. "
                         "'balanced' gives every class --per-class curves (the "
                         "spec); 'sqrt' and 'real' split --total in proportion "
                         "to sqrt(N_real) or N_real.  Balancing the CLASSES "
                         "unbalances the PERIODS: measured, it over-samples "
                         "P~0.3 d by 4.4x and under-samples P>8 d to 0.39x of "
                         "the real cohort, because ROT+GCAS are 84%% of real "
                         "and 18%% of balanced.")
    ap.add_argument("--total", type=int, default=0,
                    help="curve budget for --class-weight sqrt/real "
                         "(default: --per-class x n_classes)")
    ap.add_argument("--counts", default="",
                    help="explicit per-class budget, 'EW=15000,EA=8000,...'; "
                         "restricts --classes to the names given and overrides "
                         "--per-class / --class-weight")
    ap.add_argument("--no-amp-clip", action="store_true",
                    help="draw amplitudes without the class's real p0.5-p99.5 "
                         "support, reproducing the spec.  15.8%% of EW then "
                         "come out brighter than the brightest real EW.")
    ap.add_argument("--no-recovery", action="store_true",
                    help="skip the per-curve harmonic-aware period search "
                         "(~40%% of the paint cost); p_ratio/recovered are "
                         "then NaN/False and the safety check is unavailable")
    ap.add_argument("--donor-match", default="noise",
                    choices=("noise", "uniform"),
                    help="'noise' picks a donor whose white noise reproduces "
                         "the class's real donor_white/(0.5 A) distribution -- "
                         "the policy the knobs were calibrated under. "
                         "'uniform' draws from the whole pool and is kept only "
                         "so the difference stays measurable.")
    ap.add_argument("--out", type=Path, default=OUTPUT_ROOT / "synth.h5")
    ap.add_argument("--char", type=Path, default=CHAR,
                    help="char table to read the knobs from; a copy with the knobs\n"
                         "zeroed builds the naive control of the transfer test")
    a = ap.parse_args(argv)
    t0 = time.time()

    ct = pd.read_parquet(a.char).set_index("cls")
    pri = dict(np.load(PRIORS, allow_pickle=True))
    need = ["drift_amp", "red_frac", "phase_drift", "beat_scale", "red_tau_frac"]
    miss = [k for k in need if ct[k].isna().any()]
    if miss:
        raise SystemExit(f"char_table has unset knobs {miss}; run s5_calibrate")

    ts, keep = template_pool(a.template_gate)
    with h5py.File(TEMPLATES, "r") as f:
        shape = f["shape"][:]
        grid = f["phase_grid"][:].astype(np.float64)
        m0 = f["m0"][:]
        tsid = f["sample_id"].asstr()[:]
    order = {s_: i for i, s_ in enumerate(tsid)}
    ts = ts.assign(h5=ts.sample_id.map(order))
    keep = keep[ts.h5.notna()]
    ts = ts[ts.h5.notna()]
    ptypes = np.array(["clean_periodic"] * len(tsid), dtype=object)
    ptypes[ts.h5.astype(int).values] = ts.ptype.values

    classes = [c for c in ct.index if c != "UV"]
    if a.classes:
        classes = [c for c in classes if c in a.classes.split(",")]
    kept = ts[keep]
    n_of = class_budget(a, classes)
    classes = [c for c in classes if c in n_of]
    print(f"template pool [{a.template_gate}]: {len(kept):,} of {len(ts):,} "
          f"({len(kept)/max(len(ts),1):.1%})")
    for c in classes:
        nsh = int((kept.cls == c).sum())
        print(f"  {c:10s} {nsh:6,d} shapes -> {n_of[c]:,} curves "
              f"({n_of[c]/max(nsh,1):.0f}x reuse)")

    with h5py.File(DONORS, "r") as f:
        elig = np.where(f["eligible"][:] & (f["n_points"][:] >= MIN_DONOR_PTS))[0]
        offs = f["offsets"][:]
        sx = f["sigma_excess"][:]
        lo_, hi_ = offs[elig], offs[elig + 1]
        cnt = (hi_ - lo_).astype(np.int64)
        no = np.concatenate(([0], np.cumsum(cnt)))
        sxo = np.nan_to_num(sx[elig].astype(float))
        # 62,542 individual h5py slices cost ~275 s and are re-paid by every
        # run.  90% of the file's points are eligible, so one sequential read
        # per dataset and an in-memory gather is both faster and no larger at
        # peak -- the full array is released before the next one is read.
        cols = gather(f, lo_, hi_, ("time_offset", "magerr"))
    _G.update(time=cols["time_offset"], magerr=cols["magerr"],
              offsets=no, sigma_excess=sxo,
              shape=shape, grid=grid, m0=m0)
    del cols
    _G["recovery"] = not a.no_recovery
    _G["gpu"] = bool(a.gpu)
    n_donor = len(no) - 1

    # The donor is not a neutral carrier: it sets donor_white/(0.5 A), the
    # noise-to-amplitude ratio, which is most of the difficulty for the
    # low-amplitude classes.  s5_calibrate chose every knob with the donor
    # drawn to reproduce the class's REAL distribution of that ratio, so
    # drawing uniformly here would apply those knobs to a population they were
    # never fitted to.  Measured on a 400/class smoke, uniform draws gave YSO a
    # ratio 0.06x the real one (16x too quiet), RRab 0.31x, EB/EW 0.38x, and
    # GCAS 2.18x -- six classes then landed BELOW the theta floor the
    # calibration had cleared.
    s1 = pd.read_parquet(S1)
    dsum = pd.read_parquet(OUTPUT_ROOT / "donors_summary.parquet")
    dw = C.donor_white(dsum.median_magerr.values[elig],
                       dsum.sigma_excess.values[elig])
    order = np.argsort(dw)
    nr = C.real_noise_ratio(dsum, s1, classes)
    # the class's own amplitude support, the same call s5_calibrate makes
    amp_clip = C.amp_bounds(s1[char.prior_mask(s1)], classes)
    print(f"donor pool: {n_donor:,} windows, {_G['time'].size/1e6:.1f}M points "
          f"[{time.time()-t0:.0f}s]", flush=True)
    return run(a, ct, pri, ts, keep, ptypes, classes, elig, n_donor, t0,
               dw[order], order, nr, n_of, amp_clip)


def class_budget(a, classes):
    """How many curves each class gets.

    `balanced` is the spec and is not neutral: balancing the classes unbalances
    the periods.  ROT and GCAS are 84% of the real prior-eligible cohort and
    both are long-period, so an equal split squeezes them to 18% and moves the
    period marginal well away from the one the model is deployed on --
    measured, P~0.3 d over-sampled 4.4x and P>8 d covered at 0.39x, with
    KL(balanced || real) = 0.262 nats.  It also drives the morphology reuse:
    RRcd repeats its 95 shapes 158 times.

    `sqrt` is the usual compromise and prices out well here: KL 0.041, P>8 d
    coverage 0.73x, and the rare classes still get thousands of curves (RRcd
    3,080, YSO 4,649) at a quarter of the reuse.  `real` matches the marginal
    exactly but leaves RRcd 289 curves from 95 shapes, which is not a class.
    """
    if getattr(a, "counts", ""):
        want = {k.strip(): int(v) for k, v in
                (kv.split("=") for kv in a.counts.split(",") if kv.strip())}
        missing = sorted(set(want) - set(classes))
        if missing:
            raise SystemExit(f"--counts names classes not in the char table: {missing}")
        return {c: want[c] for c in classes if c in want and want[c] > 0}
    if a.class_weight == "balanced":
        return {c: int(a.per_class) for c in classes}
    s1 = pd.read_parquet(S1)
    n = s1.loc[char.prior_mask(s1), "cls"].value_counts()
    w = {c: float(max(n.get(c, 0), 1)) for c in classes}
    if a.class_weight == "sqrt":
        w = {c: v ** 0.5 for c, v in w.items()}
    tot = a.total or int(a.per_class) * len(classes)
    z = sum(w.values())
    return {c: max(1, int(round(tot * w[c] / z))) for c in classes}


def run(a, ct, pri, ts, keep, ptypes, classes, elig, n_donor, t0,
        white_sorted, white_order, nr, n_of, amp_clip):
    """Draw every job, paint in parallel, stream to disk, then split."""
    jobs, meta = [], []
    i = 0
    for c in classes:
        row = ct.loc[c]
        pool_idx = ts.loc[keep & (ts.cls == c), "h5"].astype(int).values
        if not pool_idx.size:
            print(f"  {c}: no templates after the gate, skipped")
            continue
        rng = np.random.default_rng([a.seed, zlib.crc32(c.encode())])
        ti, routes, P, A, s, ofr, part = draw_jobs(
            c, row, pool_idx, ptypes, pri, n_of[c], rng,
            amp_clip=None if a.no_amp_clip else amp_clip.get(c))
        if a.donor_match == "noise" and nr.get(c) is not None and nr[c].size:
            want = nr[c][rng.integers(0, nr[c].size, n_of[c])] * 0.5 * A
            di = C.match_donor(white_sorted, white_order, want, rng)
        else:
            di = rng.integers(0, n_donor, n_of[c])
        kind = C.amod_kind_for(c)
        het = float(row.knob_het) if "knob_het" in row and np.isfinite(
            row.knob_het) else 0.0
        for k in range(n_of[c]):
            jobs.append((i, int(ti[k]), int(di[k]), float(P[k]), float(A[k]),
                         routes[k], float(s[k]), float(row.drift_amp),
                         float(row.red_frac), float(row.phase_drift),
                         float(row.beat_scale), float(row.red_tau_frac), het,
                         bool(row.two_freq), float(ofr[k]), kind))
            meta.append(c)
            i += 1
    print(f"\n{len(jobs):,} jobs drawn [{time.time()-t0:.0f}s]", flush=True)

    a.out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    with h5py.File(a.out, "w") as out, \
            ProcessPoolExecutor(a.n_jobs, initializer=_init,
                                initargs=(_G,)) as ex:
        mag = out.create_dataset("mag", shape=(0,), maxshape=(None,),
                                 dtype=np.float32, chunks=(1 << 20,),
                                 compression="lzf")
        n_written = 0
        offsets = [0]
        # Append in blocks, not per curve.  `mag` is chunked at 1M elements =
        # 4 MB compressed, well over the default 1 MB chunk cache, so writing
        # one ~16k-point curve at a time makes HDF5 read-modify-write a whole
        # compressed chunk for each of the 64 curves that share it.  The paint
        # is parallel; this write is not, so it is the one place at 165k curves
        # where a constant factor shows up as wall clock.
        FLUSH = 1 << 22
        buf, buf_n = [], 0
        def results():
            if not _G.get("gpu"):
                yield from ex.map(_one, jobs, chunksize=16)
                return
            from final_pipeline import gpu_pdm
            for grp, res in gpu_pdm.pipelined(ex, _one, jobs, group=int(os.environ.get("FP_GPU_GROUP", 8000)),
                                              chunksize=16):
                got = [r for r in res if r is not None]
                ts = []
                for _, pv in got:
                    di = pv["donor_index"]
                    a0, b0 = int(_G["offsets"][di]), int(_G["offsets"][di + 1])
                    t = _G["time"][a0:b0].astype(np.float64)
                    ts.append(t - t[0])
                ratio, snap = gpu_pdm.measure(ts, [m for m, _ in got],
                                              [pv["P"] for _, pv in got])
                it = iter(zip(got, ratio, snap))
                for r in res:
                    if r is None:
                        yield None
                        continue
                    (m, pv), rt, th = next(it)
                    pv["p_ratio"] = float(rt)
                    pv["recovered"] = bool(C.harm_recovered(rt))
                    pv["theta_snap"] = float(th)
                    yield m.astype(np.float32), pv

        for j, res in enumerate(results()):
            if res is None:
                continue
            m, prov = res
            buf.append(m)
            buf_n += m.size
            n_written += m.size
            offsets.append(n_written)
            prov["cls"] = meta[prov["job"]]
            rows.append(prov)
            if buf_n >= FLUSH:
                blk = np.concatenate(buf)
                mag.resize((n_written,))
                mag[n_written - blk.size:n_written] = blk
                buf, buf_n = [], 0
            if (j + 1) % 20000 == 0:
                print(f"  {j+1:,}/{len(jobs):,}  "
                      f"{n_written/1e6:.0f}M points  "
                      f"[{time.time()-t0:.0f}s]", flush=True)

        if buf_n:                       # the tail, or the file is truncated
            blk = np.concatenate(buf)
            mag.resize((n_written,))
            mag[n_written - blk.size:n_written] = blk

        df = pd.DataFrame(rows)
        # donor index is stored into the COMPACTED pool, so record the mapping
        df["donor_sample_row"] = elig[df.donor_index.values]
        df["template_id"] = df.template_index.values

        # split by template_id so a morphology never spans two splits
        rs = np.random.default_rng(SPLIT_SEED)
        df["split"] = "train"
        for c, g in df.groupby("cls"):
            tid = np.sort(g.template_id.unique())
            perm = rs.permutation(tid.size)
            n_tr = int(round(SPLIT_FRACS[0] * tid.size))
            n_va = int(round(SPLIT_FRACS[1] * tid.size))
            lab = np.array(["train"] * tid.size, dtype=object)
            lab[perm[n_tr:n_tr + n_va]] = "val"
            lab[perm[n_tr + n_va:]] = "test"
            df.loc[g.index, "split"] = pd.Series(
                g.template_id.map(dict(zip(tid, lab))).values, index=g.index)

        out.create_dataset("offsets", data=np.asarray(offsets, np.int64))
        for col, dt in (("cls", None), ("route", None), ("split", None)):
            out.create_dataset(col, data=df[col].astype(str).values.astype("S16"))
        for col in ("P", "amplitude", "theta_synth", "theta_snap", "snr",
                    "p_ratio", "asym_s",
                    "het_mult", "outlier_frac", "baseline"):
            out.create_dataset(col, data=df[col].values.astype(np.float64))
        for col in ("template_index", "donor_index", "donor_sample_row",
                    "n_points", "job"):
            out.create_dataset(col, data=df[col].values.astype(np.int64))
        out.create_dataset("is_partial", data=df.is_partial.values)
        out.create_dataset("recovered", data=df.recovered.values)
        out.attrs["seed"] = a.seed
        out.attrs["template_gate"] = a.template_gate
        out.attrs["donor_match"] = a.donor_match
        out.attrs["amp_clip"] = "none" if a.no_amp_clip else "class p0.5-p99.5"
        out.attrs["donors_h5"] = str(DONORS)
        out.attrs["note"] = ("time and magerr are NOT stored; read them from "
                             "donors.h5 via donor_sample_row")

    # derived from --out, so two runs with different gates cannot clobber each
    # other's provenance (the default outputs/synth.h5 still gives
    # outputs/synth_summary.parquet)
    summary_path = a.out.parent / f"{a.out.stem}_summary.parquet"
    df.to_parquet(summary_path, index=False)
    pd.set_option("display.width", 240)
    print(f"\n{len(df):,} curves, {n_written/1e6:.0f}M points -> {a.out}")
    g = df.groupby("cls").agg(
        n=("P", "size"), P=("P", "median"), A=("amplitude", "median"),
        theta=("theta_snap", "median"),
        theta_iqr=("theta_snap", lambda v: v.quantile(.75) - v.quantile(.25)),
        theta_at_P=("theta_synth", "median"),
        snr=("snr", "median"), partial=("is_partial", "mean"),
        rec=("recovered", "mean"),
        shapes=("template_id", "nunique"))
    g["real_theta"] = ct.theta_med.reindex(g.index)
    g["theta_x"] = g.theta / g.real_theta
    g["real_iqr"] = (ct.theta_p75 - ct.theta_p25).reindex(g.index)
    g["iqr_x"] = g.theta_iqr / g.real_iqr
    print(g.round(3).to_string())
    low = g.index[g.theta_x < 1.0].tolist()
    if low:
        print(f"\n  WARNING: below the theta floor: "
              + ", ".join(f"{c} {g.theta_x[c]:.2f}x" for c in low))
    print("\nsplit (by template_id, seed 42):")
    print(df.groupby(["split"]).size().to_string())
    summary = {
        "summary_parquet": str(summary_path),
        "n_curves": int(len(df)), "n_points": int(n_written),
        "per_class": a.per_class, "class_weight": a.class_weight,
        "class_budget": {c: int(v) for c, v in n_of.items()}, "seed": a.seed,
        "template_gate": a.template_gate,
        "donor_match": a.donor_match,
        "amp_clip": "none" if a.no_amp_clip else "class p0.5-p99.5",
        "dropped_jobs": int(len(jobs) - len(df)),
        "unique_shapes": {c: int(v) for c, v in g.shapes.items()},
        "split": df.groupby("split").size().to_dict(),
        "seconds": round(time.time() - t0, 1),
    }
    (OUTPUT_ROOT / "synth_summary.json").write_text(json.dumps(summary, indent=2))
    print("\n" + json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
