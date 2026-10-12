"""Is the real signal locally coherent but globally evolving?

The calibration frontier says the real GCAS/YSO curves sit OUTSIDE what the
generator can reach: real GCAS has residual scatter 0.68 of the half amplitude
AND 88% period recovery, while every knob setting that reaches 0.68 scatter has
already dropped recovery to ~0.6.  A mechanism that raises scatter without
costing recovery is one whose signal stays phase-coherent over a few cycles but
whose *profile* changes across the baseline: each chunk agrees on the period,
so the search finds it, but no single mean fold describes the whole series, so
the scatter about that fold is large.

This measures it directly.  For each object, `theta` on the full baseline and
`theta` on ~n_cyc-cycle chunks, at the same period with the same ruler.  A
locally-coherent, globally-evolving star has theta_chunk << theta_full.  A
stationary one -- which is all our generator can paint -- has them equal.
"""
from __future__ import annotations

import argparse
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from final_pipeline import bank, calibrate as C, paint as PA, pdm   # noqa: E402
from final_pipeline.config import OUTPUT_ROOT                       # noqa: E402
from final_pipeline.hygiene import clean as s0_clean                # noqa: E402
from final_pipeline import templates as TP                          # noqa: E402

S1_TABLE = OUTPUT_ROOT / "s1_refine.parquet"
TEMPLATES_H5 = OUTPUT_ROOT / "templates.h5"
OUT = OUTPUT_ROOT / "coherence.parquet"

N_CYC = 3.0          # chunk length, in cycles of the labelled period
MIN_CHUNK_PTS = 40


def chunk_theta(t, m, P, n_cyc=N_CYC):
    """Median theta over contiguous `n_cyc`-cycle chunks, same ruler as global."""
    span = n_cyc * P
    if not np.isfinite(span) or span <= 0:
        return np.nan, 0
    edges = np.arange(t[0], t[-1] + span, span)
    if edges.size < 3:
        return np.nan, 0
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        s = (t >= lo) & (t < hi)
        if s.sum() < MIN_CHUNK_PTS:
            continue
        v = pdm.theta(t[s], m[s], P)
        if np.isfinite(v):
            out.append(v)
    return (float(np.median(out)), len(out)) if out else (np.nan, 0)


def profile_drift(t, m, P, n_cyc=N_CYC, nb=15):
    """How much the *shape* changes between chunks, in units of the amplitude.

    Per chunk, the phase-binned median profile; then the rms spread of those
    profiles about the global one, divided by the global profile's peak-to-peak.
    Separates 'the fold moved' from 'the points are noisy'.
    """
    span = n_cyc * P
    edges = np.arange(t[0], t[-1] + span, span)
    if edges.size < 3:
        return np.nan
    ph = np.mod(t - t[0], P) / P
    b = np.clip((ph * nb).astype(int), 0, nb - 1)
    gl = np.array([np.median(m[b == k]) if (b == k).sum() else np.nan
                   for k in range(nb)])
    if not np.isfinite(gl).all():
        return np.nan
    pp = gl.max() - gl.min()
    if pp <= 0:
        return np.nan
    d = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        s = (t >= lo) & (t < hi)
        if s.sum() < MIN_CHUNK_PTS:
            continue
        bb, mm = b[s], m[s]
        pr = np.array([np.median(mm[bb == k]) if (bb == k).sum() >= 2 else np.nan
                       for k in range(nb)])
        ok = np.isfinite(pr)
        if ok.sum() < nb // 2:
            continue
        # remove the chunk's own mean level: we want SHAPE change, not a jump
        r = (pr[ok] - np.median(pr[ok])) - (gl[ok] - np.median(gl[ok]))
        d.append(np.sqrt(np.mean(r ** 2)))
    return float(np.median(d) / pp) if d else np.nan


_T: dict = {}


def _init(store):
    global _T
    _T = store


def _one(sid):
    ent = _T.get(sid)
    if ent is None:
        return None
    P, amp = ent
    try:
        t, m, e = s0_clean(*bank.read_raw(sid))
    except Exception:
        return None
    if t.size < 200 or not (np.isfinite(P) and P > 0):
        return None
    T = t[-1] - t[0]
    if T < 3 * N_CYC * P:                      # need >= 3 chunks
        return None
    th_g = pdm.theta(t, m, P)
    th_c, nch = chunk_theta(t, m, P)
    ph = np.mod(t - t[0], P) / P
    sig = TP.real_sigma(ph, m)
    return {"sample_id": sid, "n": int(t.size), "P": float(P), "T": float(T),
            "theta_full": float(th_g), "theta_chunk": th_c, "n_chunk": nch,
            "prof_drift": profile_drift(t, m, P),
            "scatter": float(sig / (0.5 * amp)) if amp > 0 else np.nan}


_S: dict = {}


def _init_syn(store):
    global _S
    _S = store


def _syn_one(job):
    """The same three numbers, on a synthetic curve at the calibrated knobs."""
    sid, ti, P, amp, route, s, eta, red, drift, two_freq, ofrac, k = job
    d = _S
    t = d["t"][sid]
    e = d["e"][sid]
    sx = d["sx"][sid]
    rng = np.random.default_rng([7, k])
    knobs = C.knobs_for(route, eta, red, drift, s, two_freq, ofrac, beat=1.0)
    m = PA.paint(rng, d["shape"][ti], d["grid"], P, amp, 0.0, t, e, sx,
                 route, knobs)
    T = t[-1] - t[0]
    if T < 3 * N_CYC * P:
        return None
    th_c, nch = chunk_theta(t, m, P)
    ph = np.mod(t, P) / P
    return {"sample_id": sid, "P": float(P),
            "theta_full": float(pdm.theta(t, m, P)),
            "theta_chunk": th_c, "n_chunk": nch,
            "prof_drift": profile_drift(t, m, P),
            "scatter": float(TP.real_sigma(ph, m) / (0.5 * amp))}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--classes", default="GCAS,YSO,ROT,RRab,EW,DSCT")
    ap.add_argument("--per-class", type=int, default=250)
    ap.add_argument("--n-jobs", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)
    classes = a.classes.split(",")
    t0 = time.time()

    s1 = pd.read_parquet(S1_TABLE)
    # NO qc_pass filter and NO template: `chunk_theta` and `profile_drift` need
    # only P and A.  Selecting on qc_pass would pick the tight folds -- exactly
    # the population bias that made the first scatter target unreachable -- and
    # it throws away 90% of GCAS/ROT/YSO.
    df0 = s1[(s1.cls.isin(classes)) & s1.foldable & (s1.P_refined > 0)
             & (s1.P_refined <= 27.0) & (s1.amplitude > 0)]
    ids, keep = [], {}
    for c in classes:
        g = df0[df0.cls == c]
        if not len(g):
            continue
        v = g.sort_values("sample_id")
        rng = np.random.default_rng([a.seed, zlib.crc32(c.encode())])
        idx = rng.permutation(len(v))[: a.per_class]
        for s_, P, A in v.iloc[idx][["sample_id", "P_refined",
                                     "amplitude"]].itertuples(index=False):
            ids.append(s_)
            keep[s_] = (float(P), float(A))
    print(f"{len(ids):,} objects", flush=True)

    rows = []
    with ProcessPoolExecutor(a.n_jobs, initializer=_init,
                             initargs=(keep,)) as ex:
        for r in ex.map(_one, ids, chunksize=2):
            if r is not None:
                rows.append(r)
    df = pd.DataFrame(rows).merge(s1[["sample_id", "cls"]], on="sample_id",
                                  how="left")
    df["coh"] = df.theta_chunk / df.theta_full
    a.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(a.out, index=False)

    pd.set_option("display.width", 240, "display.max_columns", 40)
    print("\n=== REAL: theta on 5-cycle chunks vs on the full baseline ===")
    print(df.groupby("cls").agg(
        n=("sample_id", "size"), P=("P", "median"),
        theta_full=("theta_full", "median"),
        theta_chunk=("theta_chunk", "median"),
        coh=("coh", "median"), prof_drift=("prof_drift", "median"),
        scatter=("scatter", "median")).round(3).to_string())
    print(f"\n{time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
