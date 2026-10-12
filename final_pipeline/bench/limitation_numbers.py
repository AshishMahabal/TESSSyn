"""The two measured limitations of the paper (sec. 9), on a delivered product.

    python -m final_pipeline.bench.limitation_numbers --product synth_v5

1.  RR Lyrae ab reaches its floors through phase wander.  Product curves are
    repainted bit-exactly from their stored draws (seed, het multiplier,
    template, donor row) and the residual about the fold is summarised by its
    excess kurtosis and sd / (1.4826 MAD), at the calibrated knobs and with the
    wander switched off, against real RR Lyrae ab folded at P_refined.

2.  The spotted classes have no finite signal coherence time.  The rms change
    of the 20-bin phase profile between consecutive three-cycle chunks, in
    units of the amplitude, on stored product curves against real ones.

Writes outputs/limitation_numbers_<product>.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy.stats import kurtosis

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from final_pipeline import calibrate as C, paint as PA, templates as TM  # noqa: E402
from final_pipeline.config import OUTPUT_ROOT as O                       # noqa: E402
from final_pipeline.stages import s5_resynth as R                        # noqa: E402
from final_pipeline.stages.s3_templates import fold_one                  # noqa: E402

N_RRAB, N_RRAB_REAL = 400, 276
N_COH = 200
COH_CLS = ("ROT", "YSO", "GCAS")


def resid_stats(t, m, P):
    ph = np.mod(t, P) / P
    c, med, _ = TM.bin_curve(ph, m, TM.sigma_bins(m.size))
    r = m - TM.circ_interp(med, c, ph)
    return kurtosis(r), np.std(r) / (1.4826 * np.median(np.abs(r - np.median(r))))


NB_MOD, NCYC_MOD = 20, 5


def modulation(t, m, P, nb=NB_MOD, ncyc=NCYC_MOD):
    """Within-window amplitude and phase modulation, as Blazhko would show it.

    A Blazhko cycle (tens to hundreds of days) is longer than a donor window
    (median 25 d), so its PERIOD is not identifiable here.  Its signature is:
    fold on P, take a `nb`-bin median template, and in consecutive `ncyc`-cycle
    chunks fit a scale a and a phase shift d against that template.  At
    P ~ 0.5 d a window holds ~45 cycles, so rms(a) and rms(d) are well measured
    even though the cycle driving them is not.  Returns (rms a / median a,
    rms d in cycles), or None if the curve gives fewer than three usable chunks.
    """
    t = np.asarray(t, float) - t[0]
    grid = np.arange(nb) / nb

    def prof(ph, y):
        b = np.minimum((ph * nb).astype(int), nb - 1)
        return np.array([np.median(y[b == i]) if (b == i).sum() >= 3 else np.nan
                         for i in range(nb)])

    tem = prof(np.mod(t, P) / P, m)
    if np.isnan(tem).sum() > 2:
        return None
    tem = tem - np.nanmedian(tem)
    if np.nanmax(tem) - np.nanmin(tem) <= 0:
        return None
    tf = np.nan_to_num(tem, nan=0.0)
    k = np.floor(t / (ncyc * P)).astype(int)
    A, D = [], []
    for c in range(k.max() + 1):
        s = k == c
        if s.sum() < 4 * nb:
            continue
        pc = prof(np.mod(t[s], P) / P, m[s])
        if np.isnan(pc).sum() > 2:
            continue
        pc = pc - np.nanmedian(pc)
        g = np.isfinite(pc)
        if g.sum() < nb // 2:
            continue
        best = None
        for sh in np.arange(-0.25, 0.2501, 0.002):
            ref = np.interp(np.mod(grid - sh, 1.0), grid, tf, period=1.0)
            a = np.dot(pc[g], ref[g]) / np.dot(ref[g], ref[g])
            r = np.sum((pc[g] - a * ref[g]) ** 2)
            if best is None or r < best[0]:
                best = (r, a, sh)
        if best is not None and best[1] > 0:
            A.append(best[1])
            D.append(best[2])
    if len(A) < 3:
        return None
    A, D = np.array(A), np.array(D)
    return np.std(A / np.median(A)), np.std(D - np.median(D))


def mod_summary(v):
    v = np.array([x for x in v if x is not None])
    return {"amp_med": float(np.median(v[:, 0])),
            "amp_p90": float(np.percentile(v[:, 0], 90)),
            "pha_med": float(np.median(v[:, 1])),
            "pha_p90": float(np.percentile(v[:, 1], 90)),
            "n": int(len(v))}


def chunk_drift(t, m, P, A, nb=20):
    k = np.floor((t - t[0]) / (3 * P)).astype(int)
    prof = []
    for c in range(k.max() + 1):
        s = k == c
        if s.sum() < 5 * nb:
            prof.append(None)
            continue
        ph = np.mod(t[s], P) / P
        b = np.minimum((ph * nb).astype(int), nb - 1)
        med = np.array([np.median(m[s][b == i]) if (b == i).sum() >= 3 else np.nan
                        for i in range(nb)])
        prof.append(med - np.nanmedian(med))
    d = [np.sqrt(np.nanmean((a - b) ** 2)) for a, b in zip(prof[:-1], prof[1:])
         if a is not None and b is not None]
    return np.median(d) / A if d else np.nan


def rrab(product, ct):
    d = pd.read_parquet(O / f"{product}_summary.parquet")
    d["cls"] = d.cls.astype(str)
    row = ct.loc["RRab"]
    sel = d[d.cls == "RRab"].sample(N_RRAB, random_state=0)
    out = {"calibrated": [], "drift_off": []}
    mod = {"calibrated": [], "drift_off": []}
    with h5py.File(O / "templates.h5") as tf, h5py.File(O / "donors.h5") as df:
        shape, m0 = tf["shape"], tf["m0"]
        grid = tf["phase_grid"][:].astype(float)
        off = df["offsets"][:]
        for _, x in sel.iterrows():
            dr = int(x.donor_sample_row)
            a, b = int(off[dr]), int(off[dr + 1])
            t = df["time_offset"][a:b].astype(float)
            e = df["magerr"][a:b].astype(float)
            t = t - t[0]
            sx = float(np.nan_to_num(df["sigma_excess"][dr]))
            ti, u = int(x.template_index), float(x.het_mult)
            for lab, ds in (("calibrated", 1.0), ("drift_off", 0.0)):
                rng = np.random.default_rng(R.SEED * R.WORKER_STRIDE + int(x.job))
                kn = C.knobs_for(x.route, row.drift_amp * u, row.red_frac * u,
                                 row.phase_drift * u * ds, x.asym_s,
                                 bool(row.two_freq), x.outlier_frac,
                                 beat=row.beat_scale, red_tau_frac=row.red_tau_frac,
                                 amod_kind=C.amod_kind_for("RRab"))
                m = PA.paint(rng, shape[ti], grid, x.P, x.amplitude,
                             float(m0[ti]), t, e, sx, x.route, kn)
                out[lab].append(resid_stats(t, m, x.P))
                mod[lab].append(modulation(t, m, float(x.P)))
    s1 = pd.read_parquet(O / "s1_refine.parquet")
    rr = s1[(s1.cls == "RRab") & s1.foldable & (s1.P_refined > 0)]
    rr = rr.sample(min(N_RRAB_REAL, len(rr)), random_state=0)
    real, mod_real = [], []
    for _, x in rr.iterrows():
        g = fold_one(x.sample_id, float(x.P_refined))
        if g is not None:
            real.append(resid_stats(g[0], g[1], float(x.P_refined)))
            mod_real.append(modulation(g[0], g[1], float(x.P_refined)))
    res = {"n_real": len(real), "n_syn": N_RRAB}
    for lab, v in [("real", real)] + list(out.items()):
        v = np.array(v)
        res[lab] = {"kurt": float(np.median(v[:, 0])), "sdmad": float(np.median(v[:, 1]))}
    res["modulation"] = {lab: mod_summary(v) for lab, v
                         in [("real", mod_real)] + list(mod.items())}
    res["knobs"] = {k: float(row[k]) for k in ("drift_amp", "red_frac", "phase_drift")}
    return res


def coherence(product):
    d = pd.read_parquet(O / f"{product}_summary.parquet")
    d["cls"] = d.cls.astype(str)
    s1 = pd.read_parquet(O / "s1_refine.parquet")
    res = {}
    with h5py.File(O / "donors.h5") as df, h5py.File(O / f"{product}.h5") as sf:
        off, so = df["offsets"][:], sf["offsets"][:]
        for c in COH_CLS:
            syn = []
            for r in np.random.default_rng(0).choice(np.flatnonzero(d.cls.values == c),
                                                     N_COH, replace=False):
                x = d.iloc[r]
                dr = int(x.donor_sample_row)
                t = df["time_offset"][int(off[dr]):int(off[dr + 1])].astype(float)
                syn.append(chunk_drift(t, sf["mag"][so[r]:so[r + 1]].astype(float),
                                       x.P, x.amplitude))
            rs = s1[(s1.cls == c) & s1.foldable & (s1.P_refined > 0) & (s1.amplitude > 0)]
            rs = rs.sample(min(N_COH, len(rs)), random_state=0)
            real = []
            for _, x in rs.iterrows():
                g = fold_one(x.sample_id, float(x.P_refined))
                if g is not None:
                    real.append(chunk_drift(g[0], g[1], float(x.P_refined),
                                            float(x.amplitude)))
            res[c] = {"syn": float(np.nanmedian(syn)), "real": float(np.nanmedian(real))}
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--product", default="synth_v5")
    ap.add_argument("--char", default="char_table.parquet",
                    help="char table holding the product's knobs")
    a = ap.parse_args(argv)
    ct = pd.read_parquet(O / a.char).set_index("cls")
    res = {"product": a.product, "rrab": rrab(a.product, ct),
           "coherence": coherence(a.product)}
    p = O / f"limitation_numbers_{a.product}.json"
    p.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=1))
    print("->", p)


if __name__ == "__main__":
    main()
