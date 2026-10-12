"""Does `char.outlier_frac` count instrumental glitches, or the star?

Step 7 measures the rate of cadences that jump from a 7-point local median by
more than 5 MAD, and S5 injects that rate into every synthetic curve of the
class.  A 7-cadence window is 14 minutes.  If the star moves appreciably in 14
minutes -- a 0.056 d HADS covers 17% of a cycle, an RRab's rise covers a few
percent -- the local median cannot track it, the residual carries SIGNAL rather
than noise, and its tail gets counted as glitches.  That is the same failure as
the S4 `sigma_pp` finding, in a different estimator.

The test is subtraction, not correlation: rebuild each object as a NOISE-FREE
synthetic curve from its own template, period and cadence -- zero injected
glitches by construction -- and run the same estimator on it.  Whatever rate
comes back is pure leakage.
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
from final_pipeline import bank, char                              # noqa: E402
from final_pipeline.config import OUTPUT_ROOT                      # noqa: E402
from final_pipeline.hygiene import clean as s0_clean               # noqa: E402

OUT = OUTPUT_ROOT / "outlier_provenance.parquet"
_T: dict = {}


def _init(store):
    global _T
    _T = store


def _one(sid):
    tmpl, P, A = _T[sid]
    try:
        t, m, e = s0_clean(*bank.read_raw(sid))
    except Exception:
        return None
    if t.size < 300 or not (np.isfinite(P) and P > 0):
        return None

    # the object's own template, evaluated band-limited at its own cadences:
    # the same star, the same sampling, and no glitches at all
    ph = np.mod(t - t[0], P) / P
    c = np.fft.rfft(np.asarray(tmpl, float)) / tmpl.size
    j = np.arange(c.size)
    w = np.where((j == 0) | ((tmpl.size % 2 == 0) & (j == tmpl.size // 2)),
                 1.0, 2.0)
    ang = 2.0 * np.pi * np.outer(ph, j)
    clean_curve = (np.cos(ang) @ (w * c.real)) - (np.sin(ang) @ (w * c.imag))

    return {"sample_id": sid, "P": float(P), "n": int(t.size),
            "cad": float(np.median(np.diff(t))),
            "cycles_per_win": float(7.0 * np.median(np.diff(t)) / P),
            "of_real": char.outlier_frac(t, m),
            "of_signal_only": char.outlier_frac(t, clean_curve)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=250)
    ap.add_argument("--n-jobs", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    t0 = time.time()

    s1 = pd.read_parquet(OUTPUT_ROOT / "s1_refine.parquet")
    amp = s1.set_index("sample_id").amplitude
    with h5py.File(OUTPUT_ROOT / "templates.h5", "r") as th:
        tsid = th["sample_id"].asstr()[:]
        tqc = th["qc_pass"][:]
        tP = th["P_refined"][:]
        pos = {s_: i for i, s_ in enumerate(tsid)}
        have = set(tsid[tqc])
        ids, keep = [], {}
        for c, g in s1.groupby("cls"):
            v = np.sort([s_ for s_ in g.sample_id.values if s_ in have])
            if not len(v):
                continue
            rng = np.random.default_rng([a.seed, zlib.crc32(c.encode())])
            for s_ in v[rng.permutation(len(v))[: a.per_class]]:
                i = pos[s_]
                ids.append(s_)
                keep[s_] = (th["template_rel"][i][:], float(tP[i]),
                            float(amp.get(s_, np.nan)))
    print(f"{len(ids):,} objects", flush=True)

    rows = []
    with ProcessPoolExecutor(a.n_jobs, initializer=_init,
                             initargs=(keep,)) as ex:
        for r in ex.map(_one, ids, chunksize=2):
            if r is not None:
                rows.append(r)
    df = pd.DataFrame(rows).merge(s1[["sample_id", "cls"]], on="sample_id",
                                  how="left")
    df["leak"] = df.of_signal_only / df.of_real.replace(0.0, np.nan)
    df.to_parquet(OUT, index=False)

    pd.set_option("display.width", 240)
    ct = pd.read_parquet(OUTPUT_ROOT / "char_table.parquet").set_index("cls")
    g = df.groupby("cls").agg(
        n=("P", "size"), P=("P", "median"),
        win_cycles=("cycles_per_win", "median"),
        of_real=("of_real", "median"),
        of_signal_only=("of_signal_only", "median"),
        leak=("leak", "median"))
    g["shipped"] = ct.outlier_frac.reindex(g.index)
    print("\n=== the rate S5 injects, and how much of it is the star ===")
    print("win_cycles = the 7-cadence window as a fraction of one period\n")
    print(g.round(4).sort_values("leak", ascending=False).to_string())
    print(f"\n{time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
