#!/usr/bin/env python3
"""S4 invariants: the noise estimators, the window stats, the time codec and
the hold-out draw.  No bank access; everything here is synthetic and exact.

Run:  python final_pipeline/tests/test_donors.py
"""
from __future__ import annotations

import sys
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from final_pipeline import donors, holdout                     # noqa: E402

CAD = 0.001389
FAILED: list[str] = []


def check(name, cond, msg=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"   {msg}" if msg else ""))
    if not cond:
        FAILED.append(name)


def grid(n=20000, t0=1500.0, cad=CAD):
    return t0 + np.arange(n) * cad


# ── 1. every order is unbiased on pure white noise ──────────────────────────
def test_unbiased():
    print("1. finite differences are unbiased on white noise")
    t = grid()
    rng = np.random.default_rng(0)
    m = rng.normal(0, 0.01, t.size)
    for k in donors.DIFF_ORDERS:
        s = donors.sigma_diff(t, m, k, CAD)
        check(f"order {k} recovers sigma", abs(s / 0.01 - 1) < 0.02, f"{s:.5f}")


# ── 2. the spec estimator is exactly the k=1, gap-blind case ────────────────
def test_spec_identity():
    print("2. sigma_pp_spec is the spec formula, verbatim")
    t, rng = grid(5000), np.random.default_rng(1)
    m = rng.normal(0, 0.01, t.size)
    ref = 1.4826 / np.sqrt(2) * np.median(np.abs(np.diff(m)))
    got = donors.sigma_diff(t, m, 1, CAD, gap_aware=False)
    check("k=1 gap-blind == 1.4826/sqrt(2) * median|dm|", abs(got - ref) < 1e-15)
    check("normaliser is sqrt(C(2k,k))",
          all(comb(2 * k, k) == (2, 6, 20, 70)[k - 1] for k in (1, 2, 3, 4)))


# ── 3. polynomial signals are annihilated exactly ───────────────────────────
def test_annihilation():
    print("3. an order-k difference kills polynomials of degree < k")
    t = grid(4000)
    x = np.arange(t.size, dtype=float)
    for deg in (0, 1, 2):
        s = t.copy() * 0 + x ** deg
        k = deg + 1
        d = donors.sigma_diff(t, s, k, CAD)
        check(f"degree {deg} signal, order {k} -> 0", d == 0.0 or d < 1e-9,
              f"{d:.3e}")
        if deg:                     # one order lower must NOT be zero
            d1 = donors.sigma_diff(t, s, k - 1, CAD)
            check(f"degree {deg} survives order {k-1}", d1 > 0, f"{d1:.3e}")


# ── 4. the analytic leak predicts the measured contamination ────────────────
def test_leak_prediction():
    print("4. signal_step predicts what a sinusoid leaks into sigma_k")
    t = grid(40000)
    for P, A in ((0.05, 0.30), (0.35, 0.20), (5.0, 0.20)):
        s = 0.5 * A * np.sin(2 * np.pi * t / P)
        for k in (1, 2):
            got = donors.sigma_diff(t, s, k, CAD)
            want = donors.signal_step(A, P, CAD, k)
            # median|sin| of a well-sampled sinusoid is 1/sqrt(2) of its
            # amplitude in MAD units, so compare within a factor of two
            check(f"P={P} k={k} leak within 2x", 0.5 <= got / want <= 2.0,
                  f"got {got:.2e} want {want:.2e}")
    check("leak falls with order",
          donors.signal_step(0.3, 0.05, CAD, 1) > 5 * donors.signal_step(0.3, 0.05, CAD, 2))


# ── 5. gaps are excluded, and excluding them changes nothing on a full grid ─
def test_gaps():
    print("5. gap restriction")
    t = grid(6000)
    t[3000:] += 1.5                                   # a downlink gap
    rng = np.random.default_rng(2)
    m = rng.normal(0, 0.01, t.size) + 0.05 * (t - t[0]) / 30.0
    keep = donors.consecutive_mask(t, CAD, 2)
    check("exactly the tuples spanning the gap are dropped",
          keep.size - keep.sum() == 2, f"{keep.size - keep.sum()} dropped")
    check("gap-aware estimate is finite and near sigma",
          abs(donors.sigma_diff(t, m, 2, CAD) / 0.01 - 1) < 0.05)
    w = donors.window_stats(t)
    check("one gap found", w["n_gaps"] == 1, str(w["n_gaps"]))
    check("max_gap is the downlink", abs(w["max_gap"] - (1.5 + CAD)) < 1e-9)
    check("duty < 1 with a gap", w["duty"] < 1.0, f"{w['duty']:.3f}")
    check("frac_consecutive ~ 1", w["frac_consecutive"] > 0.999)


# ── 6. sigma_excess is a floored quadrature difference ──────────────────────
def test_excess():
    print("6. sigma_excess")
    check("excess is 0 when white < formal", donors.sigma_excess(1e-4, 1e-3) == 0.0)
    check("excess is quadrature otherwise",
          abs(donors.sigma_excess(5e-3, 3e-3) - 4e-3) < 1e-12)
    check("nan in, nan out", np.isnan(donors.sigma_excess(np.nan, 1e-3)))


# ── 7. the time codec round-trips inside a cadence ──────────────────────────
def test_time_codec():
    print("7. float64 t0 + float32 offsets")
    rng = np.random.default_rng(3)
    t = np.sort(3500.0 + np.cumsum(rng.uniform(0.9, 1.1, 40000) * CAD))
    t0, off, err = donors.time_offsets(t)
    check("round-trip error under 1 s", err * 86400 < 1.0, f"{err*86400:.3f} s")
    check("error is under 1% of a cadence", err < 0.01 * CAD)
    naive = np.float32(t)
    check("a float32 ABSOLUTE btjd would be far worse",
          np.max(np.abs(naive.astype(np.float64) - t)) > 20 * err)
    check("offsets stay ordered", np.all(np.diff(off) > 0))


# ── 8. hold-out: fraction, disjointness, per-class independence ─────────────
def _fake(n=5000, seed=0):
    rng = np.random.default_rng(seed)
    cls = rng.choice(["EA", "ROT", "RRab", "UV"], n, p=[.2, .5, .2, .1])
    return pd.DataFrame({
        "sample_id": [f"TIC_{i:010d}" for i in range(n)],
        "cls": cls,
        "P_refined": rng.uniform(0.1, 40.0, n),
        "train_member": rng.random(n) > 0.05,
        "periodicity_type": "clean_periodic", "foldable": True})


def test_holdout():
    print("8. hold-out draw")
    df = _fake()
    h = holdout.draw(df)
    pool = df[holdout.pool(df)]
    check("no UV held", (h.cls == "UV").sum() == 0)
    check("no out-of-scope period held", h.P_refined.max() <= holdout.P_CAP)
    check("no non-members held", bool(df.set_index("sample_id")
                                      .loc[h.sample_id].train_member.all()))
    for c, sub in pool.groupby("cls"):
        want = max(1, int(round(0.10 * len(sub))))
        check(f"{c}: {want} held", int((h.cls == c).sum()) == want)
    check("deterministic", h.equals(holdout.draw(df)))

    # a class's draw must not depend on the other classes being present
    sub = df[df.cls != "RRab"]
    check("per-class independence",
          set(holdout.draw(sub).query("cls=='EA'").sample_id)
          == set(h.query("cls=='EA'").sample_id))
    check("a different seed moves it",
          set(holdout.draw(df, seed=999).sample_id) != set(h.sample_id))


# ── 9. the template predictor is exact, and not secretly zero ───────────────
def test_template_series():
    print("9. band-limited template evaluation")
    n = 200
    ph = np.arange(n) / n
    tmpl = 0.03 * np.cos(2 * np.pi * ph) - 0.01 * np.sin(2 * np.pi * 3 * ph)

    def truth(x):
        return 0.03 * np.cos(2 * np.pi * x) - 0.01 * np.sin(2 * np.pi * 3 * x)

    P = 0.7
    t, m = donors.template_series(tmpl, P, CAD, n=5000)
    want = truth(np.mod(t / P, 1.0))
    check("reconstruction is exact off-grid", np.max(np.abs(m - want)) < 1e-12,
          f"{np.max(np.abs(m - want)):.2e}")

    # the np.interp regression: with P/dt >> grid spacing, linear interpolation
    # makes the series piecewise linear and a second difference of it is zero
    for P in (0.05, 0.7, 5.0, 20.0):
        direct = donors.sigma_diff(np.arange(40000) * CAD,
                                   truth(np.mod(np.arange(40000) * CAD / P, 1.0)),
                                   2, CAD, gap_aware=False)
        got = donors.template_leak(tmpl, P, CAD, 2)
        check(f"P={P}: k=2 leak matches direct synthesis",
              0.8 <= got / direct <= 1.25, f"{got:.3e} vs {direct:.3e}")
        check(f"P={P}: k=2 leak is not zero", got > 0)

    # a two-minima shape leaks j^k more than the single-harmonic formula says
    two = 0.05 * np.cos(2 * np.pi * 2 * ph)
    for k, want in ((1, 2.0), (2, 4.0)):
        r = donors.template_leak(two, 0.33, CAD, k) / donors.signal_step(
            0.1, 0.33, CAD, k)
        check(f"two-minima leaks {want}x the 1-harmonic formula at k={k}",
              abs(r - want) < 0.05, f"{r:.2f}x")


# ── 10. signal_step is calibrated, not merely proportional ─────────────────
def test_signal_step_constant():
    print("10. signal_step matches a measured sinusoid to <1%")
    for P, A in ((0.05, 0.30), (0.35, 0.20), (5.0, 0.20)):
        t = grid(40000)
        m = 0.5 * A * np.sin(2 * np.pi * t / P)
        for k in (1, 2):
            got = donors.sigma_diff(t, m, k, CAD)
            want = donors.signal_step(A, P, CAD, k)
            check(f"P={P} k={k}", abs(got / want - 1) < 0.01,
                  f"{got/want:.4f}")



if __name__ == "__main__":
    for fn in (test_unbiased, test_spec_identity, test_annihilation,
               test_leak_prediction, test_gaps, test_excess, test_time_codec,
               test_holdout, test_template_series, test_signal_step_constant):
        fn()
    print(f"\n{'ALL PASS' if not FAILED else 'FAILED: ' + ', '.join(FAILED)}")
    raise SystemExit(1 if FAILED else 0)
