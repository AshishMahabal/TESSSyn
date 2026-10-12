"""Invariants for hygiene steps 4-6.

Run: python final_pipeline/tests/test_hygiene_steps.py
"""
import os, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from final_pipeline.config import MIN_POINTS                      # noqa: E402
from final_pipeline.hygiene import clean as s0_clean              # noqa: E402
from final_pipeline.hygiene import enough_points, reduce_time     # noqa: E402
from final_pipeline.hygiene_switch import clean_lc, prepare_lc    # noqa: E402

BTJD0, CAD = 2334.19396511, 2.0 / 1440.0


def _curve(n=8000):
    t = BTJD0 + np.arange(n) * CAD
    rng = np.random.default_rng(0)
    return t, -11.24 + rng.normal(0, 0.01, n), np.full(n, 0.01)


def t_origin_is_exactly_zero():
    t, _, _ = _curve()
    tr, t1 = reduce_time(t)
    assert tr[0] == 0.0 and t1 == t[0] and tr.dtype == np.float64
    return f"t'[0] == 0.0 exactly, t1 = {t1:.8f} recoverable, float64"


def t_matches_reference_expression():
    """Step 4 is `t - t[0]`; this must be that expression, not an approximation."""
    t, _, _ = _curve()
    tr, _ = reduce_time(t)
    assert np.array_equal(tr, t - t[0])
    return "bit-identical to `t - t[0]` on 8,000 cadences"


def t_float64_is_load_bearing():
    """The spec says 'still in float64'. Show what float32 would cost: BTJD is
    ~2e3 d with a 1.4e-3 d cadence, so the reduction is the one operation that
    makes the time axis representable at all."""
    t, _, _ = _curve()
    err32 = float(np.max(np.abs(t.astype(np.float32).astype(np.float64) - t)))
    tr, t1 = reduce_time(t)
    err_roundtrip = float(np.max(np.abs((tr + t1) - t)))
    assert err_roundtrip == 0.0
    assert err32 > 0.05 * CAD
    return (f"float32 on absolute BTJD errs by {err32:.2e} d = {err32/CAD:.2f} "
            f"cadences; float64 round-trip error is exactly 0")


def t_gate_boundary():
    assert enough_points(MIN_POINTS) and not enough_points(MIN_POINTS - 1)
    assert enough_points(0, min_points=0)
    return f"fold gate is n >= {MIN_POINTS}, boundary inclusive"


def t_gate_flows_through_prepare():
    t, m, e = _curve(n=49)
    p = prepare_lc(t, m, e, version_="none")
    assert p.n_points == 49 and not p.folded
    t, m, e = _curve(n=50)
    p = prepare_lc(t, m, e, version_="none")
    assert p.n_points == 50 and p.folded
    return "prepare_lc reports folded=False at n=49, True at n=50"


def t_no_absolute_time_window():
    """Step 6. The ZTF pipeline cuts on HJD_MIN/HJD_MAX; TESS must not, or a
    sector at an unexpected epoch would vanish silently."""
    t, m, e = _curve(n=2000)
    for shift in (-2000.0, 0.0, 5.0e4):
        p = prepare_lc(t + shift, m, e, version_="none")
        assert p.n_points == 2000, f"epoch {shift} lost points"
        assert np.allclose(p.t, t - t[0])
    return "2,000 cadences survive at BTJD 334, 2334 and 52334 alike"


def t_no_magnitude_window():
    """Step 6. TESS magnitudes here are instrumental (-2.5 log10 flux, so
    mag_mean ~ -11) and the ZTF MAG_MIN=8 / MAG_MAX=23 window would delete the
    entire cohort."""
    t, m, e = _curve(n=2000)
    for zp in (-11.24, 0.0, 15.0, 40.0):
        p = prepare_lc(t, m - m.mean() + zp, e, version_="none")
        assert p.n_points == 2000, f"zero-point {zp} lost points"
    return "2,000 cadences survive at zero-points -11.24, 0, 15 and 40"


def t_order_of_operations():
    """Step 4 must run AFTER step 3, so the origin is the first *remaining*
    epoch.  Plant a convictable outlier on the first cadence and check the
    origin moves to the second."""
    t, m, e = _curve(n=4000)
    e[0] = 0.9                      # step 1 rejects sigma >= 0.5
    p = prepare_lc(t, m, e, version_="none")
    assert p.t1 == t[1] and p.n_points == 3999
    return "origin follows the surviving curve, not the raw array"


def t_reject_manifest_round_trips():
    """`hygiene_rejects.parquet` stores positions in the step-1/2-cleaned array.
    Deleting exactly those positions must reproduce the curve `prepare_lc`
    returned — otherwise the manifest is not a faithful record of the decision
    and downstream stages would silently diverge from this one."""
    for version in ("v1", "v2", "none"):
        t, m, e = _curve(n=6000)
        rng = np.random.default_rng(4)
        m = m + 0.4 * np.sin(2 * np.pi * (t - t[0]) / 1.7)
        m[rng.choice(6000, 25, replace=False)] += rng.uniform(0.3, 1.0, 25)
        tc, mc, ec = s0_clean(t, m, e)
        tk, mk, ek, det = clean_lc(t, m, e, periods=[1.7], version_=version,
                                   return_detail=True)
        keep = np.ones(tc.size, bool)
        keep[det["reject_index"]] = False
        assert np.array_equal(tc[keep], tk), version
        assert np.array_equal(mc[keep], mk) and np.array_equal(ec[keep], ek), version
        assert det["n_convict"] == int(det["reject_index"].size), version
    return "manifest reproduces the returned curve for v1, v2 and none"


if __name__ == "__main__":
    fails = 0
    for name, fn in sorted(globals().items()):
        if not name.startswith("t_"):
            continue
        try:
            print(f"PASS  {name[2:]:28s}  {fn()}")
        except AssertionError as exc:
            fails += 1
            print(f"FAIL  {name[2:]:28s}  {exc}")
    print("\nall passed" if not fails else f"\n{fails} FAILED")
    sys.exit(1 if fails else 0)
