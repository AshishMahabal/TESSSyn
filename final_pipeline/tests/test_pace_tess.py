"""Unit tests for PACE-T.  Run: python final_pipeline/tests/test_pace_tess.py

These are the invariants, not the benchmark: the benchmark lives in
`final_pipeline/bench/` and needs the bank.  Everything here is self-contained
except the v1-parity check, which imports the live frozen reference so that it
fails if that reference ever changes.
"""
import os, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from final_pipeline import pace_tess as PT              # noqa: E402
from final_pipeline.hygiene_switch import clean_lc      # noqa: E402

CAD = 2.0 / 1440.0        # TESS 2-min cadence, in days


def _eclipser(n=18000, P=2.3, depth=0.30, duty=0.04, noise=0.002, seed=0):
    """A detached eclipser: flat out of eclipse, a narrow deep V in phase."""
    rng = np.random.default_rng(seed)
    t = np.arange(n) * CAD
    ph = (t / P) % 1.0
    d = np.abs(((ph - 0.25 + 0.5) % 1.0) - 0.5)
    m = 12.0 + depth * np.clip(1.0 - d / duty, 0, None)
    return t, m + rng.normal(0, noise, n), np.full(n, noise)


def t_eclipse_survives():
    t, m, e = _eclipser()
    in_ecl = m > np.median(m) + 0.05
    keep = PT.pace_tess(t, m, e, periods=[2.3])
    ret = keep[in_ecl].mean()
    assert ret > 0.99, f"eclipse retention {ret:.4f}"
    return f"eclipse retention {100*ret:.2f}% of {in_ecl.sum()} in-eclipse cadences"


def t_cosmic_rays_die():
    t, m, e = _eclipser()
    rng = np.random.default_rng(7)
    idx = rng.choice(t.size, 40, replace=False)
    m2 = m.copy(); m2[idx] += rng.uniform(8, 20, 40) * 0.002 * rng.choice([-1, 1], 40)
    keep = PT.pace_tess(t, m2, e, periods=[2.3])
    rec = (~keep[idx]).mean()
    assert rec > 0.8, f"cosmic-ray recall {rec:.3f}"
    in_ecl = m > np.median(m) + 0.05
    in_ecl[idx] = False
    assert keep[in_ecl].mean() > 0.99
    return f"cosmic-ray recall {100*rec:.1f}%, eclipse untouched"


def t_wrong_period_is_gated():
    """A nonsense period must fall through to the conservative tier, not fold
    the eclipse into noise and clip it."""
    t, m, e = _eclipser()
    keep, det = PT.pace_tess(t, m, e, periods=[0.7137], return_detail=True)
    in_ecl = m > np.median(m) + 0.05
    assert not det["used_phase"], f"gate let gain={det['gain']:.3f} through"
    assert keep[in_ecl].mean() > 0.95, keep[in_ecl].mean()
    return f"gain {det['gain']:.3f} < min_gain, tier 2, eclipse kept " \
           f"{100*keep[in_ecl].mean():.2f}%"


def t_level_shift_null():
    """The Chen-Liu test must not fire on a smooth curve plus white noise.
    Its z is length-dependent and at TESS n the null max-z reaches ~8.6."""
    out = []
    for seed in range(4):
        rng = np.random.default_rng(seed)
        t = np.sort(rng.uniform(0, 27, 20000))
        m = 0.05 * np.sin(2 * np.pi * t / 2.3) + rng.normal(0, 0.003, t.size)
        fit, _ = PT.time_model(t, m)
        out.append(int(PT.level_shift_mask(m - fit, t).sum()))
    assert max(out) == 0, out
    return f"0 false level shifts in 4 x 20,000 cadences"


def t_monotone_in_k():
    """Raising the nomination threshold may only remove points from the
    convicted set — a sanity check that nothing downstream of `nom` inverts."""
    t, m, e = _eclipser(seed=3)
    rng = np.random.default_rng(11)
    m = m + rng.normal(0, 0.0005, m.size)
    prev = None
    for k in (3.5, 4.5, 6.0, 8.0):
        drop = ~PT.pace_tess(t, m, e, periods=[2.3], k_nom=k)
        if prev is not None:
            assert (drop & ~prev).sum() == 0, f"k={k} convicted a point k-1 kept"
        prev = drop
    return "convicted set shrinks monotonically in k_nom"


def t_deterministic():
    t, m, e = _eclipser(seed=5)
    a = PT.pace_tess(t, m, e, periods=[2.3])
    b = PT.pace_tess(t, m, e, periods=[2.3])
    assert np.array_equal(a, b)
    return "identical masks on repeat calls"


def t_v1_parity():
    """`TESS_HYGIENE=v1` must reproduce the frozen reference bit for bit."""
    if os.environ.get("TESS_REPRO_CODE"):            # frozen reference tree
        sys.path.insert(0, os.environ["TESS_REPRO_CODE"])
    try:
        from tess_repro.datasets.period_refine import clean_lc_tess
    except ImportError:
        return "skipped: set TESS_REPRO_CODE to the frozen reference tree"
    rng = np.random.default_rng(2)
    n = 0
    for seed in range(20):
        r = np.random.default_rng(seed)
        t, m, e = _eclipser(n=3000, seed=seed)
        m[r.choice(3000, 30, replace=False)] += r.normal(0, 0.5, 30)
        e[r.choice(3000, 10, replace=False)] = np.nan
        a = clean_lc(t, m, e, version_="v1")
        b = clean_lc_tess(t, m, e)
        assert all(x.dtype == y.dtype and np.array_equal(x, y) for x, y in zip(a, b))
        n += a[0].size
    return f"bit-identical to clean_lc_tess on 20 curves ({n} cadences)"


def t_no_period_tier_is_conservative():
    t, m, e = _eclipser()
    in_ecl = m > np.median(m) + 0.05
    keep = PT.pace_tess(t, m, e, periods=None)
    assert keep[in_ecl].mean() > 0.99
    return f"tier 2 keeps {100*keep[in_ecl].mean():.2f}% of the eclipse, " \
           f"deletes {100*(~keep).mean():.4f}% overall"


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
