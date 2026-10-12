"""Invariants for the ground-truth dip experiment.

The dip benchmark is what decides whether a cleaning stage may ship, so its
two halves both need holding down: the injected eclipse must really have the
depth, duration and shape it claims, and the metrics must report damage the
way a downstream fitter would experience it rather than the way the surviving
cadences would flatter it.

Run: python final_pipeline/tests/test_dip.py
"""
import os, sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "final_pipeline", "bench"))
import eclipse_model as EM                                          # noqa: E402
import dip_recovery as DR                                           # noqa: E402

CAD = 2.0 / 1440.0


# ── the generator ───────────────────────────────────────────────────────────
def t_geometry_delivers_what_was_asked():
    """Requested depth and duty must come back out of the generated profile."""
    worst_d = worst_u = 0.0
    for duty in (0.004, 0.02, 0.10):
        for depth in (0.01, 0.1, 0.5):
            ec = EM.make(duty=duty, depth=depth, graze=0.3)
            worst_d = max(worst_d, abs(ec.depth - depth) / depth)
            # Duty is remeasured from the profile, not echoed from the request.
            span = float(np.mean((ec.delta > 1e-9) & (
                np.minimum(ec.phase, 1 - ec.phase) < 0.25)))
            worst_u = max(worst_u, abs(span - duty) / duty)
    assert worst_d < 1e-6, worst_d
    assert worst_u < 0.02, worst_u
    return (f"depth exact to {worst_d:.1e}; duty remeasured from the profile "
            f"agrees to {100*worst_u:.2f}%")


def t_grazing_minima_lose_their_floor():
    """The shape axis must actually change the shape, not just the geometry.

    A central eclipse spends a real fraction of its duration near full depth; a
    grazing one is a V with a single deepest instant.  If this collapses, the
    benchmark is testing one shape under four names.
    """
    floors = []
    for g in (0.0, 0.3, 0.6, 0.85):
        ec = EM.make(duty=0.02, depth=0.02, graze=g)
        pri = (np.minimum(ec.phase, 1 - ec.phase) < 0.25) & (ec.delta > 1e-9)
        floors.append(float(np.mean(ec.delta[pri] > 0.9 * ec.depth)))
    assert all(np.diff(floors) < 0), floors
    return ("fraction of the eclipse spent within 10% of full depth: "
            + " -> ".join(f"{f:.3f}" for f in floors) + " as graze goes 0 -> 0.85")


def t_impossible_geometry_is_refused_not_faked():
    """A 1-mag grazing eclipse does not exist and must raise, not return a dip
    of whatever depth happened to be reachable."""
    try:
        EM.make(duty=0.02, depth=1.0, graze=0.9)
    except EM.Unreachable as exc:
        ok = EM.make(duty=0.02, depth=1.0, graze=0.0)
        assert abs(ok.depth - 1.0) < 1e-6
        return f"refused as expected ({str(exc).split('(')[0].strip()}); reachable at graze=0"
    raise AssertionError("a 1-mag grazing eclipse was generated")


def t_third_light_moves_depth_without_touching_shape():
    """Depth is set by dilution, so at fixed geometry the normalised profile
    must be identical across depths -- otherwise the depth axis is secretly a
    shape axis and the grid confounds the two."""
    a = EM.make(duty=0.02, depth=0.30, graze=0.3, k=0.5)
    b = EM.make(duty=0.02, depth=0.03, graze=0.3, k=0.5)
    fa, fb = 1 - 10 ** (-a.delta / 2.5), 1 - 10 ** (-b.delta / 2.5)
    worst = float(np.max(np.abs(fa / fa.max() - fb / fb.max())))
    assert worst < 1e-9, worst
    return (f"same k, depths {a.depth:.2f} and {b.depth:.2f} mag: normalised "
            f"flux profiles agree to {worst:.1e}")


def t_eccentricity_displaces_the_secondary():
    circ = EM.make(duty=0.02, depth=0.1, graze=0.3, e=0.0)
    ecc = EM.make(duty=0.02, depth=0.1, graze=0.3, e=0.4, w=0.6)
    assert abs(circ.phase2 - 0.5) < 2e-3, circ.phase2
    assert abs(ecc.phase2 - 0.5) > 0.02, ecc.phase2
    return (f"secondary at phase {circ.phase2:.4f} when e=0 and "
            f"{ecc.phase2:.4f} when e=0.4")


def t_sampling_is_periodic_and_gap_safe():
    ec = EM.make(duty=0.01, depth=0.2, graze=0.3)
    P = 2.5
    t = np.array([0.3, 0.3 + P, 0.3 + 7 * P, 0.9997 * P, 1e-9])
    d = EM.sample_at(ec, t, P)
    assert np.allclose(d[:3], d[0], atol=1e-12), d[:3]
    assert abs(d[3] - d[4]) < 0.02 * ec.depth, (d[3], d[4])
    return "identical across cycles; continuous across the phase wrap"


# ── the metrics ─────────────────────────────────────────────────────────────
def _synth_bands(duty=0.02, depth=0.2, n=20000, P=2.5):
    ec = EM.make(duty=duty, depth=depth, graze=0.3)
    t = np.arange(n) * CAD
    delta = EM.sample_at(ec, t, P, t[0] + 0.25 * P)
    phase = ((t - t[0] - 0.25 * P) / P) % 1.0
    return ec, t, delta, phase, DR._bands(delta, ec.depth, phase, ec.duty,
                                          ec.phase2, ec.duty2)


def t_bands_do_not_overlap():
    _, _, delta, _, (core, wing, sec, oos, win) = _synth_bands()
    for a, b in ((core, wing), (core, oos), (wing, oos), (core, sec)):
        assert not np.any(a & b), "bands overlap"
    assert core.sum() and wing.sum() and sec.sum() and oos.sum()
    return (f"core {core.sum()}, wall {wing.sum()}, secondary {sec.sum()}, "
            f"out-of-eclipse {oos.sum()} cadences, disjoint")


def t_emptied_window_reports_zero_depth_not_missing():
    """The property the old benchmark got wrong.

    If a clip deletes every in-eclipse cadence, a phase-binned fitter finds an
    empty bin and reports no eclipse.  The metric must say 0.0.  Reporting NaN
    would silently drop exactly the cells where the damage is total, and the
    surviving table would show the clip doing well.
    """
    ec, t, delta, phase, (core, wing, sec, oos, win) = _synth_bands()
    m = np.full(t.size, -11.0)
    full = DR._depth_hat(m, delta, np.ones(t.size, bool), win, oos)
    wiped = DR._depth_hat(m, delta, ~(core | wing), win, oos)
    # The window is a phase window, so its median sits a little above the very
    # bottom of a limb-darkened floor.  The truth to compare against is that
    # window's own injected displacement, not the peak depth -- which is why
    # the benchmark normalises by the uncleaned value rather than by `depth`.
    exact = float(np.median(delta[win]) - np.median(delta[oos]))
    assert abs(full - exact) < 1e-12, (full, exact)
    assert 0.90 < exact / ec.depth < 1.0, exact / ec.depth
    assert wiped == 0.0, wiped
    return (f"intact window recovers {full:.5f} mag, exactly the window's own "
            f"injected displacement ({100*exact/ec.depth:.1f}% of peak depth); "
            f"emptied window returns exactly 0.0")


def t_depth_metric_ignores_host_variability():
    """Host spot modulation landing in the eclipse window must not be counted
    as eclipse depth, or a quiet-star result would not transfer to an active
    one."""
    ec, t, delta, phase, (core, wing, sec, oos, win) = _synth_bands()
    rng = np.random.default_rng(0)
    noise = rng.normal(0, 0.002, t.size)
    flat = -11.0 + noise
    keep = np.ones(t.size, bool)
    ref = DR._depth_hat(flat, delta, keep, win, oos)
    leak = []
    for A in (0.01, 0.05, 0.20):
        rot = flat + A * np.sin(2 * np.pi * t / 3.7)
        # With no eclipse the differencing is exact, whatever the host does.
        assert DR._depth_hat(rot, np.zeros(t.size), keep, win, oos) == 0.0
        leak.append(abs(DR._depth_hat(rot, delta, keep, win, oos) - ref))
    # With an eclipse present the cancellation is no longer algebraically exact,
    # because a median over the window does not select the same cadences before
    # and after the eclipse is added.  The residual is what has to be bounded,
    # and it is bounded well below the damage the benchmark is looking for: the
    # worst host here modulates by 0.20 mag, as much as the injected eclipse.
    assert max(leak) / ec.depth < 0.03, [x / ec.depth for x in leak]
    return ("host with no eclipse cancels exactly; with the eclipse present a "
            f"0.01/0.05/0.20 mag rotator leaks "
            + "/".join(f"{100*x/ec.depth:.2f}" for x in leak)
            + "% of the injected depth")


def t_flux_and_magnitude_injection_stay_consistent():
    """PACE-T's forced-conviction test compares flux against magnitude.  If the
    injection moved only the magnitude, every in-eclipse cadence would be
    internally inconsistent and would be convicted for a reason that exists
    only in the benchmark."""
    ec, t, delta, _, _ = _synth_bands()
    flux = np.full(t.size, 1.2e4)
    f_inj = flux * 10.0 ** (-delta / 2.5)
    recovered = -2.5 * np.log10(f_inj / flux)
    assert np.allclose(recovered, delta, atol=1e-12)
    return f"flux and magnitude agree to {np.max(np.abs(recovered-delta)):.1e} mag"


def t_the_status_quo_clip_really_does_eat_the_floor():
    """The claim the whole document rests on, as an executable assertion.

    A 2%-duty, 0.2 mag eclipse on a quiet star is an ordinary detached binary,
    well inside the real population.  The iterative 5-sigma-MAD clip must be
    shown to delete its floor entirely, and PACE-T to keep it.
    """
    from final_pipeline.hygiene_switch import _mad_clip_v1
    from final_pipeline.pace_tess import pace_tess
    ec, t, delta, phase, (core, wing, sec, oos, win) = _synth_bands()
    rng = np.random.default_rng(1)
    m = -11.0 + delta + rng.normal(0, 0.003, t.size)
    e = np.full(t.size, 0.003)
    v1 = _mad_clip_v1(m)
    v2 = np.asarray(pace_tess(t, m, e, periods=[2.5]), bool)
    r1, r2 = float(v1[core].mean()), float(v2[core].mean())
    assert r1 < 0.05, r1
    assert r2 > 0.95, r2
    return (f"eclipse floor retained: 5-sigma MAD x3 keeps {100*r1:.1f}%, "
            f"PACE-T keeps {100*r2:.1f}%")


if __name__ == "__main__":
    fails = 0
    for name, fn in sorted(globals().items()):
        if not name.startswith("t_"):
            continue
        try:
            print(f"PASS  {name[2:]:44s}  {fn()}")
        except AssertionError as exc:
            fails += 1
            print(f"FAIL  {name[2:]:44s}  {exc}")
    print("\nall passed" if not fails else f"\n{fails} FAILED")
    sys.exit(1 if fails else 0)
