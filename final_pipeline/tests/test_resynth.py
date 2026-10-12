"""Invariants for S5 resynthesis.

The output of this stage IS the training set, so an error here is not a crash,
it is a model that learned the wrong thing.  The checks below are the ones whose
failure would be invisible downstream.

Run: python final_pipeline/tests/test_resynth.py
"""
import os, sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from final_pipeline import calibrate as C, char, paint as PA     # noqa: E402
from final_pipeline.stages import s5_resynth as R                # noqa: E402


def t_label_cannot_leak_through_the_template():
    """THE property the whole design rests on.

    The label is drawn from the class prior, never copied from the source
    object, so a model cannot read the period off the morphology.  If
    `draw_jobs` ever took P from the template, every downstream number would be
    optimistic and nothing would fail loudly.
    """
    row = pd.Series(dict(partial_frac=0.0, logP_p10=-1.0, logP_p50=0.0,
                         logP_p90=1.0, ap_slope=0.3, ap_intercept=-1.0,
                         ap_scatter=0.2, asym_med=0.05, outlier_frac=0.0))
    pool = np.arange(50)
    ptypes = np.array(["clean_periodic"] * 50, dtype=object)
    # template "periods" that the draw must ignore entirely
    pri = {"Z/logP": np.random.default_rng(0).normal(0, 0.4, 500),
           "Z/bw": np.array([0.2])}
    ti, routes, P, A, s, ofr, part = R.draw_jobs(
        "Z", row, pool, ptypes, pri, 4000, np.random.default_rng(1))
    # the same template index must appear at many different periods
    d = pd.DataFrame({"ti": ti, "P": P})
    spread = d.groupby("ti").P.nunique() / d.groupby("ti").P.size()
    assert spread.min() > 0.99, spread.min()
    # and P must not correlate with the template index in any way
    r = abs(np.corrcoef(ti, np.log10(P))[0, 1])
    assert r < 0.06, r
    return (f"{d.ti.nunique()} shapes reused at all-distinct periods; "
            f"|corr(template, logP)| = {r:.4f}")


def t_the_period_draw_never_piles_up_on_the_support_edge():
    """THE regression.  The spec CLIPS the KDE draw to a widened support, which
    puts every rejected draw on the boundary exactly.  Combined with reading the
    stored bandwidth as an absolute dex instead of a factor on `logP.std()`,
    that put 49.2% of RRab and 58% of RRcd on one of two period values -- half
    the label mass in two delta functions, in the column the model predicts.

    Both are fixed (`draw_logP` resamples and calls `char.sample_period`), and
    both are silent failures, so they are pinned here.
    """
    from final_pipeline.config import OUTPUT_ROOT
    import os.path as _p
    ctf = OUTPUT_ROOT / "char_table.parquet"
    if not ctf.exists():
        return "SKIP (run stages/s2_characterize.py first)"
    ct = pd.read_parquet(ctf).set_index("cls")
    pri = dict(np.load(OUTPUT_ROOT / "char_priors.npz"))
    ptypes = np.array(["clean_periodic"] * 50, dtype=object)
    worst, worst_c = 0.0, ""
    for c in ct.index:
        if c == "UV" or f"{c}/logP" not in pri:
            continue
        row = ct.loc[c]
        _, _, P, _, _, _, part = R.draw_jobs(
            c, row, np.arange(50), ptypes, pri, 20000,
            np.random.default_rng(5))
        # partial jobs deliberately draw a LONG period outside the KDE support
        # -- that is what makes the window cover under 1.5 cycles -- so the
        # support check applies to the normal route only
        y = np.log10(P[~part])
        lo = float(row.logP_p10) - R.LOGP_PAD
        hi = min(float(row.logP_p90) + R.LOGP_PAD, np.log10(R.P_MAX))
        assert (y >= lo - 1e-9).all() and (y <= hi + 1e-9).all(), c
        f = float(np.mean(np.isclose(y, lo) | np.isclose(y, hi)))
        if f > worst:
            worst, worst_c = f, c
    assert worst < 0.005, (worst_c, worst)
    return (f"worst class ({worst_c}) puts {worst:.3%} on a boundary; "
            f"the clip-and-absolute-bandwidth version put 49.2% of RRab there")


def t_partial_jobs_really_are_partial():
    """A partial route must draw a period the window cannot cover, or the label
    means something different from what the route claims."""
    row = pd.Series(dict(partial_frac=1.0, logP_p10=-1.0, logP_p50=0.0,
                         logP_p90=1.0, ap_slope=0.0, ap_intercept=-1.0,
                         ap_scatter=0.1, asym_med=0.0, outlier_frac=0.0))
    ptypes = np.array(["clean_periodic"] * 10, dtype=object)
    ti, routes, P, A, s, ofr, part = R.draw_jobs(
        "Z", row, np.arange(10), ptypes, {}, 2000, np.random.default_rng(2))
    assert part.all() and (routes == "partial").all()
    assert P.min() >= 3.0 - 1e-9, P.min()
    # a 27 d window over a >=3 d period is the boundary the spec names
    return f"all partial, P in [{P.min():.2f}, {P.max():.2f}] d (>= 3 d)"


def t_amplitude_follows_the_stored_relation():
    row = pd.Series(dict(partial_frac=0.0, logP_p10=-1.0, logP_p50=0.0,
                         logP_p90=1.0, ap_slope=-0.43, ap_intercept=-0.8,
                         ap_scatter=0.2, asym_med=0.0, outlier_frac=0.0))
    ptypes = np.array(["clean_periodic"] * 10, dtype=object)
    ti, routes, P, A, s, ofr, part = R.draw_jobs(
        "Z", row, np.arange(10), ptypes, {}, 40000, np.random.default_rng(3))
    ok = (A > 1.1e-3) & (A < 4.9)          # away from the clip
    sl = np.polyfit(np.log10(P[ok]), np.log10(A[ok]), 1)[0]
    assert abs(sl + 0.43) < 0.02, sl
    assert A.min() >= R.A_MIN and A.max() <= R.A_MAX
    return f"recovered slope {sl:+.4f} of a planted -0.43, clipped to [1e-3, 5]"


def t_glitch_rate_is_drawn_not_pinned():
    """The per-curve rate must reproduce the class MEAN while keeping the
    fraction of clean curves -- pinning every curve at the mean is the defect
    this replaced."""
    v = np.array([0.0] * 70 + [0.001] * 20 + [0.3] * 10)   # 70% clean, mean 0.0302
    got = C.outlier_draw(v, 40000, np.random.default_rng(4))
    assert abs(got.mean() - v.mean()) < 0.004, (got.mean(), v.mean())
    assert abs((got <= 0).mean() - 0.70) < 0.02, (got <= 0).mean()
    pinned = np.full(40000, v.mean())
    assert (pinned <= 0).mean() == 0.0     # the old behaviour, for contrast
    return (f"mean {got.mean():.4f} vs {v.mean():.4f}; "
            f"{(got<=0).mean():.0%} clean vs a true 70% (pinned would give 0%)")


def t_het_is_common_across_cells_but_varies_across_curves():
    """Heterogeneity must be a property of the CURVE, not of the knob setting,
    or two cells are compared on different populations and the grid search is
    reading noise."""
    # 5000, not 500: the sample median of a log-normal with sigma = 1 has a
    # standard error of ~0.056 at n = 500, so a tighter check on a smaller
    # sample tests the seed sequence's luck rather than the construction
    a = [C.het_multiplier(1.0, k) for k in range(5000)]
    b = [C.het_multiplier(1.0, k) for k in range(5000)]
    assert a == b, "not reproducible for the same curve"
    assert len(set(a)) == 5000, "collapsed across curves"
    assert abs(np.median(a) - 1.0) < 0.05, np.median(a)
    assert all(x > 0 for x in a), "a multiplier went non-positive"
    off = [C.het_multiplier(0.0, k) for k in range(50)]
    assert set(off) == {1.0}, "het=0 must be exactly the class constant"
    return (f"median {np.median(a):.3f}, all positive, "
            f"identical for the same curve index, het=0 is a no-op")


def t_eclipsers_get_the_additive_envelope():
    for c in ("EA", "EB", "EW"):
        assert C.amod_kind_for(c) == "additive", c
    for c in ("RRab", "Cepheids", "ROT", "DSCT", "GCAS", "YSO", "HADS"):
        assert C.amod_kind_for(c) == "gain", c
    assert set(PA.AMOD_KINDS) == {"gain", "additive"}
    return "eclipsers additive, pulsators and rotators gain"


def t_template_gate_drops_shapes_below_their_own_noise():
    """The gate must be on depth-over-noise, not on the composite QC flag: for
    most classes a QC-fail template is a noise realisation, but EA's QC-fails
    are real deep eclipses that failed on chi2."""
    from final_pipeline.config import OUTPUT_ROOT
    if not (OUTPUT_ROOT / "templates_summary.parquet").exists():
        return "SKIP (run stages/s3_templates.py first)"
    ts, keep = R.template_pool("depth")
    d = ts.assign(keep=keep)
    kept = d[d.keep]
    assert (kept.amp_range / (2 * kept.sigma_real) >= R.MIN_DEPTH_SNR - 1e-9).all()
    _, qc = R.template_pool("qc")
    _, none = R.template_pool("none")
    ea = d[(d.cls == "EA") & d.keep & ~d.qc_pass.astype(bool)]
    return (f"depth gate keeps {int(keep.sum()):,} of {int(none.sum()):,}; "
            f"qc would keep {int(qc.sum()):,}; the depth gate keeps "
            f"{len(ea):,} EA shapes that qc_pass rejects")


def t_the_donor_reproduces_the_class_noise_population():
    """The knobs were fitted with the donor matched to the class's real
    `donor_white / (0.5 A)`.  Drawing the donor uniformly instead ships a
    different population than the one that was calibrated, and it fails
    silently: theta still lands somewhere plausible because the injected red
    noise takes over the difficulty the photometry was supposed to supply.
    Measured, the uniform draw gave YSO 0.06x the real noise-to-amplitude ratio.
    """
    import h5py
    from final_pipeline.config import OUTPUT_ROOT
    s1 = pd.read_parquet(OUTPUT_ROOT / "s1_refine.parquet")
    dsum = pd.read_parquet(OUTPUT_ROOT / "donors_summary.parquet")
    with h5py.File(OUTPUT_ROOT / "donors.h5", "r") as f:
        elig = np.where(f["eligible"][:] &
                        (f["n_points"][:] >= R.MIN_DONOR_PTS))[0]
    dw = C.donor_white(dsum.median_magerr.values[elig],
                       dsum.sigma_excess.values[elig])
    order = np.argsort(dw)
    ws = dw[order]
    classes = sorted(c for c in dsum.cls.unique() if c != "UV")
    nr = C.real_noise_ratio(dsum, s1, classes)
    rng = np.random.default_rng(0)
    worst_m, worst_u, wc = 1.0, 1.0, ""
    for c in classes:
        if nr.get(c) is None or not nr[c].size:
            continue
        amp = s1.loc[s1.cls == c, "amplitude"].dropna()
        amp = amp[amp > 0].sample(2000, replace=True, random_state=0).values
        want = nr[c][rng.integers(0, nr[c].size, amp.size)] * 0.5 * amp
        di = C.match_donor(ws, order, want, rng)
        w_m = np.median(dw[di] / (0.5 * amp))
        w_u = np.median(dw[rng.integers(0, dw.size, amp.size)] / (0.5 * amp))
        tgt = np.median(nr[c])
        # the matched draw must land within a factor 2 of the real median...
        assert 0.5 < w_m / tgt < 2.0, (c, w_m / tgt)
        if abs(np.log(w_m / tgt)) > abs(np.log(worst_m)):
            worst_m, worst_u, wc = w_m / tgt, w_u / tgt, c
    # ...and somewhere the uniform draw must be visibly worse, or this whole
    # departure buys nothing and should be deleted rather than documented.
    assert abs(np.log(worst_u)) > 2 * abs(np.log(worst_m)), (worst_u, worst_m)
    return (f"worst matched class {wc} at {worst_m:.2f}x the real "
            f"noise-to-amplitude; uniform gives {worst_u:.2f}x")


def t_the_fast_donor_gather_is_byte_identical_to_the_slow_one():
    """`gather` replaces 62,542 h5py slices with one sequential read per
    column.  If it ever came back misaligned, every synthetic curve would carry
    a window belonging to a different star -- the lengths would still match,
    the file would still open, and no check downstream would fire.
    """
    import h5py
    from final_pipeline.config import OUTPUT_ROOT
    with h5py.File(OUTPUT_ROOT / "donors.h5", "r") as f:
        elig = np.where(f["eligible"][:] &
                        (f["n_points"][:] >= R.MIN_DONOR_PTS))[0][:4000]
        offs = f["offsets"][:]
        lo, hi = offs[elig], offs[elig + 1]
        ref = np.concatenate([f["time_offset"][int(a):int(b)]
                              for a, b in zip(lo, hi)])
        got = R.gather(f, lo, hi, ("time_offset",))["time_offset"]
    assert got.shape == ref.shape, (got.shape, ref.shape)
    assert np.array_equal(got, ref), int((got != ref).sum())
    return f"{len(elig):,} donors, {ref.size:,} points, byte-identical"


def t_balancing_the_classes_unbalances_the_periods():
    """The class prior is a period prior in disguise.

    ROT and GCAS are 84% of the real prior-eligible cohort and both are
    long-period.  An equal split squeezes them to 18%, which moves the period
    marginal away from the one the model is deployed on -- and long P is where
    it is already weakest.  `sqrt` has to close most of that gap while still
    leaving the rare classes a usable number of curves.
    """
    import argparse
    from final_pipeline import char
    from final_pipeline.config import OUTPUT_ROOT
    classes = ["Cepheids", "DSCT", "EA", "EB", "EW", "GCAS", "HADS", "ROT",
               "RRab", "RRcd", "YSO"]
    mk = lambda w: argparse.Namespace(class_weight=w, per_class=15000, total=0)
    bal = R.class_budget(mk("balanced"), classes)
    sq = R.class_budget(mk("sqrt"), classes)
    assert set(bal.values()) == {15000}, sorted(set(bal.values()))
    assert abs(sum(sq.values()) - 165000) < len(classes), sum(sq.values())

    s1 = pd.read_parquet(OUTPUT_ROOT / "s1_refine.parquet")
    d = s1.loc[char.prior_mask(s1) & (s1.P_refined > 0) & (s1.cls != "UV")]
    lp = np.log10(d.P_refined.values)
    edges = np.arange(-1.8, 1.55, 0.15)
    mids = 0.5 * (edges[1:] + edges[:-1])
    real = np.histogram(lp, bins=edges)[0].astype(float)
    real /= real.sum()
    per = {}
    for c in classes:
        h = np.histogram(np.log10(d.loc[d.cls == c, "P_refined"].values),
                         bins=edges)[0].astype(float)
        per[c] = h / h.sum() if h.sum() else h

    def cover(budget):
        v = sum(budget[c] * per[c] for c in classes)
        v = v / v.sum()
        long_ = mids > 0.9
        return v[long_].sum() / real[long_].sum()

    c_bal, c_sq = cover(bal), cover(sq)
    # sqrt must recover most of the long-period coverage balancing throws away
    assert c_bal < 0.5, c_bal
    assert c_sq > 0.65, c_sq
    # ...without starving the rarest class
    assert sq["RRcd"] > 1500, sq["RRcd"]
    return (f"P>8d coverage: balanced {c_bal:.2f}x of real, sqrt {c_sq:.2f}x; "
            f"RRcd gets {bal['RRcd']:,} -> {sq['RRcd']:,}")


def t_the_amplitude_draw_stays_inside_the_class(cls_="EW"):
    """A|P is log-normal and a class of star is not.

    `s5_calibrate` has always clipped the draw to the class's own p0.5-p99.5
    amplitude support; the product clipped to a global (1e-3, 5) mag instead,
    so the knobs were fitted on one amplitude distribution and applied to
    another -- 15.8% of synthetic EW came out brighter than the brightest real
    EW.  It is also the forbidden direction: amplitude is the denominator of
    w = sigma_w/(0.5 A), so too much of it makes the curve easier.
    """
    s1 = pd.read_parquet(C.OUTPUT_ROOT / "s1_refine.parquet")
    ct = pd.read_parquet(C.OUTPUT_ROOT / "char_table.parquet").set_index("cls")
    lo, hi = C.amp_bounds(s1[char.prior_mask(s1)], [cls_])[cls_]
    row = ct.loc[cls_].copy()
    row["partial_frac"] = 0.0
    ptypes = np.array(["clean_periodic"] * 8, dtype=object)
    kw = dict(pri={}, n=20000, rng=np.random.default_rng(5))
    _, _, _, A_free, _, _, _ = R.draw_jobs(cls_, row, np.arange(8), ptypes,
                                           amp_clip=None, **kw)
    _, _, _, A_clip, _, _, _ = R.draw_jobs(cls_, row, np.arange(8), ptypes,
                                           amp_clip=(lo, hi), **kw)
    over = float((A_free > hi).mean())
    assert A_clip.max() <= hi * (1 + 1e-9), A_clip.max()
    assert A_clip.min() >= lo * (1 - 1e-9), A_clip.min()
    assert over > 0.05, over            # the defect is real, not hypothetical
    return (f"{cls_}: real support <= {hi:.2f} mag; unclipped draw exceeds it "
            f"for {100*over:.1f}% of curves (max {A_free.max():.2f}), truncated "
            f"draw for 0.0%")


def main():
    fails = 0
    for name, fn in sorted(globals().items()):
        if not name.startswith("t_"):
            continue
        try:
            msg = fn()
            print(f"PASS  {name[2:]:48s}  {msg}")
        except Exception as e:
            fails += 1
            print(f"FAIL  {name[2:]:48s}  {type(e).__name__}: {e}")
    print("\nALL PASS" if not fails else f"\n{fails} FAILED")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
