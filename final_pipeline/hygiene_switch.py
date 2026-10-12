"""Which outlier rejection stage 1 hygiene applies, and how to select it.

`clean_lc(...)` is the single entry point every downstream stage should call.
It always applies S0 steps 1-2 (`hygiene.clean`, bit-identical to the frozen
reference) and then one of three outlier policies:

    none    S0 only.  No amplitude clipping at all.
    v1      the frozen reference's iterative 5-sigma-MAD clip.  Reproduces
            `period_refine.clean_lc_tess` exactly, and is kept for parity work.
    v2      PACE-T (`pace_tess.pace_tess`).  The default.

Selected by the `TESS_HYGIENE` environment variable, mirroring
`data_refine/hygiene_switch.py`.  Unlike the ZTF switch the default here is
**v2**: on TESS the measured cost of v1 is a factor-of-14 loss of EA eclipse
depth in the S3 template, and PACE-T dominates it on signal retention *and* on
every injected-artifact family at once.
"""
from __future__ import annotations

import os
from typing import NamedTuple

import numpy as np

from .config import MIN_POINTS
from .hygiene import clean as _s0
from .hygiene import enough_points, reduce_time
from .pace_tess import pace_tess

DEFAULT = "v2"


def version() -> str:
    return os.environ.get("TESS_HYGIENE", DEFAULT).lower()


def _mad_clip_v1(m):
    """The frozen reference clip (period_refine.clean_lc_tess step 3), expressed
    as a mask over the step-1/2-cleaned array rather than as a shrinking view.

    The reference rebinds `t, m, e = t[keep], m[keep], e[keep]` each pass, so the
    indices it works on are relative to the previous pass.  Carrying a mask over
    the original array instead makes the removed set addressable — which is what
    the reject manifest stores — and is arithmetically identical: each pass sees
    exactly `m[alive]`, the same points in the same order.
    """
    alive = np.ones(m.size, bool)
    for _ in range(3):
        mm = m[alive]
        if mm.size < 2:
            break
        med = np.median(mm)
        sig = 1.4826 * np.median(np.abs(mm - med))
        if sig <= 0:
            break
        keep = np.abs(mm - med) <= 5 * sig
        if keep.all():
            break
        alive[np.flatnonzero(alive)[~keep]] = False
    return alive


def clean_lc(time, mag, magerr, *, periods=None, flux=None, bad_cadences=None,
             version_=None, return_detail=False, **pace_kwargs):
    """S0 steps 1-2 followed by the selected outlier policy.

    `periods` is what makes v2 work; without it PACE-T falls back to its
    conservative no-period tier, which deletes ~4x less and catches ~half as
    much.  Pass the catalogue period whenever one is known.
    """
    v = (version_ or version()).lower()
    t, m, e = _s0(time, mag, magerr)
    detail = {"version": v, "n_after_s0": int(t.size)}
    if v == "none":
        keep = np.ones(t.size, bool)
    elif v == "v1":
        keep = _mad_clip_v1(m)
    elif v == "v2":
        extra = {}
        if flux is not None:
            f = np.asarray(flux, np.float64)
            if f.size == np.asarray(time).size:      # align with the S0 mask
                from .hygiene import valid_mask
                g = valid_mask(np.asarray(time, np.float64),
                               np.asarray(mag, np.float64),
                               np.asarray(magerr, np.float64))
                f = f[g][np.argsort(np.asarray(time, np.float64)[g], kind="stable")]
            extra["flux"] = f
        if bad_cadences is not None:
            extra["bad_cadences"] = np.asarray(bad_cadences, bool)
        keep, det = pace_tess(t, m, e, periods=periods, return_detail=True,
                              **extra, **pace_kwargs)
        detail.update(det)
    else:
        raise ValueError(f"unknown TESS_HYGIENE version {v!r}")
    detail["reject_index"] = np.flatnonzero(~keep).astype(np.int32)
    t, m, e = t[keep], m[keep], e[keep]
    detail["n_convict"] = detail["n_after_s0"] - int(t.size)
    return (t, m, e, detail) if return_detail else (t, m, e)


# ── the full hygiene section: steps 1-6 ─────────────────────────────────────
class PreparedLC(NamedTuple):
    """A light curve that has been through the whole hygiene section.

    `t` is RELATIVE time (step 4).  `t1` is the absolute BTJD origin that was
    subtracted — keep it, because nothing else records it downstream.  `folded`
    is step 5: False means the object has too few surviving points to fold, and
    every stage that needs a phase must skip it.
    """
    t: np.ndarray
    m: np.ndarray
    e: np.ndarray
    t1: float
    baseline: float
    n_points: int
    folded: bool
    detail: dict


def prepare_lc(time, mag, magerr, *, periods=None, flux=None, bad_cadences=None,
               version_=None, min_points=MIN_POINTS, **pace_kwargs) -> PreparedLC:
    """Steps 1-6 of the hygiene section, in order, on one object.

      1-2  pointwise validity and stable time sort   (`hygiene.clean`)
      3    outlier rejection under the selected policy (`clean_lc` above)
      4    reduce to the first remaining epoch        (`hygiene.reduce_time`)
      5    the N >= 50 fold gate                      (`hygiene.enough_points`)
      6    no absolute-time and no magnitude-zero-point window — asserted by
           construction: no step above reads an absolute magnitude or an
           absolute epoch, which is the one place this pipeline differs from
           `data_refine/lc_hygiene.py`, where HJD_MIN/HJD_MAX and MAG_MIN/MAG_MAX
           are applied.  TESS magnitudes here are instrumental
           (-2.5 log10 flux, so mag_mean ~ -11) and a magnitude window would be
           meaningless; sector epochs are BTJD and a time window would silently
           delete whole sectors.

    This is the single call every downstream stage should use.
    """
    t, m, e, detail = clean_lc(time, mag, magerr, periods=periods, flux=flux,
                               bad_cadences=bad_cadences, version_=version_,
                               return_detail=True, **pace_kwargs)
    n = int(t.size)
    baseline = float(t[-1] - t[0]) if n >= 2 else float("nan")
    t_rel, t1 = reduce_time(t)
    detail["n_points"] = n
    detail["baseline"] = baseline
    detail["t1"] = t1
    detail["folded"] = enough_points(n, min_points)
    return PreparedLC(t_rel, m, e, t1, baseline, n, detail["folded"], detail)
