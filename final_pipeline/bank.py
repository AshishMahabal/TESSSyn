"""Read-only access to the TESS cohort bank.

Layout of `tess_combined.h5` (69,295 TICs, one sector each, 26.7 GB, lzf):

    lightcurves/<sample_id>/{time,mag,magerr,flux,fluxerr}
    metadata/ground_truth/{sample_id,table5_type,period,...}   (29 columns)

Two access patterns are needed and they have very different costs. The
ground-truth table is small and is read whole. The photometry is 1.09e9 points
and is only ever streamed, one object at a time, by workers that each hold
their own file handle -- an h5py handle inherited across `fork` is not safe to
use, so handles are opened lazily inside the process that reads them.
"""
from __future__ import annotations

import os
from typing import Iterator, Sequence, Tuple

import h5py
import numpy as np
import pandas as pd

from .config import BANK_H5, GT_GROUP, LC_GROUP

_HANDLES: dict[tuple[str, int], h5py.File] = {}


def handle(path=BANK_H5) -> h5py.File:
    """Per-process cached read-only handle, keyed by (path, pid)."""
    key = (str(path), os.getpid())
    h = _HANDLES.get(key)
    if h is None:
        h = h5py.File(path, "r")
        _HANDLES[key] = h
    return h


def close_all() -> None:
    for h in _HANDLES.values():
        h.close()
    _HANDLES.clear()


def _decode(col: np.ndarray) -> np.ndarray:
    if col.dtype == object or col.dtype.kind in "SO":
        return np.array([c.decode() if isinstance(c, bytes) else c for c in col])
    return col


def ground_truth(path=BANK_H5, columns: Sequence[str] | None = None) -> pd.DataFrame:
    """The full ground-truth table, byte columns decoded to str."""
    with h5py.File(path, "r") as f:
        gt = f[GT_GROUP]
        keys = list(gt.keys()) if columns is None else list(columns)
        return pd.DataFrame({k: _decode(gt[k][:]) for k in keys})


def sample_ids(path=BANK_H5) -> np.ndarray:
    """Cohort order, taken from the ground-truth table (not `.keys()`)."""
    with h5py.File(path, "r") as f:
        return _decode(f[GT_GROUP]["sample_id"][:])


def read_raw(sample_id: str, path=BANK_H5, flux: bool = False):
    """Raw `(time, mag, magerr)` for one object, exactly as stored.

    `flux=True` appends the flux column, which PACE-T's forced-conviction test
    uses to catch cadences whose photometry is internally inconsistent.  It is
    a fourth decompression per object, so it is opt-in.
    """
    g = handle(path)[LC_GROUP][sample_id]
    out = (g["time"][:], g["mag"][:], g["magerr"][:])
    return out + (g["flux"][:],) if flux else out


def iter_raw(ids: Sequence[str], path=BANK_H5, flux: bool = False
             ) -> Iterator[Tuple]:
    """Stream `(sample_id, time, mag, magerr[, flux])`, one object at a time."""
    lc = handle(path)[LC_GROUP]
    for sid in ids:
        g = lc[sid]
        row = (sid, g["time"][:], g["mag"][:], g["magerr"][:])
        yield row + (g["flux"][:],) if flux else row
