"""Read the TESSSyn synthetic light curves.

    from tesssyn import SynthSet

    ds = SynthSet("/path/to/TESSSyn-data")     # or set $TESS_FP_OUTPUT_ROOT
    lc = ds[12345]                              # one curve
    lc.time, lc.mag, lc.sigma, lc.P, lc.cls, lc.split

    rows = ds.select(cls="RRab", split="train") # row numbers
    for lc in ds.iter(rows[:100]):
        ...

`synth_v6.h5` stores only magnitudes.  Each curve was painted on a real TESS
observing window, and the times and formal errors of that window are read back
from `donors.h5`.  This module does that join.  It needs numpy, pandas (with
pyarrow) and h5py, and nothing from the pipeline.

The HDF5 files are opened lazily and reopened in each process, so a `SynthSet`
can be handed to a PyTorch `DataLoader` with `num_workers > 0`.
"""
from __future__ import annotations

__version__ = "1.0.0"

import os
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

CLASSES = ("Cepheids", "DSCT", "EA", "EB", "EW", "GCAS", "HADS",
           "ROT", "RRab", "RRcd", "YSO")


@dataclass
class LightCurve:
    row: int
    time: np.ndarray      # BTJD (d), float64
    mag: np.ndarray       # synthetic magnitude, float64
    magerr: np.ndarray    # the window's formal errors (mag)
    sigma: np.ndarray     # sqrt(magerr^2 + sigma_excess^2): the noise actually drawn
    P: float              # the generated period (d) -- the exact label
    cls: str
    split: str            # train / val / test
    amplitude: float      # drawn amplitude A (mag)


class SynthSet:
    """Random access to one synthetic product (default `synth_v6`)."""

    def __init__(self, data: str | os.PathLike | None = None, product: str = "synth_v6"):
        self.data = Path(data or os.environ.get("TESS_FP_OUTPUT_ROOT", "."))
        self.synth_path = self.data / f"{product}.h5"
        self.donors_path = self.data / "donors.h5"
        for p in (self.synth_path, self.donors_path):
            if not p.exists():
                raise FileNotFoundError(f"{p} not found; download the data record "
                                        "and point SynthSet at its folder")
        summary = self.data / f"{product}_summary.parquet"
        if summary.exists():
            self.table = pd.read_parquet(summary)
        else:
            with h5py.File(self.synth_path, "r") as f:
                self.table = pd.DataFrame({k: f[k][:] for k in f if k not in ("mag", "offsets")})
            for c in ("cls", "split", "route"):
                self.table[c] = self.table[c].str.decode("ascii")
        with h5py.File(self.synth_path, "r") as f:
            self._off = f["offsets"][:]
        with h5py.File(self.donors_path, "r") as g:
            self._doff = g["offsets"][:]
            self._t0 = g["t0"][:]
            self._sx = np.nan_to_num(g["sigma_excess"][:].astype(np.float64))
        self._row = self.table.donor_sample_row.to_numpy()
        self._h5 = None

    def _files(self):
        # one handle pair per process: h5py handles do not survive a fork
        if self._h5 is None or self._h5[0] != os.getpid():
            self._h5 = (os.getpid(), h5py.File(self.synth_path, "r"),
                        h5py.File(self.donors_path, "r"))
        return self._h5[1], self._h5[2]

    def __len__(self) -> int:
        return len(self.table)

    def __getitem__(self, i: int) -> LightCurve:
        i = int(i)
        s, d = self._files()
        mag = s["mag"][self._off[i]:self._off[i + 1]].astype(np.float64)
        r = int(self._row[i])
        a, b = self._doff[r], self._doff[r + 1]
        time = d["time_offset"][a:b].astype(np.float64) + self._t0[r]
        magerr = d["magerr"][a:b].astype(np.float64)
        x = self.table.iloc[i]
        return LightCurve(row=i, time=time, mag=mag, magerr=magerr,
                          sigma=np.sqrt(magerr ** 2 + self._sx[r] ** 2),
                          P=float(x.P), cls=str(x.cls), split=str(x.split),
                          amplitude=float(x.amplitude))

    def select(self, cls: str | list | None = None, split: str | None = None,
               complete: bool = False) -> np.ndarray:
        """Row numbers matching a class (or list), a split, and optionally only
        windows covering at least 1.5 cycles (`complete=True`)."""
        m = np.ones(len(self.table), bool)
        if cls is not None:
            m &= self.table.cls.isin([cls] if isinstance(cls, str) else cls).to_numpy()
        if split is not None:
            m &= (self.table.split == split).to_numpy()
        if complete:
            m &= ~self.table.is_partial.to_numpy()
        return np.flatnonzero(m)

    def iter(self, rows=None):
        """Yield curves in `rows` order (all curves if None).  Sorted rows read
        fastest: the magnitudes are stored contiguously in row order."""
        for i in (range(len(self)) if rows is None else rows):
            yield self[i]

    def close(self):
        if self._h5 is not None:
            self._h5[1].close()
            self._h5[2].close()
            self._h5 = None

    def __getstate__(self):
        st = dict(self.__dict__)
        st["_h5"] = None
        return st
