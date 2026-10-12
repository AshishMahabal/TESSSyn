"""Source-level hold-out (`ztf_procedure.tex` sec. Hold-out).

Ten percent of the in-scope real sources are reserved, per class, before any
synthetic curve exists.  `sample_id` is one-to-one with TIC in this cohort, so a
single list removes a star from the template pool *and* from the donor pool: a
held-out star is never a shape and never a window.

One departure, for determinism.  The frozen `make_holdout.py` draws with
`sub.sample(n, random_state=rng.integers(1<<31))` while iterating a `groupby`,
so every class consumes the same generator in class order.  Adding a class,
dropping UV, or a change in pandas' group ordering reshuffles every *other*
class's draw, and the artifact stops being reproducible for reasons that have
nothing to do with the class in question.  Here each class is seeded
independently from `(SEED, crc32(class))`, and the candidate list is sorted by
`sample_id` before the draw, so a class's hold-out depends on that class alone.
"""
from __future__ import annotations

import zlib

import numpy as np
import pandas as pd

HOLDOUT_FRAC: float = 0.10
SEED: int = 12345
P_CAP: float = 27.0          # in-scope period ceiling (one TESS sector)
DROP_CLASS: tuple[str, ...] = ("UV",)


def pool(df: pd.DataFrame) -> pd.Series:
    """Boolean mask of the eligible pool: non-UV train members, 0 < P <= 27 d."""
    return (~df.cls.isin(DROP_CLASS) & df.train_member.astype(bool)
            & (df.P_refined > 0) & (df.P_refined <= P_CAP))


def class_seed(cls: str, seed: int = SEED) -> np.random.Generator:
    return np.random.default_rng([seed, zlib.crc32(cls.encode())])


def draw(df: pd.DataFrame, frac: float = HOLDOUT_FRAC,
         seed: int = SEED) -> pd.DataFrame:
    """The held-out rows of `df`, `max(1, round(frac * n_c))` per class."""
    keep = pool(df)
    picks = []
    for c, sub in df[keep].groupby("cls"):
        ids = np.sort(sub.sample_id.values)
        n = max(1, int(round(frac * ids.size)))
        take = class_seed(c, seed).permutation(ids.size)[:n]
        picks.append(sub.set_index("sample_id").loc[ids[np.sort(take)]].reset_index())
    out = pd.concat(picks, ignore_index=True)
    return out.sort_values(["cls", "sample_id"]).reset_index(drop=True)
