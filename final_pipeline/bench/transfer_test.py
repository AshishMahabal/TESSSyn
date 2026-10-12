"""Does a model trained on the calibrated set transfer to real TESS photometry
better than one trained on a naive synthetic set?

One period regressor, one recipe, two training sets: the delivered product and
a control painted with all six calibrated parameters at zero (the same
templates, windows, periods and amplitudes; no envelope, no wander, no red
noise, no second modes, no heterogeneity).  Both models predict a period for
each real hold-out object -- objects whose templates the generator never saw --
and the prediction is scored WITHOUT a catalogue label: fold the real curve at
the predicted period and measure theta-bar there (Eq. 2), against theta-bar at
the refined catalogue period.  A model that has learned the star folds at least
as cleanly as the catalogue does.

The regressor is deliberately small and generic: a 1-D CNN over the light
curve binned onto a uniform 4096-point time grid (two channels, magnitude and
coverage), predicting a softmax over 256 bins in log P, then a local fold
refinement of +-1.5 bins at the pipeline's frequency step, applied identically
to both arms.  Nothing about it is tuned to either set.
"""
from __future__ import annotations

import argparse, json, os, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py, numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from final_pipeline import bank, pdm                                   # noqa: E402
from final_pipeline.config import OUTPUT_ROOT as O                     # noqa: E402
from final_pipeline.hygiene import clean as s0_clean                   # noqa: E402

NBIN, TMAX = 4096, 27.4          # time grid: 9.6-minute cells over one sector
NP, PLO, PHI = 256, 0.04, 27.4   # period bins, log-uniform
LOGP = np.linspace(np.log10(PLO), np.log10(PHI), NP + 1)
PCTR = 10 ** (0.5 * (LOGP[:-1] + LOGP[1:]))
DLOG = LOGP[1] - LOGP[0]
SEED, EPOCHS, BATCH, PER_CLASS_REAL = 0, 8, 256, 300


def grid(t, m):
    """(2, NBIN): robustly scaled magnitude per cell, and cell coverage."""
    t = np.asarray(t, float); m = np.asarray(m, float)
    t = t - t[0]
    k = np.minimum((t / TMAX * NBIN).astype(int), NBIN - 1)
    n = np.bincount(k, minlength=NBIN).astype(np.float32)
    s = np.bincount(k, weights=m, minlength=NBIN).astype(np.float32)
    med = np.median(m); mad = 1.4826 * np.median(np.abs(m - med)) + 1e-6
    y = np.where(n > 0, (s / np.maximum(n, 1) - med) / mad, 0.0)
    return np.stack([np.clip(y, -8, 8), np.minimum(n / 4.8, 1.0)]).astype(np.float16)


# ── synthetic side ──────────────────────────────────────────────────────────
def _synth_chunk(args):
    path, rows = args
    with h5py.File(path, "r") as f, h5py.File(O / "donors.h5", "r") as d:
        so, do = f["offsets"][:], d["offsets"][:]
        out = []
        for i, dr in rows:
            m = f["mag"][so[i]:so[i + 1]]
            t = d["time_offset"][do[dr]:do[dr + 1]]
            out.append(grid(t, m))
    return np.stack(out)


def synth_tensors(path, n_jobs, max_per_class):
    with h5py.File(path, "r") as f:
        cls = f["cls"].asstr()[:]; split = f["split"].asstr()[:]
        P = f["P"][:]; dr = f["donor_sample_row"][:]
    df = pd.DataFrame({"cls": cls, "split": split, "P": P, "dr": dr})
    df = df[df.split.isin(["train", "val"])]
    rs = np.random.default_rng(SEED)
    keep = df.groupby(["cls", "split"], group_keys=False).apply(
        lambda g: g.sample(min(len(g), max_per_class if g.split.iloc[0] == "train"
                                        else max_per_class // 8), random_state=SEED))
    keep = keep.sort_index()
    rows = list(zip(keep.index.values, keep.dr.values))
    chunks = [rows[i::n_jobs] for i in range(n_jobs)]
    with ProcessPoolExecutor(n_jobs) as ex:
        parts = list(ex.map(_synth_chunk, [(path, c) for c in chunks]))
    X = np.concatenate(parts)
    order = np.concatenate([np.arange(len(rows))[i::n_jobs] for i in range(n_jobs)])
    Xo = np.empty_like(X); Xo[order] = X
    y = np.digitize(np.log10(keep.P.values), LOGP) - 1
    y = np.clip(y, 0, NP - 1)
    return Xo, y, (keep.split.values == "train"), keep.cls.values


def _synth_raw_chunk(args):
    path, rows = args
    with h5py.File(path, "r") as f, h5py.File(O / "donors.h5", "r") as d:
        so, do = f["offsets"][:], d["offsets"][:]
        out = []
        for i, dr in rows:
            m = f["mag"][so[i]:so[i + 1]].astype(float)
            t = d["time_offset"][do[dr]:do[dr + 1]].astype(float)
            out.append((i, grid(t, m), t - t[0], m))
    return out


def synth_test_set(path, n_jobs, per_class=PER_CLASS_REAL):
    """The held-out TEST split of one synthetic set, up to `per_class` curves per
    class, with the raw arrays kept so theta can be measured at the predicted
    period exactly as on the real curves.  The label is exact here."""
    with h5py.File(path, "r") as f:
        cls = f["cls"].asstr()[:]; split = f["split"].asstr()[:]
        P = f["P"][:]; dr = f["donor_sample_row"][:]; part = f["is_partial"][:]
    df = pd.DataFrame({"cls": cls, "split": split, "P": P, "dr": dr})
    df = df[(df.split == "test") & ~part.astype(bool)]
    keep = df.groupby("cls", group_keys=False).apply(
        lambda g: g.sample(min(len(g), per_class), random_state=SEED)).sort_index()
    rows = list(zip(keep.index.values, keep.dr.values))
    chunks = [rows[i::n_jobs] for i in range(n_jobs)]
    with ProcessPoolExecutor(n_jobs) as ex:
        got = sum(ex.map(_synth_raw_chunk, [(path, c) for c in chunks]), [])
    got.sort(key=lambda g: g[0])
    X = np.stack([g[1] for g in got])
    raw = {g[0]: (g[2], g[3]) for g in got}
    meta = keep.loc[[g[0] for g in got]].rename(columns={"P": "P_refined"})
    meta.index = meta.index.astype(object)
    return X, meta, raw


# ── real side ───────────────────────────────────────────────────────────────
def _real_one(sid):
    t, m, e = s0_clean(*bank.read_raw(sid))
    if t.size < 500:
        return None
    return sid, grid(t, m), t - t[0], m


def real_set(n_jobs):
    hold = pd.read_parquet(O / "holdout.parquet")
    s1 = pd.read_parquet(O / "s1_refine.parquet").set_index("sample_id")
    hold = hold[hold.foldable & (hold.P_refined > 0)]
    hold = hold.groupby("cls", group_keys=False).apply(
        lambda g: g.sample(min(len(g), PER_CLASS_REAL), random_state=SEED))
    with ProcessPoolExecutor(n_jobs) as ex:
        got = [r for r in ex.map(_real_one, hold.sample_id.values, chunksize=8) if r]
    sids = [g[0] for g in got]
    X = np.stack([g[1] for g in got])
    raw = {g[0]: (g[2], g[3]) for g in got}
    meta = hold.set_index("sample_id").loc[sids]
    return X, meta, raw


# ── model ───────────────────────────────────────────────────────────────────
def build(torch):
    nn = torch.nn
    def blk(a, b): return nn.Sequential(nn.Conv1d(a, b, 7, padding=3), nn.BatchNorm1d(b),
                                        nn.GELU(), nn.MaxPool1d(2))
    return nn.Sequential(blk(2, 32), blk(32, 64), blk(64, 128), blk(128, 192),
                         blk(192, 256), blk(256, 256), blk(256, 256),
                         nn.AdaptiveAvgPool1d(1), nn.Flatten(),
                         nn.Linear(256, 256), nn.GELU(), nn.Linear(256, NP))


def soft_targets(y, torch, dev):
    k = torch.arange(NP, device=dev)[None, :]
    g = torch.exp(-0.5 * ((k - y[:, None]) / 1.0) ** 2)
    return g / g.sum(1, keepdim=True)


def train(X, y, is_tr, tag, torch, dev, log):
    torch.manual_seed(SEED); np.random.seed(SEED)
    net = build(torch).to(dev)
    Xg = torch.from_numpy(X).to(dev); yg = torch.from_numpy(y).to(dev)
    tr = np.flatnonzero(is_tr); va = np.flatnonzero(~is_tr)
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4)
    steps = EPOCHS * (len(tr) // BATCH)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps)
    rs = np.random.default_rng(SEED)
    for ep in range(EPOCHS):
        net.train(); perm = rs.permutation(tr); tot = 0.0
        for b in range(len(tr) // BATCH):
            idx = torch.from_numpy(perm[b * BATCH:(b + 1) * BATCH]).to(dev)
            xb = Xg[idx].float(); tb = soft_targets(yg[idx], torch, dev)
            loss = -(tb * torch.log_softmax(net(xb), 1)).sum(1).mean()
            opt.zero_grad(); loss.backward(); opt.step(); sch.step(); tot += loss.item()
        net.eval(); hit = 0
        with torch.no_grad():
            for b in range(0, len(va), 1024):
                idx = torch.from_numpy(va[b:b + 1024]).to(dev)
                hit += (net(Xg[idx].float()).argmax(1) == yg[idx]).sum().item()
        log(f"  [{tag}] epoch {ep + 1}/{EPOCHS}  loss {tot / (len(tr) // BATCH):.3f}  "
            f"val bin-acc {hit / len(va):.3f}")
    return net


def predict(net, X, torch, dev):
    net.eval(); out = []
    with torch.no_grad():
        for b in range(0, len(X), 512):
            out.append(net(torch.from_numpy(X[b:b + 512]).to(dev).float()).argmax(1).cpu().numpy())
    return PCTR[np.concatenate(out)]


# ── scoring on real curves, label-free ──────────────────────────────────────
def _score_one(args):
    t, m, P0, Pref = args
    T = t[-1] - t[0]
    lo, hi = np.log10(P0) - 1.5 * DLOG, np.log10(P0) + 1.5 * DLOG
    f = np.arange(1 / 10 ** hi, 1 / 10 ** lo, 1 / (4 * T))
    if f.size < 3: f = np.array([1 / P0])
    th = pdm.theta_grid(t, m, 1 / f)
    j = int(np.nanargmin(th))
    return float(th[j]), float(1 / f[j]), float(pdm.theta(t, m, Pref))


def score(P_hat, meta, raw, n_jobs):
    args = [(raw[s][0], raw[s][1], float(p), float(meta.loc[s, "P_refined"]))
            for s, p in zip(meta.index, P_hat)]
    with ProcessPoolExecutor(n_jobs) as ex:
        r = np.array(list(ex.map(_score_one, args, chunksize=4)))
    d = pd.DataFrame({"cls": meta.cls.values, "th_hat": r[:, 0], "P_hat": r[:, 1],
                      "th_ref": r[:, 2], "P_ref": meta.P_refined.values})
    d["ratio"] = d.th_hat / d.th_ref
    q = d.P_hat / d.P_ref
    d["hit"] = (np.abs(np.log10(q)) < np.log10(1.1)) | (np.abs(np.log10(2 * q)) < np.log10(1.1)) \
               | (np.abs(np.log10(q / 2)) < np.log10(1.1))
    d["asclean"] = d.th_hat <= d.th_ref
    return d


def paired_labelfree(c, v):
    """Same real star, both models' periods, which folds it more cleanly.  No
    catalogue period enters; ties (identical predictions) are set aside."""
    diff = ~np.isclose(c.P_hat.values, v.P_hat.values, rtol=1e-6)
    win = (c.th_hat.values < v.th_hat.values)[diff]
    rs = np.random.default_rng(SEED); n = len(win)
    b = [win[rs.integers(0, n, n)].mean() for _ in range(2000)]
    return {"same_frac": float((~diff).mean()), "n_differ": int(diff.sum()),
            "cal_wins": float(win.mean()), "ci": [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))],
            "th_cal": float(c.th_hat.median()), "th_naive": float(v.th_hat.median()),
            "th_catalogue": float(c.th_ref.median())}


def paired_bootstrap(c, v, n_boot=2000):
    """Difference in real-curve hit rate and in median theta ratio, paired on
    the same stars."""
    rs = np.random.default_rng(SEED); n = len(c); dh, dr = [], []
    for _ in range(n_boot):
        i = rs.integers(0, n, n)
        dh.append(c.hit.values[i].mean() - v.hit.values[i].mean())
        dr.append(np.median(c.ratio.values[i]) - np.median(v.ratio.values[i]))
    return {"hit_diff": float(c.hit.mean() - v.hit.mean()), "hit_ci": [float(x) for x in np.percentile(dh, [2.5, 97.5])],
            "ratio_diff": float(c.ratio.median() - v.ratio.median()), "ratio_ci": [float(x) for x in np.percentile(dr, [2.5, 97.5])]}


def summary(d):
    g = d.groupby("cls")
    return {"n": int(len(d)), "ratio_med": float(d.ratio.median()),
            "asclean": float(d.asclean.mean()), "hit": float(d.hit.mean()),
            "per_class": {c: {"n": int(len(x)), "ratio_med": float(x.ratio.median()),
                              "asclean": float(x.asclean.mean()), "hit": float(x.hit.mean())}
                          for c, x in g}}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--calibrated", default="synth_v6.h5")
    ap.add_argument("--naive", default="synth_naive_v6.h5")
    ap.add_argument("--n-jobs", type=int, default=60)
    ap.add_argument("--max-per-class", type=int, default=12000)
    ap.add_argument("--out", default="transfer_test_v6.json")
    a = ap.parse_args(argv)
    t0 = time.time()
    def log(s): print(f"[{time.time() - t0:6.0f}s] {s}", flush=True)
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    log(f"device {dev}")
    Xr, meta, raw = real_set(a.n_jobs)
    log(f"real hold-out: {len(Xr):,} curves, {meta.cls.value_counts().to_dict()}")
    res = {"epochs": EPOCHS, "batch": BATCH, "nbin": NBIN, "np": NP, "seed": SEED,
           "n_real": int(len(Xr)), "arms": {}, "matrix": {}}
    # the two synthetic TEST splits, so every model is scored on every set: a
    # set is hard to the degree that models score badly on it
    tests = {"real": (Xr, meta, raw)}
    for name, fn in (("calibrated", a.calibrated), ("naive", a.naive)):
        tests[name] = synth_test_set(O / fn, a.n_jobs)
        log(f"test split of {name}: {len(tests[name][0]):,} curves")
    for arm, fn in (("calibrated", a.calibrated), ("naive", a.naive)):
        X, y, is_tr, _ = synth_tensors(O / fn, a.n_jobs, a.max_per_class)
        log(f"{arm}: {is_tr.sum():,} train / {(~is_tr).sum():,} val curves from {fn}")
        net = train(X, y, is_tr, arm, torch, dev, log)
        res["matrix"][arm] = {}
        for tname, (Xt, mt, rt) in tests.items():
            d = score(predict(net, Xt, torch, dev), mt, rt, a.n_jobs)
            d.to_parquet(O / f"transfer_{arm}_on_{tname}_v6.parquet")
            if tname == "real":
                d.to_parquet(O / f"transfer_{arm}_v6.parquet")
                res["arms"][arm] = summary(d)
            sm = summary(d); sm["th_hat_med"] = float(d.th_hat.median()); sm["th_ref_med"] = float(d.th_ref.median())
            res["matrix"][arm][tname] = sm
            log(f"  model[{arm}] on {tname:10s}: hit {100 * sm['hit']:.1f}%  "
                f"theta(P_hat)/theta(P_true) {sm['ratio_med']:.3f}  theta(P_hat) {sm['th_hat_med']:.3f}")
        del X, net; torch.cuda.empty_cache() if dev == "cuda" else None
    res["paired_bootstrap"] = paired_bootstrap(pd.read_parquet(O / "transfer_calibrated_v6.parquet"),
                                               pd.read_parquet(O / "transfer_naive_v6.parquet"))
    res["paired_labelfree"] = paired_labelfree(pd.read_parquet(O / "transfer_calibrated_v6.parquet"),
                                               pd.read_parquet(O / "transfer_naive_v6.parquet"))
    res["seconds"] = time.time() - t0
    json.dump(res, open(O / a.out, "w"), indent=1)
    log(f"wrote {a.out}")


if __name__ == "__main__":
    main()
