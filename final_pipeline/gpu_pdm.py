"""GPU recovery search: `calibrate.best_ratio` for a batch of curves.

The recovery search is 97-98% of a short-period curve's cost in calibration
and resynthesis (4,436 trial periods x 96 bin origins on a 0.05 d delta Scuti
window: 1.4 s of CPU).  `gpu_pdm.cu` evaluates the same origin-averaged theta
on the same trial grid with the same phase arithmetic, so the argmin -- and
hence `P_hat / P` -- is the CPU's, not an approximation of it.  The only
difference is summation order, which the kernel removes by accumulating in
64-bit fixed point; `tests/test_gpu_pdm.py` pins the parity.

The kernel is compiled by nvcc into a standalone shared object with the CUDA
runtime linked statically and driven through ctypes on torch's stream, so it is
independent of the CUDA version torch was built against.
"""
from __future__ import annotations

import ctypes
import hashlib
import os
import shutil
import subprocess
import threading
from pathlib import Path

import numpy as np

from . import calibrate as C
from . import pdm

_SRC = Path(__file__).with_name("gpu_pdm.cu")
_LIB = None
_LOCK = threading.Lock()
CHUNK = 16                      # trial periods per CUDA block


def _nvcc():
    for c in (os.environ.get("NVCC"), shutil.which("nvcc"),
              "/usr/local/cuda/bin/nvcc"):
        if c and Path(c).exists():
            return c
    raise RuntimeError("nvcc not found; set $NVCC")


def _lib():
    global _LIB
    with _LOCK:
        if _LIB is not None:
            return _LIB
        flags = ["-O3", "-std=c++17", "-arch=sm_89", "-Xcompiler", "-fPIC",
                 "-shared", "-cudart", "static"]
        src = _SRC.read_bytes()
        tag = hashlib.sha256(src + repr(flags).encode()).hexdigest()[:16]
        cache = Path(os.environ.get("TESSDATAGEN_GPU_CACHE",
                                    Path.home() / ".cache" / "tessdatagen_gpu"))
        cache.mkdir(parents=True, exist_ok=True)
        so = cache / f"gpu_pdm_{tag}.so"
        if not so.exists():
            tmp = so.with_suffix(f".{os.getpid()}.tmp")
            r = subprocess.run([_nvcc(), *flags, "-o", str(tmp), str(_SRC)],
                               capture_output=True, text=True)
            if r.returncode:
                raise RuntimeError("nvcc failed:\n" + r.stdout + r.stderr)
            os.replace(tmp, so)
        lib = ctypes.CDLL(str(so))
        lib.theta_avg_launch.restype = ctypes.c_int
        lib.theta_avg_launch.argtypes = [ctypes.c_void_p] * 12 + [
            ctypes.c_int, ctypes.c_void_p]
        _LIB = lib
        return lib


def _run_device(dev, idx, ts, ms, grids, out):
    import torch
    lib = _lib()
    with torch.cuda.device(dev):
        ns = np.array([ts[i].size for i in idx], np.int64)
        cst = np.concatenate([[0], np.cumsum(ns)[:-1]]).astype(np.int64)
        tflat = np.concatenate([np.asarray(ts[i], np.float64) for i in idx])
        mq, isc, s2, var = [], [], [], []
        for i in idx:
            m = np.asarray(ms[i], np.float64)
            mc = m - m.mean()
            amax = float(np.abs(mc).max()) * mc.size + 1.0
            k = int(np.floor(62.0 - np.log2(amax)))
            sc = 2.0 ** k
            mq.append(np.rint(mc * sc).astype(np.int64))
            isc.append(1.0 / sc)
            s2.append(float(np.sum(mc * mc)))
            var.append(float(m.var()))
        mq = np.concatenate(mq)
        pflat = np.concatenate([grids[i] for i in idx]).astype(np.float64)
        pst = np.concatenate([[0], np.cumsum([grids[i].size for i in idx])[:-1]])
        tc, tp0, tnp = [], [], []
        for j, i in enumerate(idx):
            g = grids[i].size
            for a in range(0, g, CHUNK):
                tc.append(j)
                tp0.append(int(pst[j]) + a)
                tnp.append(min(CHUNK, g - a))
        d = lambda x, dt: torch.as_tensor(np.ascontiguousarray(x, dt),
                                          device=f"cuda:{dev}")
        T = [d(tflat, np.float64), d(mq, np.int64), d(cst, np.int64),
             d(ns.astype(np.int32), np.int32), d(isc, np.float64),
             d(s2, np.float64), d(var, np.float64), d(pflat, np.float64),
             d(tc, np.int32), d(tp0, np.int32), d(tnp, np.int32)]
        o = torch.empty(pflat.size, dtype=torch.float64, device=f"cuda:{dev}")
        stream = torch.cuda.current_stream().cuda_stream
        rc = lib.theta_avg_launch(*[x.data_ptr() for x in T], o.data_ptr(),
                                  len(tc), ctypes.c_void_p(stream))
        if rc:
            raise RuntimeError(f"theta_avg_launch failed ({rc})")
        th = o.cpu().numpy()
    for j, i in enumerate(idx):
        out[i] = th[pst[j]:pst[j] + grids[i].size]


def devices():
    import torch
    env = os.environ.get("TESSDATAGEN_GPUS")
    if env is not None:
        return [int(x) for x in env.split(",") if x.strip()]
    return list(range(torch.cuda.device_count()))


def theta_grids(ts, ms, grids, devs=None):
    """`pdm.theta_grid(t, m, grid)` for every curve of a batch, on the GPUs.

    Curves with no trial period or no variance come back as all-nan arrays, as
    on the CPU.  The batch is split between devices by work (cadences x trial
    periods) so they finish together.
    """
    devs = devices() if devs is None else list(devs)
    grids = [np.asarray(g, np.float64) for g in grids]
    out = [np.full(g.size, np.nan) for g in grids]
    keep = [i for i, (m, g) in enumerate(zip(ms, grids))
            if g.size and np.asarray(m).var() > 0]
    if not keep:
        return out
    w = np.array([ts[i].size * grids[i].size for i in keep], float)
    cut = np.searchsorted(np.cumsum(w) / w.sum(),
                          np.arange(1, len(devs)) / len(devs))
    parts = np.split(np.array(keep), cut)
    errs = []

    def work(dv, p):
        try:
            _run_device(dv, p, ts, ms, grids, out)
        except BaseException as e:            # surfaced below, never swallowed
            errs.append(e)

    th = [threading.Thread(target=work, args=(dv, list(p)))
          for dv, p in zip(devs, parts) if len(p)]
    for x in th:
        x.start()
    for x in th:
        x.join()
    if errs:
        raise errs[0]
    return out


def measure(ts, ms, Ps, devs=None):
    """The two fold statistics of the calibration for a batch, in one launch:
    `calibrate.best_ratio` (P_hat / P on the recovery grid) and
    `calibrate.theta_refined_like` (theta-bar minimised over the 81-point snap
    grid).  Returns `(ratio, theta_snap)` arrays."""
    rg, sg = [], []
    for t, m, P in zip(ts, ms, Ps):
        ok = np.isfinite(P) and P > 0 and np.asarray(m).var() > 0
        T = float(t[-1] - t[0])
        rg.append(C.recovery_grid(P, T) if ok else np.zeros(0))
        sg.append(pdm.refine_grid(P, T) if ok and T > 0 else np.zeros(0))
    th = theta_grids(ts, ms, [np.concatenate([a, b]) for a, b in zip(rg, sg)],
                     devs)
    ratio = np.full(len(ts), np.nan)
    snap = np.full(len(ts), np.nan)
    for i, (a, b, v) in enumerate(zip(rg, sg, th)):
        vr, vs = v[:a.size], v[a.size:]
        if np.isfinite(vr).any():
            ratio[i] = float(a[int(np.nanargmin(vr))] / Ps[i])
        if np.isfinite(vs).any():
            snap[i] = float(np.nanmin(vs))
    return ratio, snap


def best_ratios(ts, ms, Ps, devs=None):
    """`calibrate.best_ratio` for every curve of a batch."""
    return measure(ts, ms, Ps, devs)[0]


def pipelined(ex, fn, jobs, group=4000, chunksize=8):
    """`ex.map(fn, jobs)` in groups, one group ahead.

    Yields `(jobs_g, results_g)`.  While the caller measures group g on the GPUs
    the pool is already painting group g + 1, and at most two groups of painted
    curves are ever held in memory.
    """
    groups = [jobs[i:i + group] for i in range(0, len(jobs), group)]
    if not groups:
        return
    nxt = ex.map(fn, groups[0], chunksize=chunksize)
    for gi, g in enumerate(groups):
        cur = list(nxt)
        if gi + 1 < len(groups):
            nxt = ex.map(fn, groups[gi + 1], chunksize=chunksize)
        yield g, cur
