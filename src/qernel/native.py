from __future__ import annotations

import ctypes
import os
import tempfile
import threading
from pathlib import Path
from typing import NamedTuple

import numpy as np

from . import _toolchain as tc
from ._toolchain import compiler as _compiler

EXPECTED_VERSION = 9
FUSED_MAX_N = 256  
MAX_GROUPS = 16
GRAM_MAX_N = 256  
BUCKET_MIN_ROWS = 1 << 17  
NORM_PAR_MIN_ELEMS = 8 << 20  
BUCKET_ROWS = 8

_SOURCE = Path(__file__).with_name("_native") / "qk.c"
_FLAG_SETS = (
    ["-O3", "-march=native", "-mprefer-vector-width=512", "-fopenmp", "-fno-math-errno", "-ffp-contract=fast"],
    ["-O3", "-march=native", "-fopenmp", "-fno-math-errno", "-ffp-contract=fast"],
    ["-O3", "-fopenmp", "-fno-math-errno"],
    ["-O3", "-fno-math-errno"], 
)

_lock = threading.Lock()
_state: dict = {"tried": False, "lib": None, "reason": "not tried yet", "path": None, "flags": None}
_enabled = os.environ.get("QERNEL_NATIVE", "1").strip().lower() not in ("0", "false", "off", "no")

def set_enabled(flag: bool) -> None:
    global _enabled
    _enabled = bool(flag)

def enabled() -> bool:
    return _enabled and _load() is not None

def _build(cc: str) -> tuple[Path | None, str]:
    cache = tc.Cache(cc, "qk", (_SOURCE,))
    if (hit := cache.find(_FLAG_SETS)) is not None:
        return hit
    last = ""
    for flags in _FLAG_SETS:
        with tempfile.TemporaryDirectory(dir=cache.dir) as tmp:
            built = Path(tmp) / "qk.so"
            err = tc.run(cc, [*flags, "-std=c99", "-shared", "-fPIC", str(_SOURCE), "-o", str(built)], timeout=120)
            if err is None:
                return cache.publish(built, flags)
            last = err
    return None, last

def _declare(lib: ctypes.CDLL) -> None:
    P, I64 = ctypes.c_void_p, ctypes.c_int64
    lib.qk_version.restype = ctypes.c_int
    lib.qk_max_threads.restype = ctypes.c_int
    lib.qk_set_threads.argtypes = [ctypes.c_int]
    for name in ("qk_row_norms_f32", "qk_row_norms_f64"):
        getattr(lib, name).argtypes = [P, I64, I64, I64, P]
        getattr(lib, name).restype = None
    for name in ("qk_row_norms_cumsum_f32", "qk_row_norms_cumsum_f64"):
        getattr(lib, name).argtypes = [P, I64, I64, I64, P, P]
        getattr(lib, name).restype = ctypes.c_int
    lib.qk_cumsum_f64.argtypes = [P, I64, P]
    lib.qk_cumsum_f64.restype = None
    lib.qk_cum_set_test.argtypes = [ctypes.c_int]
    lib.qk_cum_set_test.restype = None
    for name in ("qk_gather_f32", "qk_gather_f64"):
        getattr(lib, name).argtypes = [P, I64, I64, I64, P, I64, P, P]
        getattr(lib, name).restype = ctypes.c_int
    for name in ("qk_gram_atb_f32_f32", "qk_gram_atb_f32_f64"):
        getattr(lib, name).argtypes = [P, I64, I64, I64, P, I64, P, P]
        getattr(lib, name).restype = ctypes.c_int
    for name in ("qk_group_grams_f32", "qk_group_grams_f64"):
        getattr(lib, name).argtypes = [P, I64, I64, I64, P, I64, P, P, ctypes.c_int, P]
        getattr(lib, name).restype = ctypes.c_int
    for name in ("qk_project_normal_f32", "qk_project_normal_f64"):
        getattr(lib, name).argtypes = [P, I64, I64, I64, P, I64, P, P, P, ctypes.c_int, P, I64, I64, P, P]
        getattr(lib, name).restype = ctypes.c_int
    lib.qk_sample_rows.argtypes = [P, P, I64, P, I64, ctypes.c_double, P, P]
    lib.qk_sample_rows.restype = ctypes.c_int
    lib.qk_build_buckets.argtypes = [P, I64, I64, ctypes.c_double, P]
    lib.qk_build_buckets.restype = ctypes.c_int
    lib.qk_sample_rows_bucketed.argtypes = [P, P, I64, P, I64, ctypes.c_double, P, I64, ctypes.c_double, P, P]
    lib.qk_sample_rows_bucketed.restype = ctypes.c_int
    for name in ("qk_predict_f32", "qk_predict_f64"):
        getattr(lib, name).argtypes = [P, I64, I64, I64, P, I64, P, ctypes.c_int, P]
        getattr(lib, name).restype = ctypes.c_int

def _load() -> ctypes.CDLL | None:
    if _state["tried"]:
        return _state["lib"]
    with _lock:
        if _state["tried"]:
            return _state["lib"]
        _state["tried"] = True
        if os.environ.get("QERNEL_NATIVE", "1").strip().lower() in ("0", "false", "off", "no"):
            _state["reason"] = "disabled by QERNEL_NATIVE=0"
            return None
        if not _SOURCE.exists():
            _state["reason"] = f"source not found: {_SOURCE}"
            return None
        cc = _compiler()
        if cc is None:
            _state["reason"] = "no C compiler found (set CC, or install gcc or clang)"
            return None
        try:
            path, flags = _build(cc)
            if path is None:
                _state["reason"] = f"compile failed: {flags}"
                return None
            lib = tc.dlopen(path)
            _declare(lib)
            if lib.qk_version() != EXPECTED_VERSION:
                _state["reason"] = f"library version {lib.qk_version()} != {EXPECTED_VERSION}"
                return None
            if os.environ.get("QERNEL_THREADS"):
                lib.qk_set_threads(int(os.environ["QERNEL_THREADS"]))
        except Exception as e:  # noqa: BLE001
            _state["reason"] = f"{type(e).__name__}: {e}"
            return None
        _state.update(lib=lib, reason="ok", path=str(path), flags=flags)
        return lib

def status() -> dict:
    lib = _load()
    return {"available": lib is not None, "enabled": _enabled and lib is not None, "reason": _state["reason"],
            "path": _state["path"], "flags": _state["flags"], "threads": lib.qk_max_threads() if lib else 0}

def set_threads(n: int) -> None:
    lib = _load()
    if lib is not None:
        lib.qk_set_threads(int(n))

def _layout(a) -> tuple[int, int, int, int] | None:
    if not isinstance(a, np.ndarray) or a.ndim != 2 or a.dtype.type not in (np.float32, np.float64) or not a.dtype.isnative:
        return None
    m, n = a.shape
    it = a.itemsize
    s0, s1 = a.strides
    if m == 0 or n == 0 or s1 != it or s0 % it or (m > 1 and s0 < n * it) or not a.flags.aligned:
        return None
    return a.ctypes.data, m, n, s0 // it

def row_norms_sq(a) -> np.ndarray | None:
    if not _enabled:
        return None
    lib = _load()
    lay = _layout(a)
    if lib is None or lay is None:
        return None
    addr, m, n, lda = lay
    out = np.empty(m, dtype=np.float64)
    fn = lib.qk_row_norms_f32 if a.dtype == np.float32 else lib.qk_row_norms_f64
    fn(addr, m, n, lda, out.ctypes.data)
    return out

def row_norms_cumsum(a) -> tuple[np.ndarray, np.ndarray] | None:
    if not _enabled:
        return None
    lib = _load()
    lay = _layout(a)
    if lib is None or lay is None:
        return None
    addr, m, n, lda = lay
    norms = np.empty(m, dtype=np.float64)
    cdf = np.empty(m, dtype=np.float64)
    fn = lib.qk_row_norms_cumsum_f32 if a.dtype == np.float32 else lib.qk_row_norms_cumsum_f64
    return (norms, cdf) if fn(addr, m, n, lda, norms.ctypes.data, cdf.ctypes.data) == 0 else None

def _set_cum_test(flags: int) -> None:
    lib = _load()
    if lib is not None:
        lib.qk_cum_set_test(int(flags))

def cumsum(x) -> np.ndarray | None:
    if not _enabled:
        return None
    lib = _load()
    if lib is None or not _vec64(x) or len(x) < 1:
        return None
    out = np.empty(len(x), dtype=np.float64)
    lib.qk_cumsum_f64(x.ctypes.data, len(x), out.ctypes.data)
    return out

def gather(a, indices, scale=None) -> np.ndarray | None:
    if not _enabled:
        return None
    lib = _load()
    lay = _layout(a)
    if lib is None or lay is None:
        return None
    idx = np.asarray(indices)
    if idx.ndim != 1 or idx.dtype.kind not in "iu":
        return None
    idx = np.ascontiguousarray(idx, dtype=np.int64)
    sc = None
    if scale is not None:
        sc = np.ascontiguousarray(scale, dtype=np.float64)
        if sc.shape != idx.shape:
            return None
    addr, m, n, lda = lay
    out = np.empty((len(idx), n), dtype=np.float64)
    if len(idx) == 0:
        return out
    fn = lib.qk_gather_f32 if a.dtype == np.float32 else lib.qk_gather_f64
    rc = fn(addr, m, n, lda, idx.ctypes.data, len(idx), sc.ctypes.data if sc is not None else None, out.ctypes.data)
    return out if rc == 0 else None

def gram_atb(a, b) -> tuple[np.ndarray, np.ndarray] | None:
    if not _enabled:
        return None
    lib = _load()
    lay = _layout(a)
    if lib is None or lay is None or a.dtype != np.float32:
        return None
    addr, m, n, lda = lay
    if n > GRAM_MAX_N or not isinstance(b, np.ndarray) or b.ndim != 1 or len(b) != m or b.dtype.type not in (np.float32, np.float64) \
            or not b.dtype.isnative or b.strides[0] % b.itemsize or b.strides[0] <= 0 or not b.flags.aligned:
        return None
    g = np.empty((n, n), dtype=np.float64)
    c = np.empty(n, dtype=np.float64)
    fn = lib.qk_gram_atb_f32_f32 if b.dtype == np.float32 else lib.qk_gram_atb_f32_f64
    rc = fn(addr, m, n, lda, b.ctypes.data, b.strides[0] // b.itemsize, g.ctypes.data, c.ctypes.data)
    return (g, c) if rc == 0 else None

def _rows_ready(a):
    if not _enabled:
        return None
    lib = _load()
    lay = _layout(a)
    if lib is None or lay is None or lay[2] > FUSED_MAX_N:
        return None
    return (lib, *lay)

def _index_array(indices):
    idx = np.asarray(indices)
    if idx.ndim != 1 or idx.dtype.kind not in "iu":
        return None
    return np.ascontiguousarray(idx, dtype=np.int64)

def _vec(x, length, dtype=np.float64):
    x = np.asarray(x)
    return np.ascontiguousarray(x, dtype=dtype) if x.shape == (length,) else None

def fused_ready(a) -> bool:
    return _rows_ready(a) is not None

def group_grams(a, indices, weights, groups, ngrp) -> np.ndarray | None:
    rd = _rows_ready(a)
    idx = _index_array(indices)
    if rd is None or idx is None or not 1 <= ngrp <= MAX_GROUPS:
        return None
    lib, addr, m, n, lda = rd
    w, g = _vec(weights, len(idx)), _vec(groups, len(idx), np.uint8)
    if w is None or g is None or len(idx) == 0:
        return None
    out = np.empty((ngrp, n, n), dtype=np.float64)
    fn = lib.qk_group_grams_f32 if a.dtype == np.float32 else lib.qk_group_grams_f64
    rc = fn(addr, m, n, lda, idx.ctypes.data, len(idx), w.ctypes.data, g.ctypes.data, ngrp, out.ctypes.data)
    return out if rc == 0 else None

def project_normal(a, indices, weights, bw, groups, nshare, subspaces) -> tuple[np.ndarray, np.ndarray] | None:
    rd = _rows_ready(a)
    idx = _index_array(indices)
    v = np.asarray(subspaces)
    if rd is None or idx is None or v.ndim != 3 or v.shape[0] != 1 + nshare or not 0 <= nshare <= MAX_GROUPS:
        return None
    lib, addr, m, n, lda = rd
    k = v.shape[2]
    if v.shape[1] != n or k < 1:
        return None
    w, g, y = _vec(weights, len(idx)), _vec(groups, len(idx), np.uint8), _vec(bw, len(idx))
    if w is None or g is None or y is None or len(idx) == 0:
        return None
    kp = (k + 7) // 8 * 8
    vp = np.zeros((1 + nshare, n, kp), dtype=np.float64)
    vp[:, :, :k] = v
    ztz = np.empty((1 + nshare, kp, kp), dtype=np.float64)
    ztb = np.empty((1 + nshare, kp), dtype=np.float64)
    fn = lib.qk_project_normal_f32 if a.dtype == np.float32 else lib.qk_project_normal_f64
    rc = fn(addr, m, n, lda, idx.ctypes.data, len(idx), w.ctypes.data, y.ctypes.data, g.ctypes.data, nshare,
            vp.ctypes.data, k, kp, ztz.ctypes.data, ztb.ctypes.data)
    return (ztz[:, :k, :k].copy(), ztb[:, :k].copy()) if rc == 0 else None

def predict(a, indices, coefs) -> np.ndarray | None:
    rd = _rows_ready(a)
    idx = _index_array(indices)
    x = np.asarray(coefs)
    if rd is None or idx is None or x.ndim != 2 or len(idx) == 0:
        return None
    lib, addr, m, n, lda = rd
    if x.shape[0] != n or x.shape[1] < 1:
        return None
    xt = np.ascontiguousarray(x.T, dtype=np.float64)
    out = np.empty((len(idx), x.shape[1]), dtype=np.float64)
    fn = lib.qk_predict_f32 if a.dtype == np.float32 else lib.qk_predict_f64
    rc = fn(addr, m, n, lda, idx.ctypes.data, len(idx), xt.ctypes.data, x.shape[1], out.ctypes.data)
    return out if rc == 0 else None

class Buckets(NamedTuple):
    table: np.ndarray  
    scale: float

def _vec64(x) -> bool:
    return isinstance(x, np.ndarray) and x.dtype == np.float64 and x.ndim == 1 and x.flags.c_contiguous

def build_buckets(cdf, rows_per_bucket: int = BUCKET_ROWS) -> Buckets | None:
    if not _enabled:
        return None
    lib = _load()
    if lib is None or not _vec64(cdf) or not 1 <= len(cdf) < 1 << 32 or rows_per_bucket < 1:
        return None
    total = float(cdf[-1])
    nb = max(1, len(cdf) // int(rows_per_bucket))
    scale = nb / total if total > 0 and np.isfinite(total) else 0.0
    if not (scale > 0 and np.isfinite(scale)):
        return None
    table = np.empty(nb + 1, dtype=np.uint32)
    rc = lib.qk_build_buckets(cdf.ctypes.data, len(cdf), nb, scale, table.ctypes.data)
    return Buckets(table, scale) if rc == 0 else None

def sample_rows(cdf, norms, u, fro_sq, buckets: Buckets | None = None) -> tuple[np.ndarray, np.ndarray] | None:
    if not _enabled:
        return None
    lib = _load()
    if lib is None:
        return None
    if not (_vec64(cdf) and _vec64(norms) and _vec64(u)) or len(cdf) != len(norms) or len(cdf) < 1 or not np.isfinite(fro_sq):
        return None
    idx = np.empty(len(u), dtype=np.int64)
    prob = np.empty(len(u), dtype=np.float64)
    if buckets is not None:
        table = buckets.table
        if (not isinstance(table, np.ndarray) or table.dtype != np.uint32 or table.ndim != 1 or len(table) < 2
                or not table.flags.c_contiguous or table[0] != 0 or table[-1] != len(cdf)
                or not (buckets.scale > 0 and np.isfinite(buckets.scale))):
            return None
        rc = lib.qk_sample_rows_bucketed(cdf.ctypes.data, norms.ctypes.data, len(cdf), table.ctypes.data, len(table) - 1,
                                         float(buckets.scale), u.ctypes.data, len(u), float(fro_sq), idx.ctypes.data,
                                         prob.ctypes.data)
    else:
        rc = lib.qk_sample_rows(cdf.ctypes.data, norms.ctypes.data, len(cdf), u.ctypes.data, len(u), float(fro_sq),
                                idx.ctypes.data, prob.ctypes.data)
    return (idx, prob) if rc == 0 else None
