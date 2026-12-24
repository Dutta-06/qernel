from __future__ import annotations

import ctypes
import os
import threading
from pathlib import Path

import numpy as np

from . import _toolchain as tc
from . import native

EXPECTED_VERSION = 2

_NATIVE = Path(__file__).with_name("_native")
_KERNELS = _NATIVE / "qk.c"
_CORE = _NATIVE / "core" / "src" / "qernel.c"
_HEADERS = (_NATIVE / "core" / "src" / "qk.h", _NATIVE / "core" / "include" / "qernel.h")

_FLAG_SETS = (
    ["-O3", "-march=native", "-mprefer-vector-width=512", "-fopenmp", "-fno-math-errno", "-ffp-contract=fast"],
    ["-O3", "-march=native", "-fopenmp", "-fno-math-errno", "-ffp-contract=fast"],
    ["-O3", "-fopenmp", "-fno-math-errno", "-ffp-contract=fast"],
    ["-O3", "-fno-math-errno", "-ffp-contract=fast"],
)
_BLAS_LIBS = (["-lopenblas"], ["-l:libopenblas.so.0"], ["-llapack", "-lblas"], ["-lmkl_rt"])

_I64, _F64 = ctypes.c_int64, ctypes.c_double
_P = ctypes.c_void_p

_lock = threading.Lock()
_state: dict = {"tried": False, "lib": None, "reason": "not tried yet", "path": None, "flags": None}
_enabled = os.environ.get("QERNEL_CORE", "1").strip().lower() not in ("0", "false", "off", "no")


class CoreUnavailable(RuntimeError):
    pass


class Matrix(ctypes.Structure):
    _fields_ = [("data", _P), ("m", _I64), ("n", _I64), ("lda", _I64), ("dtype", ctypes.c_int)]


class Rng(ctypes.Structure):
    _fields_ = [("s", ctypes.c_uint64 * 4)]


class Check(ctypes.Structure):
    _fields_ = [("spread", _F64), ("spread_se", _F64), ("rel_residual", _F64), ("excess", _F64), ("excess_se", _F64),
                ("loss_sd", _F64), ("shrink", ctypes.c_int), ("splits", ctypes.c_int), ("val_draws", _I64),
                ("route", ctypes.c_int)]


class Opts(ctypes.Structure):
    _fields_ = [("solve_rows", _I64), ("val_rows", _I64), ("shrink", ctypes.c_int), ("splits", ctypes.c_int),
                ("ridge", _F64), ("method", ctypes.c_int), ("allow_fused", ctypes.c_int), ("profile", _P),
                ("block_rows", _I64), ("min_draws", _I64)]


STAGES = ("draw", "gram", "eigh", "project", "solve", "plain", "validate", "check")
METHOD = {"auto": 0, "exact": 1, "iterative": 2}
ERR_ZERO = -5


def _build(cc: str) -> tuple[Path | None, str]:
    cache = tc.Cache(cc, "qernel", (_KERNELS, _CORE, *_HEADERS))
    jobs = [(_KERNELS, ["-DQK_QUERY_PAR=1", "-std=c99", "-fPIC"]), (_CORE, ["-std=gnu11", "-fPIC"])]
    return tc.build_linked(cc, cache, _FLAG_SETS, _BLAS_LIBS, jobs)


def _declare(lib: ctypes.CDLL) -> ctypes.CDLL:
    lib.qn_version.restype = ctypes.c_int
    lib.qn_sampler_new.argtypes = [ctypes.POINTER(Matrix), ctypes.POINTER(_P)]
    lib.qn_sampler_free.argtypes = [_P]
    lib.qn_sampler_fro_sq.argtypes = [_P]
    lib.qn_sampler_fro_sq.restype = _F64
    lib.qn_rng_seed.argtypes = [ctypes.POINTER(Rng), ctypes.c_uint64]
    lib.qn_query_opts_default.argtypes = [ctypes.POINTER(Opts)]
    lib.qn_query.argtypes = [_P, _P, _I64, _I64, ctypes.POINTER(Opts), ctypes.POINTER(Rng), _P, ctypes.POINTER(Check)]
    lib.qn_solve_exact.argtypes = [ctypes.POINTER(Matrix), _P, _I64, _F64, _P]
    lib.qn_check_trusted.argtypes = [ctypes.POINTER(Check), _F64, _F64, _F64]
    lib.qn_check_loss_upper.argtypes = [ctypes.POINTER(Check), _F64]
    lib.qn_check_loss_upper.restype = _F64
    lib.qn_check_rows_needed.argtypes = [ctypes.POINTER(Check), _I64, _F64, _F64, _F64, _F64]
    lib.qn_check_rows_needed.restype = _I64
    lib.qn_set_threads.argtypes = [ctypes.c_int]
    lib.qn_max_threads.restype = ctypes.c_int
    for name in ("qn_blas_enter", "qn_blas_leave"):
        if hasattr(lib, name):
            getattr(lib, name).restype = None
    if hasattr(lib, "qn_blas_share"):
        lib.qn_blas_share.argtypes = [_P, _P]
        lib.qn_blas_share.restype = None
    lib.qn_io_block_rows.argtypes = [ctypes.POINTER(Matrix)]
    lib.qn_io_block_rows.restype = _I64
    lib.qn_effective_block.argtypes = [_I64, _I64, _I64]
    lib.qn_effective_block.restype = _I64
    lib.qn_block_capacity.argtypes = [_I64, _I64, _I64]
    lib.qn_block_capacity.restype = _I64
    lib.qn_sample_blocks.argtypes = [_P, _I64, _I64, _I64, ctypes.POINTER(Rng), _P, _P, _P, ctypes.POINTER(_I64),
                                     ctypes.POINTER(_I64)]
    return lib


def _open(path: Path | str) -> ctypes.CDLL:
    lib = _declare(tc.dlopen(Path(path)))
    if lib.qn_version() != EXPECTED_VERSION:
        raise CoreUnavailable(f"{path} is version {lib.qn_version()}, this package needs {EXPECTED_VERSION}")
    if os.environ.get("QERNEL_THREADS"):
        lib.qn_set_threads(int(os.environ["QERNEL_THREADS"]))
    tc.share_blas_guard(lib, "qn")
    return lib


def _load() -> ctypes.CDLL | None:
    if _state["tried"]:
        return _state["lib"]
    with _lock:
        if _state["tried"]:
            return _state["lib"]
        _state["tried"] = True
        try:
            override = os.environ.get("QERNEL_C_LIB")
            if override:
                path, flags = Path(override), "QERNEL_C_LIB"
            else:
                cc = tc.compiler()
                if cc is None:
                    _state["reason"] = "no C compiler found (set CC)"
                    return None
                path, flags = _build(cc)
                if path is None:
                    _state["reason"] = f"build failed: {flags}"
                    return None
            lib = _open(path)
        except Exception as e:  # noqa: BLE001
            _state["reason"] = f"{type(e).__name__}: {e}"
            return None
        _state.update(lib=lib, reason="ok", path=str(path), flags=flags)
        return lib


def use_library(path: Path | str) -> None:
    with _lock:
        lib = _open(path)
        _state.update(tried=True, lib=lib, reason="ok", path=str(path), flags="use_library")


class _Lib:

    def __getattr__(self, name: str):
        lib = _load()
        if lib is None:
            raise CoreUnavailable(_state["reason"])
        return getattr(lib, name)


LIB = _Lib()


def status() -> dict:
    lib = _load()
    return {"available": lib is not None, "enabled": enabled(), "reason": _state["reason"], "path": _state["path"],
            "flags": _state["flags"], "threads": lib.qn_max_threads() if lib else 0}


def available() -> bool:
    return _load() is not None


def set_enabled(flag: bool) -> None:
    global _enabled
    _enabled = bool(flag)


def enabled() -> bool:
    return _enabled and native._enabled and _load() is not None


def set_threads(n: int) -> None:
    lib = _load()
    if lib is not None:
        lib.qn_set_threads(int(n))


def supported(a) -> bool:
    return (isinstance(a, np.ndarray) and a.ndim == 2 and a.dtype.type in (np.float32, np.float64) and a.dtype.isnative
            and a.shape[0] >= 1 and a.shape[1] >= 1 and a.strides[1] == a.itemsize and a.strides[0] % a.itemsize == 0
            and a.strides[0] // a.itemsize >= a.shape[1] and bool(a.flags.aligned))


def matrix(a: np.ndarray) -> Matrix:
    if not supported(a):
        raise ValueError("need a row-major float32 or float64 matrix")
    return Matrix(a.ctypes.data, a.shape[0], a.shape[1], a.strides[0] // a.itemsize, 0 if a.dtype == np.float32 else 1)


def target(b, m: int) -> np.ndarray | None:
    if not target_ok(b, m):
        return None
    if b.dtype == np.float64 and b.flags.c_contiguous and b.dtype.isnative and b.flags.aligned:
        return b
    return np.ascontiguousarray(b, dtype=np.float64)


def target_ok(b, m: int) -> bool:
    if not isinstance(b, np.ndarray) or b.ndim != 1 or b.shape[0] != m:
        return False
    return (b.dtype == np.float64 and b.flags.c_contiguous and b.dtype.isnative and bool(b.flags.aligned)) or not isinstance(b, np.memmap)


def io_block_rows(a: np.ndarray) -> int:
    return int(LIB.qn_io_block_rows(ctypes.byref(matrix(a))))


def effective_block(block_rows: int, count: int, min_draws: int = 0) -> int:
    return int(LIB.qn_effective_block(block_rows, count, min_draws))


def solve_exact(a: np.ndarray, b: np.ndarray, k: int, ridge: float = 0.0) -> np.ndarray:
    mat, x = matrix(a), np.empty(a.shape[1])
    b = np.ascontiguousarray(b, dtype=np.float64)
    rc = LIB.qn_solve_exact(ctypes.byref(mat), b.ctypes.data, k, ridge, x.ctypes.data)
    if rc:
        raise RuntimeError(f"qn_solve_exact failed: {rc}")
    return x


def make_rng(seed: int | None = None) -> Rng:
    if seed is None:
        seed = int(np.random.SeedSequence().generate_state(1, dtype=np.uint64)[0])
    rng = Rng()
    LIB.qn_rng_seed(ctypes.byref(rng), ctypes.c_uint64(int(seed) & 0xFFFFFFFFFFFFFFFF))
    return rng


class Sampler:

    def __init__(self, a: np.ndarray):
        self.a, self._mat, self._h = a, matrix(a), _P()
        rc = LIB.qn_sampler_new(ctypes.byref(self._mat), ctypes.byref(self._h))
        if rc == ERR_ZERO:
            raise ValueError("matrix is all zeros; nothing to sample")
        if rc:
            raise RuntimeError(f"qn_sampler_new failed: {rc}")

    def __del__(self):
        h = getattr(self, "_h", None)
        if h:
            LIB.qn_sampler_free(h)
            self._h = None

    @property
    def fro_sq(self) -> float:
        return LIB.qn_sampler_fro_sq(self._h)

    def block_size(self, block_rows: int | str) -> int:
        if block_rows == "auto":
            return io_block_rows(self.a) if isinstance(self.a, np.memmap) else 1
        return int(block_rows)

    def sample_blocks(self, count: int, seed: int = 0, *, block_rows: int | str = "auto", min_draws: int = 0):
        block_rows = self.block_size(block_rows)
        cap = int(LIB.qn_block_capacity(count, block_rows, min_draws))
        idx, prob = np.empty(cap, dtype=np.int64), np.empty(cap)
        starts = np.empty(cap + 1, dtype=np.int64)
        rng, rows, draws = make_rng(seed), _I64(), _I64()
        rc = LIB.qn_sample_blocks(self._h, count, block_rows, min_draws, ctypes.byref(rng), idx.ctypes.data, prob.ctypes.data,
                                  starts.ctypes.data, ctypes.byref(rows), ctypes.byref(draws))
        if rc:
            raise RuntimeError(f"qn_sample_blocks failed: {rc}")
        return idx[: rows.value], prob[: rows.value], starts[: draws.value + 1]

    def query(self, b: np.ndarray, k: int, rows: int, seed: int = 0, *, ridge: float = 0.0, solve_rows: int = 0,
              val_rows: int = 0, shrink: int = 4, splits: int = 4, method: str = "auto", fused: bool = True,
              profile: bool = False, block_rows: int | str = 0, min_draws: int = 0, rng: Rng | None = None):
        b = np.ascontiguousarray(b, dtype=np.float64)
        ck, x, o = Check(), np.empty(self.a.shape[1]), Opts()
        if rng is None:
            rng = make_rng(seed)
        LIB.qn_query_opts_default(ctypes.byref(o))
        o.solve_rows, o.val_rows, o.shrink, o.splits, o.ridge = solve_rows, val_rows, shrink, splits, ridge
        o.method, o.allow_fused = METHOD[method], int(fused)
        o.block_rows, o.min_draws = self.block_size(block_rows), min_draws
        if profile:
            stage = (_F64 * len(STAGES))()
            o.profile = ctypes.cast(stage, _P)
        rc = LIB.qn_query(self._h, b.ctypes.data, k, rows, ctypes.byref(o), ctypes.byref(rng), x.ctypes.data, ctypes.byref(ck))
        if rc:
            raise RuntimeError(f"qn_query failed: {rc}")
        return x, ck, (dict(zip(STAGES, stage, strict=True)) if profile else None)


def trusted(ck: Check, tol: float = 0.01, z: float = 2.0, loss_tol: float | None = 0.03) -> bool:
    return bool(LIB.qn_check_trusted(ctypes.byref(ck), tol, z, -1.0 if loss_tol is None else loss_tol))


class CoreCheck:

    __slots__ = ("_c",)

    def __init__(self, c: Check):
        self._c = c

    spread = property(lambda s: s._c.spread)
    spread_se = property(lambda s: s._c.spread_se)
    rel_residual = property(lambda s: s._c.rel_residual)
    excess = property(lambda s: s._c.excess)
    excess_se = property(lambda s: s._c.excess_se)
    loss_sd = property(lambda s: s._c.loss_sd)
    shrink = property(lambda s: s._c.shrink)
    splits = property(lambda s: s._c.splits)
    val_draws = property(lambda s: s._c.val_draws)
    method = property(lambda s: "iterative" if s._c.route == 1 else "exact")

    def loss_upper(self, z: float = 2.0) -> float:
        return float(LIB.qn_check_loss_upper(ctypes.byref(self._c), z))

    def trusted(self, tol: float = 0.01, z: float = 2.0, loss_tol: float | None = None) -> bool:
        return trusted(self._c, tol, z, loss_tol)

    def rows_needed(self, rows: int, tol: float = 0.01, z: float = 2.0, margin: float = 1.25,
                    loss_tol: float | None = None) -> int:
        return int(LIB.qn_check_rows_needed(ctypes.byref(self._c), rows, tol, z, margin, -1.0 if loss_tol is None else loss_tol))


class CoreSampler(Sampler):

    def __init__(self, a: np.ndarray, block_rows: int | str = "auto", min_draws: int = 64):
        if int(min_draws) < 1:
            raise ValueError("block_rows and min_draws must be >= 1")
        super().__init__(a)
        self.block_rows, self.min_draws = self.block_size(block_rows), int(min_draws)
        if self.block_rows < 1:
            raise ValueError("block_rows and min_draws must be >= 1")

    @property
    def shape(self) -> tuple[int, int]:
        return self.a.shape

    def effective_block_rows(self, count: int) -> int:
        return effective_block(self.block_rows, count, self.min_draws)

    def solve(self, b: np.ndarray, k: int, rows: int, rng: Rng, *, ridge: float = 0.0, val_rows: int = 0):
        x, ck, _ = self.query(b, k, rows, rng=rng, ridge=ridge, val_rows=val_rows, block_rows=self.block_rows,
                              min_draws=self.min_draws)
        return x, CoreCheck(ck)


def make_sampler(a: np.ndarray, block_rows: int | str = "auto", min_draws: int = 64):
    if enabled() and supported(a):
        return CoreSampler(a, block_rows, min_draws)
    from .sampling import NormSampler

    return NormSampler(a, block_rows=block_rows, min_draws=min_draws)
