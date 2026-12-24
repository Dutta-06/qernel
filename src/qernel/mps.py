from __future__ import annotations

import contextlib
import ctypes
import os
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import _toolchain as tc
from .core import _BLAS_LIBS, _FLAG_SETS
from .quantum import MAX_DENSE_QUBITS, PAULI, Circuit, entropy_from_schmidt

EXPECTED_VERSION = 1
MAX_STATEVECTOR_QUBITS = MAX_DENSE_QUBITS
_SRC = Path(__file__).with_name("_native") / "qmps.c"

_P, _I32, _I64, _F64 = ctypes.c_void_p, ctypes.c_int32, ctypes.c_int64, ctypes.c_double
_lock = threading.Lock()
_state: dict = {"tried": False, "lib": None, "reason": "not tried yet", "path": None, "flags": None}
_ERRORS = {-2: "out of memory", -3: "invalid argument", -8: "LAPACK did not converge"}


class MPSUnavailable(RuntimeError):
    pass


class _Info(ctypes.Structure):
    _fields_ = [("eps_sum", _F64), ("err_dist", _F64), ("max_eps", _F64), ("cutoff", _F64), ("fid_est", _F64),
                ("n_trunc", _I64), ("n_gate1", _I64), ("n_gate2", _I64),
                ("n", _I32), ("max_bond", _I32), ("center", _I32), ("bond_max", _I32)]


def _build(cc: str) -> tuple[Path | None, str]:
    return tc.build_linked(cc, tc.Cache(cc, "qmps", (_SRC,)), _FLAG_SETS, _BLAS_LIBS, [(_SRC, ["-std=gnu11", "-fPIC"])])


def _declare(lib: ctypes.CDLL) -> ctypes.CDLL:
    c_int, c_u64 = ctypes.c_int, ctypes.c_uint64
    lib.qm_version.restype = c_int
    lib.qm_new.argtypes = [c_int, c_int, _F64]
    lib.qm_new.restype = _P
    lib.qm_free.argtypes = [_P]
    lib.qm_clone.argtypes = [_P]
    lib.qm_clone.restype = _P
    lib.qm_info_get.argtypes = [_P, ctypes.POINTER(_Info), _P]
    lib.qm_gate1.argtypes = [_P, c_int, _P]
    lib.qm_gate2.argtypes = [_P, c_int, c_int, _P]
    lib.qm_run.argtypes = [_P, c_int, _P, _P, _P]
    lib.qm_amplitude.argtypes = [_P, _P, _P]
    lib.qm_overlap.argtypes = [_P, _P, _P]
    lib.qm_expect.argtypes = [_P, c_int, _P, _P, _P]
    lib.qm_schmidt.argtypes = [_P, c_int, _P, c_int]
    lib.qm_sample.argtypes = [_P, _I64, c_u64, _P]
    lib.qm_statevector.argtypes = [_P, _P]
    lib.qm_fidelity_matrix.argtypes = [c_int, _P, c_int, _P, c_int, _P]
    lib.qm_run_batch.argtypes = [c_int, c_int, c_int, _F64, c_int, _P, _P, _P, ctypes.c_long, _P]
    lib.qm_set_threads.argtypes = [c_int]
    lib.qm_max_threads.restype = c_int
    for name in ("qm_blas_enter", "qm_blas_leave"):
        if hasattr(lib, name):
            getattr(lib, name).restype = None
    if hasattr(lib, "qm_blas_share"):
        lib.qm_blas_share.argtypes = [_P, _P]
        lib.qm_blas_share.restype = None
    for name in ("qm_gate1", "qm_gate2", "qm_run", "qm_amplitude", "qm_overlap", "qm_expect", "qm_schmidt", "qm_sample",
                 "qm_statevector", "qm_fidelity_matrix", "qm_run_batch", "qm_info_get"):
        getattr(lib, name).restype = c_int
    return lib


def _open(path: Path | str) -> ctypes.CDLL:
    lib = _declare(tc.dlopen(Path(path)))
    if lib.qm_version() != EXPECTED_VERSION:
        raise MPSUnavailable(f"{path} is version {lib.qm_version()}, this package needs {EXPECTED_VERSION}")
    if os.environ.get("QERNEL_THREADS"):
        lib.qm_set_threads(int(os.environ["QERNEL_THREADS"]))
    tc.share_blas_guard(lib, "qm")
    return lib


def _load() -> ctypes.CDLL:
    if _state["tried"]:
        if _state["lib"] is None:
            raise MPSUnavailable(_state["reason"])
        return _state["lib"]
    with _lock:
        if not _state["tried"]:
            _state["tried"] = True
            try:
                override = os.environ.get("QERNEL_QMPS_LIB")
                if override:
                    path, flags = Path(override), "QERNEL_QMPS_LIB"
                else:
                    cc = tc.compiler()
                    if cc is None:
                        raise MPSUnavailable("no C compiler found (set CC)")
                    path, flags = _build(cc)
                    if path is None:
                        raise MPSUnavailable(f"build failed: {flags}")
                _state.update(lib=_open(path), reason="ok", path=str(path), flags=flags)
            except Exception as e:  # noqa: BLE001
                _state["reason"] = f"{type(e).__name__}: {e}"
    if _state["lib"] is None:
        raise MPSUnavailable(_state["reason"])
    return _state["lib"]


def status() -> dict:
    with contextlib.suppress(MPSUnavailable):
        _load()
    return {"available": _state["lib"] is not None, "reason": _state["reason"], "path": _state["path"], "flags": _state["flags"]}


def set_threads(t: int) -> None:
    _load().qm_set_threads(int(t))


def _check(rc: int, what: str) -> int:
    if rc < 0:
        raise RuntimeError(f"{what}: {_ERRORS.get(rc, f'error {rc}')}")
    return rc


def _ptr(a: np.ndarray) -> int:
    return a.ctypes.data


def _c128(a) -> np.ndarray:
    return np.ascontiguousarray(a, dtype=np.complex128)


@dataclass(frozen=True)
class StateInfo:
    n: int
    max_bond: int
    cutoff: float
    bonds: tuple[int, ...]
    center: int
    gates1: int
    gates2: int
    truncations: int
    truncation_weight: float
    max_truncation_weight: float
    fidelity_estimate: float
    error_distance: float

    @property
    def bond_max(self) -> int:
        return max(self.bonds)

    @property
    def fidelity_lower_bound(self) -> float:
        d = self.error_distance
        return (1.0 - 0.5 * d * d) ** 2 if d <= 2.0**0.5 else 0.0


class MPS:

    def __init__(self, n: int, max_bond: int = 64, cutoff: float = 1e-20, *, _handle: int | None = None):
        self._lib = _load()
        self.n, self.max_bond, self.cutoff = int(n), int(max_bond), float(cutoff)
        if _handle is None:
            _handle = self._lib.qm_new(self.n, self.max_bond, self.cutoff)
            if not _handle:
                raise ValueError(f"cannot make a state of n={n}, max_bond={max_bond}, cutoff={cutoff}")
        self._h = _handle


    def close(self) -> None:
        h, self._h = getattr(self, "_h", None), None
        if h:
            self._lib.qm_free(h)

    def __del__(self):
        with contextlib.suppress(Exception):
            self.close()

    def __enter__(self) -> MPS:  # noqa: PYI034
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def _handle(self) -> int:
        if not self._h:
            raise ValueError("this MPS has been closed")
        return self._h

    def copy(self) -> MPS:
        h = self._lib.qm_clone(self._handle())
        if not h:
            raise MemoryError("cannot copy the state")
        return MPS(self.n, self.max_bond, self.cutoff, _handle=h)

    def __repr__(self) -> str:
        i = self.info()
        return f"MPS(n={self.n}, bond_max={i.bond_max}/{self.max_bond}, fidelity_estimate={i.fidelity_estimate:.6f})"


    def gate1(self, u: np.ndarray, q: int) -> MPS:
        u = _c128(u)
        if u.shape != (2, 2):
            raise ValueError("a one-qubit gate is a 2 x 2 matrix")
        _check(self._lib.qm_gate1(self._handle(), int(q), _ptr(u)), "gate1")
        return self

    def gate2(self, u: np.ndarray, q1: int, q2: int) -> MPS:
        u = _c128(u)
        if u.shape != (4, 4):
            raise ValueError("a two-qubit gate is a 4 x 4 matrix")
        _check(self._lib.qm_gate2(self._handle(), int(q1), int(q2), _ptr(u)), "gate2")
        return self

    def run(self, circuit: Circuit) -> MPS:
        if circuit.n != self.n:
            raise ValueError(f"the circuit has {circuit.n} qubits, the state {self.n}")
        qa, qb, mats = circuit.compile()
        _check(self._lib.qm_run(self._handle(), len(qa), _ptr(qa), _ptr(qb), _ptr(mats)), "run")
        return self


    def info(self) -> StateInfo:
        raw, bonds = _Info(), np.zeros(self.n + 1, dtype=np.int32)
        _check(self._lib.qm_info_get(self._handle(), ctypes.byref(raw), _ptr(bonds)), "info")
        return StateInfo(n=raw.n, max_bond=raw.max_bond, cutoff=raw.cutoff, bonds=tuple(bonds.tolist()), center=raw.center,
                         gates1=raw.n_gate1, gates2=raw.n_gate2, truncations=raw.n_trunc, truncation_weight=raw.eps_sum,
                         max_truncation_weight=raw.max_eps, fidelity_estimate=raw.fid_est, error_distance=raw.err_dist)

    def amplitude(self, bits) -> complex:
        b = np.ascontiguousarray(bits, dtype=np.uint8)
        if b.shape != (self.n,) or b.max(initial=0) > 1:
            raise ValueError(f"expected {self.n} bits")
        out = np.zeros(1, dtype=np.complex128)
        _check(self._lib.qm_amplitude(self._handle(), _ptr(b), _ptr(out)), "amplitude")
        return complex(out[0])

    def statevector(self) -> np.ndarray:
        if self.n > MAX_STATEVECTOR_QUBITS:
            raise ValueError(f"{self.n} qubits is too many for a dense vector")
        out = np.zeros(2**self.n, dtype=np.complex128)
        _check(self._lib.qm_statevector(self._handle(), _ptr(out)), "statevector")
        return out

    def sample(self, shots: int, seed: int = 0) -> np.ndarray:
        out = np.zeros((int(shots), self.n), dtype=np.uint8)
        _check(self._lib.qm_sample(self._handle(), int(shots), int(seed) & (2**64 - 1), _ptr(out)), "sample")
        return out

    def expect(self, ops: dict[int, np.ndarray]) -> complex:
        sites = np.array(sorted(ops), dtype=np.int32)
        mats = _c128(np.stack([np.asarray(ops[int(q)]) for q in sites]))
        out = np.zeros(1, dtype=np.complex128)
        _check(self._lib.qm_expect(self._handle(), len(sites), _ptr(sites), _ptr(mats), _ptr(out)), "expect")
        return complex(out[0])

    def expect_pauli(self, paulis: str | dict[int, str]) -> float:
        items = (dict(enumerate(paulis)) if isinstance(paulis, str) else dict(paulis)).items()
        ops = {int(q): PAULI[p.upper()] for q, p in items if p.upper() != "I"}
        if not ops:
            return 1.0
        return float(self.expect(ops).real)

    def schmidt(self, cut: int) -> np.ndarray:
        if not 1 <= cut < self.n:
            raise ValueError(f"cut must be in 1..{self.n - 1}")
        cap = self.info().bond_max + 1
        out = np.zeros(cap, dtype=np.float64)
        w = _check(self._lib.qm_schmidt(self._handle(), int(cut), _ptr(out), cap), "schmidt")
        return out[:w].copy()

    def entropy(self, cut: int) -> float:
        return entropy_from_schmidt(self.schmidt(cut))

    def overlap(self, other: MPS) -> complex:
        if other.n != self.n:
            raise ValueError("the states have different numbers of qubits")
        out = np.zeros(1, dtype=np.complex128)
        _check(self._lib.qm_overlap(self._handle(), other._handle(), _ptr(out)), "overlap")
        return complex(out[0])

    def fidelity(self, other: MPS) -> float:
        return abs(self.overlap(other)) ** 2

    def norm(self) -> float:
        return float(np.sqrt(self.overlap(self).real))


def _handles(states: list[MPS]) -> np.ndarray:
    return np.array([s._handle() for s in states], dtype=np.uintp)


def fidelity_matrix(a: list[MPS], b: list[MPS] | None = None) -> np.ndarray:
    lib = _load()
    sym = b is None
    b = a if sym else b
    if any(s.n != a[0].n for s in (*a, *b)):
        raise ValueError("all states need the same number of qubits")
    out = np.zeros((len(a), len(b)), dtype=np.float64)
    ha, hb = _handles(a), _handles(b)
    _check(lib.qm_fidelity_matrix(len(a), _ptr(ha), len(b), _ptr(hb), int(sym), _ptr(out)), "fidelity_matrix")
    return out


def run_batch(n: int, qa: np.ndarray, qb: np.ndarray, mats: np.ndarray, *, max_bond: int = 64, cutoff: float = 1e-20) -> list[MPS]:
    lib = _load()
    qa, qb, mats = np.ascontiguousarray(qa, np.int32), np.ascontiguousarray(qb, np.int32), _c128(mats)
    if mats.ndim != 2:
        raise ValueError("mats must be 2-dimensional: one row of matrix entries per circuit")
    count, pool = mats.shape
    handles = np.zeros(count, dtype=np.uintp)
    _check(lib.qm_run_batch(int(n), count, int(max_bond), float(cutoff), len(qa), _ptr(qa), _ptr(qb), _ptr(mats), pool,
                            _ptr(handles)), "run_batch")
    return [MPS(n, max_bond, cutoff, _handle=int(h)) for h in handles]


__all__ = ["MPS", "MPSUnavailable", "StateInfo", "entropy_from_schmidt", "fidelity_matrix", "run_batch", "set_threads", "status"]
