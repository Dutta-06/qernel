from __future__ import annotations

import numpy as np

from . import mps as _mps
from .quantum import Circuit, H, rz, rzz

PI = np.pi


def _check(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] < 2:
        raise ValueError("expected a 2-dimensional array of samples with at least 2 features (one qubit each)")
    return x


def feature_circuit(x: np.ndarray, reps: int = 2) -> Circuit:
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    n = len(x)
    c = Circuit(n)
    for _ in range(reps):
        for j in range(n):
            c.unitary(rz(2.0 * x[j]) @ H, j)
        for j in range(n - 1):
            c.unitary(rzz(2.0 * (PI - x[j]) * (PI - x[j + 1])), j, j + 1)
    return c


def _blocks(X: np.ndarray, reps: int) -> np.ndarray:
    count, n = X.shape
    e = np.exp
    g = np.empty((count, n, 4), dtype=np.complex128)
    lo, hi = e(-1j * X), e(1j * X)
    g[:, :, 0] = g[:, :, 1] = lo / np.sqrt(2.0)
    g[:, :, 2] = hi / np.sqrt(2.0)
    g[:, :, 3] = -hi / np.sqrt(2.0)
    theta = 2.0 * (PI - X[:, :-1]) * (PI - X[:, 1:])
    z = np.zeros((count, n - 1, 16), dtype=np.complex128)
    z[:, :, 0] = z[:, :, 15] = e(-0.5j * theta)
    z[:, :, 5] = z[:, :, 10] = e(0.5j * theta)
    one_rep = np.concatenate([g.reshape(count, -1), z.reshape(count, -1)], axis=1)
    return np.tile(one_rep, (1, reps))


def _gate_qubits(n: int, reps: int) -> tuple[np.ndarray, np.ndarray]:
    qubits = np.arange(n, dtype=np.int32)
    qa = np.tile(np.concatenate([qubits, qubits[:-1]]), reps)
    qb = np.tile(np.concatenate([np.full(n, -1, dtype=np.int32), qubits[1:]]), reps)
    return qa, qb


def feature_states(X: np.ndarray, reps: int = 2, *, max_bond: int = 32, cutoff: float = 1e-14) -> list[_mps.MPS]:
    X = _check(X)
    if reps < 1:
        raise ValueError("reps must be at least 1")
    qa, qb = _gate_qubits(X.shape[1], reps)
    return _mps.run_batch(X.shape[1], qa, qb, _blocks(X, reps), max_bond=max_bond, cutoff=cutoff)


def fidelity_kernel(A: np.ndarray, B: np.ndarray | None = None, reps: int = 2, *, max_bond: int = 32, cutoff: float = 1e-14) -> np.ndarray:
    sa = feature_states(A, reps, max_bond=max_bond, cutoff=cutoff)
    if B is None:
        return _mps.fidelity_matrix(sa)
    if np.asarray(B).shape[1] != np.asarray(A).shape[1]:
        raise ValueError("A and B need the same number of features")
    return _mps.fidelity_matrix(sa, feature_states(B, reps, max_bond=max_bond, cutoff=cutoff))
