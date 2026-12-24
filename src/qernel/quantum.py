from __future__ import annotations

import numpy as np

MAX_DENSE_QUBITS = 26

_C = np.complex128
I2 = np.eye(2, dtype=_C)
X = np.array([[0, 1], [1, 0]], dtype=_C)
Y = np.array([[0, -1j], [1j, 0]], dtype=_C)
Z = np.array([[1, 0], [0, -1]], dtype=_C)
H = np.array([[1, 1], [1, -1]], dtype=_C) / np.sqrt(2.0)
S = np.array([[1, 0], [0, 1j]], dtype=_C)
T = np.array([[1, 0], [0, np.exp(0.25j * np.pi)]], dtype=_C)
CNOT = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=_C)
CZ = np.diag([1, 1, 1, -1]).astype(_C)
SWAP = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=_C)
PAULI = {"I": I2, "X": X, "Y": Y, "Z": Z}


def rx(theta: float) -> np.ndarray:
    c, s = np.cos(theta / 2), np.sin(theta / 2)
    return np.array([[c, -1j * s], [-1j * s, c]], dtype=_C)


def ry(theta: float) -> np.ndarray:
    c, s = np.cos(theta / 2), np.sin(theta / 2)
    return np.array([[c, -s], [s, c]], dtype=_C)


def rz(theta: float) -> np.ndarray:
    return np.diag([np.exp(-0.5j * theta), np.exp(0.5j * theta)]).astype(_C)


def phase(phi: float) -> np.ndarray:
    return np.diag([1.0, np.exp(1j * phi)]).astype(_C)


def cphase(phi: float) -> np.ndarray:
    return np.diag([1.0, 1.0, 1.0, np.exp(1j * phi)]).astype(_C)


def rzz(theta: float) -> np.ndarray:
    e = np.exp(-0.5j * theta)
    return np.diag([e, e.conjugate(), e.conjugate(), e]).astype(_C)


def rxx(theta: float) -> np.ndarray:
    return np.cos(theta / 2) * np.eye(4, dtype=_C) - 1j * np.sin(theta / 2) * np.kron(X, X)


def random_unitary(d: int, rng: np.random.Generator) -> np.ndarray:
    z = (rng.standard_normal((d, d)) + 1j * rng.standard_normal((d, d))) / np.sqrt(2.0)
    q, r = np.linalg.qr(z)
    return q * (np.diag(r) / np.abs(np.diag(r)))


def _is_unitary(u: np.ndarray) -> bool:
    return bool(np.allclose(u.conj().T @ u, np.eye(u.shape[0]), atol=1e-10))


class Circuit:

    def __init__(self, n: int):
        if n < 1:
            raise ValueError("a circuit needs at least one qubit")
        self.n = int(n)
        self.ops: list[tuple[tuple[int, ...], np.ndarray]] = []

    def __len__(self) -> int:
        return len(self.ops)

    def __repr__(self) -> str:
        return f"Circuit(n={self.n}, gates={len(self.ops)}, two_qubit={sum(len(q) == 2 for q, _ in self.ops)})"


    def unitary(self, u: np.ndarray, *qubits: int) -> Circuit:
        u = np.ascontiguousarray(u, dtype=_C)
        k = len(qubits)
        if k not in (1, 2) or u.shape != (2**k, 2**k):
            raise ValueError(f"expected a {2**k} x {2**k} matrix for {k} qubit(s), got shape {u.shape}")
        qs = tuple(int(q) for q in qubits)
        if any(not 0 <= q < self.n for q in qs) or len(set(qs)) != k:
            raise ValueError(f"qubits {qs} are not distinct values in 0..{self.n - 1}")
        if not _is_unitary(u):
            raise ValueError("the matrix is not unitary")
        self.ops.append((qs, u))
        return self

    def h(self, q: int) -> Circuit:
        return self.unitary(H, q)

    def x(self, q: int) -> Circuit:
        return self.unitary(X, q)

    def y(self, q: int) -> Circuit:
        return self.unitary(Y, q)

    def z(self, q: int) -> Circuit:
        return self.unitary(Z, q)

    def s(self, q: int) -> Circuit:
        return self.unitary(S, q)

    def t(self, q: int) -> Circuit:
        return self.unitary(T, q)

    def rx(self, theta: float, q: int) -> Circuit:
        return self.unitary(rx(theta), q)

    def ry(self, theta: float, q: int) -> Circuit:
        return self.unitary(ry(theta), q)

    def rz(self, theta: float, q: int) -> Circuit:
        return self.unitary(rz(theta), q)

    def p(self, phi: float, q: int) -> Circuit:
        return self.unitary(phase(phi), q)

    def cx(self, control: int, target: int) -> Circuit:
        return self.unitary(CNOT, control, target)

    def cz(self, a: int, b: int) -> Circuit:
        return self.unitary(CZ, a, b)

    def swap(self, a: int, b: int) -> Circuit:
        return self.unitary(SWAP, a, b)

    def cp(self, phi: float, a: int, b: int) -> Circuit:
        return self.unitary(cphase(phi), a, b)

    def rzz(self, theta: float, a: int, b: int) -> Circuit:
        return self.unitary(rzz(theta), a, b)

    def rxx(self, theta: float, a: int, b: int) -> Circuit:
        return self.unitary(rxx(theta), a, b)


    def statevector(self) -> np.ndarray:
        if self.n > MAX_DENSE_QUBITS:
            raise ValueError(f"a state vector of {self.n} qubits does not fit in memory; use Circuit.run() (matrix product state)")
        psi = np.zeros((2,) * self.n, dtype=_C)
        psi[(0,) * self.n] = 1.0
        for qs, u in self.ops:
            psi = apply_dense(psi, u, qs)
        return psi.reshape(-1)

    def compile(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        qa = np.array([qs[0] for qs, _ in self.ops], dtype=np.int32)
        qb = np.array([qs[1] if len(qs) == 2 else -1 for qs, _ in self.ops], dtype=np.int32)
        mats = np.concatenate([u.reshape(-1) for _, u in self.ops]) if self.ops else np.zeros(0, dtype=_C)
        return qa, qb, np.ascontiguousarray(mats, dtype=_C)

    def run(self, max_bond: int = 64, cutoff: float = 1e-20):
        from .mps import MPS

        state = MPS(self.n, max_bond=max_bond, cutoff=cutoff)
        state.run(self)
        return state


def apply_dense(psi: np.ndarray, u: np.ndarray, qubits: tuple[int, ...]) -> np.ndarray:
    k = len(qubits)
    ut = u.reshape((2,) * (2 * k))
    out = np.tensordot(ut, psi, axes=(list(range(k, 2 * k)), list(qubits)))
    return np.moveaxis(out, list(range(k)), list(qubits))


def dense_expect(psi: np.ndarray, ops: dict[int, np.ndarray]) -> complex:
    n = int(np.log2(psi.size))
    t = psi.reshape((2,) * n)
    out = t
    for q, o in ops.items():
        out = apply_dense(out, np.asarray(o, dtype=_C), (q,))
    return complex(np.vdot(t, out))


def dense_schmidt(psi: np.ndarray, cut: int) -> np.ndarray:
    n = int(np.log2(psi.size))
    return np.linalg.svd(psi.reshape(2**cut, 2 ** (n - cut)), compute_uv=False)


def entropy_from_schmidt(s: np.ndarray) -> float:
    p = np.asarray(s, dtype=float) ** 2
    p = p[p > 0] / p.sum()
    return float(-(p * np.log(p)).sum())


def bits_to_index(bits: np.ndarray) -> np.ndarray:
    bits = np.atleast_2d(bits).astype(np.int64)
    return bits @ (1 << np.arange(bits.shape[1] - 1, -1, -1, dtype=np.int64))


def brickwork(n: int, depth: int, rng: np.random.Generator, kind: str = "haar") -> Circuit:
    c = Circuit(n)
    for layer in range(depth):
        if kind == "ising":
            for q in range(n):
                c.rx(float(rng.uniform(0, 2 * np.pi)), q)
        for a in range(layer % 2, n - 1, 2):
            if kind == "haar":
                c.unitary(random_unitary(4, rng), a, a + 1)
            elif kind == "ising":
                c.rzz(float(rng.uniform(0, 2 * np.pi)), a, a + 1)
            else:
                raise ValueError(f"unknown brickwork kind {kind!r}")
    return c
