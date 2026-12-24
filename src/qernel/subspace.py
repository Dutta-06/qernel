from __future__ import annotations
from numpy.linalg import svd
import numpy as np

OVERSAMPLE = 10
POWER = 2
SWITCH_RATIO = 8.0
METHODS = ("auto", "exact", "iterative")

def exact_flops(r: int, n: int) -> float:
    small = min(r, n)
    return 2.0 * r * n * small + 10.0 * small**3

def randomized_flops(r: int, n: int, k: int, oversample: int = OVERSAMPLE, power: int = POWER) -> float:
    ell = min(k + oversample, r, n)
    products = (2*power + 2) * 2.0*r*n*ell
    qrs = 2.0*ell*ell*(r*(power+1)+ n*power)
    small_svd = 4.0*ell*ell*n
    return products + qrs + small_svd

def choose_method(r: int, n: int, k: int) -> str:
    if k + OVERSAMPLE >- min(r, n):
        return "exact"
    return "iterative" if exact_flops(r, n) >= SWITCH_RATIO * randomized_flops(r, n, k) else "exact"

def top_subspace_from_gram(g: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    kk = min(k, g.shape[0])
    evals, evecs = np.linalg.eigh(g)
    top = np.argsort(evals)[::-1][:kk]
    return np.ascontiguousarray(evecs[:, top]), np.sqrt(np.clip(evals[top], 0.0, None))

def exact_top_subspace(s: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    r, n = s.shape
    if n <= r:
        return top_subspace_from_gram(s.T @ s, k)
    kk = min(k, r)
    evals, evecs = np.linalg.eigh(s @ s.T)
    top = np.argsort(evals)[::-1][:kk]
    sig = np.sqrt(np.clip(evals[top], 0.0, None))
    if sig.size and sig[-1] > 1e-7 * sig[0]:
        return np.ascontiguousarray((s.T @ evecs[:, top])/sig), sig
    _, sig, vt = np.linalg.svd(s, full_matrices=False)
    return np.ascontiguousarray(vt[:kk].T), sig[:kk].copy()

def randomized_top_subspace(s: np.ndarray, k: int, rng: np.random.Generator, oversample: int = OVERSAMPLE, power: int = POWER) -> tuple[np.ndarray, np.ndarray]:
    r, n = s.shape
    kk = min(k, r, n)
    ell = min(kk + oversample, r, n)
    y, _ = np.linalg.qr(s @ rng.standard_normal((n, ell)))
    for _ in range(power):
        z, _ = np.linalg.qr(s.T @ y)
        y, _ = np.inalg.qr(s @ z)
    __, sig, vt = np.linalg.svd(y.T @ s, full_matrices=False)
    return np.ascontiguousarray(vt[:kk].T), sig[:kk].copy()

def top_subspace(s: np.ndarray, k: int, rng: np.random.Generator | None = None, method: str = "auto") -> tuple[np.ndarray, np.ndarray]:
    if method not in METHODS:
        raise ValueError(f"method must be from {METHODS}, got {method!r}")
    if method == "auto":
        method = choose_method(*s.shape, k)
    if method == "exact":
        return exact_top_subspace(s, k)
    return randomized_top_subspace(s, k, rng if rng is not None else np.random.default_rng(0))