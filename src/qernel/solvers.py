from __future__ import annotations

import numpy as np

from . import native
from .lowrank import LowRankSketch
from .sampling import NormSampler, chunk_rows


def _solve_small(a_s: np.ndarray, b_s: np.ndarray, ridge: float) -> np.ndarray:
    k = a_s.shape[1]
    ztz = a_s.T @ a_s
    if ridge > 0.0:
        ztz += ridge*np.eye(k)
    return np.linalg.lstsq(ztz, a_s.T @ b_s, rcond=None)[0]

def solve_in_subspace_exact(a: np.ndarray, b: np.ndarray, v: np.ndarray, ridge: float) -> np.ndarray:
    k = v.shape[1]
    v_native = np.ascontiguousarray(v, dtype=a.dtype if a.dtype.kind == "f" else np.float64)
    ztz = np.zeros((k,k))
    ztb = np.zeros(k)
    step = chunk_rows(a)
    for lo in range(0, a.shape[0], step):
        z = np.asarray(a[lo:lo + step]) @ v_native
        z64 = z.astype(np.float64, copy=False)
        ztz += z64.T @ z64
        ztb += z64.T @ np.asarray(b[lo:lo+step], dtype=np.float64)
    if ridge > 0.0:
        ztz += ridge*np.eye(k)
    return v @ np.linalg.lstsq(ztz, ztb, rcond=None)[0]

def gram_and_atb(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = a.shape[1]
    if type(a) is np.ndarray and a.dtype == np.float64:
        return a.T @ a, a.T @ np.asarray(b, dtype=np.float64)
    fast = native.gram_atb(a, b)
    if fast is not None:
        return fast
    g = np.zeros((n, n))
    atb = np.zeros(n)
    step = 32768
    for lo in range(0, a.shape[0], step):
        block = np.asarray(a[lo:lo+step])
        if block.dtype.kind != "f":
            block = block.astype(np.float64)
        g += (block.T @ block).astype(np.float64, copy=False)
        atb += (block.T @ np.asarray(b[lo:lo+step], dtype=block.dtype)).astype(np.float64, copy=False)
    return g, atb

def solve_in_subspace_sampled(sampler: NormSampler, b: np.ndarray, sketch: LowRankSketch, rows: int, rng: np.random.Generator, ridge: float = 0.0) -> np.ndarray:
    sample = sampler.sample_rows(rows, rng)
    w = sample.weights
    a_s = (sampler.gather(sample.indices) @ sketch.v) * w[:, None]
    b_s = np.asarray(b[sample.indices], dtype=np.float64)*w
    return sketch.v @ _solve_small(a_s, b_s, ridge)

def estimate_relative_residual(sampler: NormSampler, b: np.ndarray, x: np.ndarray, rows: int, rng: np.random.Generator) -> float:
    idx = sampler.uniform_rows(rows, rng)
    b_idx = np.asarray(b[idx], dtype=np.float64)
    resid = sampler.gather(idx) @ x - b_idx
    denom = np.linalg.norm(b_idx)
    return float(np.linalg.norm(resid)/denom) if denom > 0 else float("inf")

def relative_residual(a: np.ndarray, b: np.ndarray, x: np.ndarray, chunk: int = 1 << 16) -> float:
    num = 0.0
    for lo in range(0, a.shape[0], chunk):
        block = np.asarray(a[lo:lo+chunk], dtype=np.float64)
        num += float(np.sum((block @ x - np.asarray(b[lo:lo+chunk], dtype=np.float64))**2))
    return float(np.sqrt(num)/np.linalg.norm(np.asarray(b, dtype=np.float64)))

def truncated_solve_dense_svd(a: np.ndarray, b: np.ndarray, k: int, ridge: float = 0.0) -> np.ndarray:
    _, _, vt = np.linalg.svd(np.asarray(a, dtype=np.float64), full_matrices=False)
    return solve_in_subspace_exact(a, b, vt[:k].T, ridge)

def truncated_solve_gram(a: np.ndarray, b: np.ndarray, k: int, ridge: float = 0.0) -> np.ndarray:
    g, atb = gram_and_atb(a, b)
    evals, evecs = np.linalg.eigh(g)
    order = np.argsort(evals)[::-1][:k]
    lam, v = evals[order], evecs[:, order]
    keep = lam > g.shape[0] * np.finfo(np.float64).eps * max(lam[0], 0.0)
    lam, v = lam[keep], v[:, keep]
    return v @ ((v.T @ atb)/(lam+ridge))

def randomized_range_v(a: np.ndarray, k: int, rng: np.random.Generator, oversample: int = 10, power: int = 1) -> np.ndarray:
    a = np.asarray(a)
    dt = a.dtype if a.dtype.kind == "f" else np.float64
    n = a.shape[1]
    q, _ = np.linalg.qr(a @ rng.standard_normal((n, k + oversample)).astype(dt))
    for _ in range(power):
        z, _ = np.linalg.qr(a.T @ q)
        q, _ = np.linalg.qr(a @ z)
    _, _, vt = np.linalg.svd((q.T @ a).astype(np.float64), full_matrices=False)
    return np.ascontiguousarray(vt[:k].T)

def truncated_solve_randomized(a: np.ndarray, b: np.ndarray, k: int, rng: np.random.Generator, ridge: float = 0.0) -> np.ndarray:
    return solve_in_subspace_exact(a, b, randomized_range_v(a, k, rng), ridge)
