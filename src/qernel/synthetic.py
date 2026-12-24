from __future__ import annotations

import numpy as np


def low_rank_problem(
    m: int,
    n: int,
    rank: int,
    *,
    decay: float = 1.0,
    noise: float = 0.05,
    balanced: bool = False,
    seed: int = 0,
    dtype: type = np.float64,
    out: np.ndarray | None =  None,
    chunk: int = 1 << 15,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:

    rng = np.random.default_rng(seed)
    v = np.linalg.qr(rng.standard_normal((n, rank)))[0]
    scales = decay ** np.arange(rank)
    noise_std = noise * np.sqrt(np.sum(scales**2) / n)
    a = out if out is not None else np.empty((m, n), dtype=dtype)
    for lo in range (0, m, chunk):
        hi = min(m, lo + chunk)
        signal = (rng.standard_normal((hi-lo, rank))*scales) @ v.T
        a[lo:hi] = signal + noise_std * rng.standard_normal((hi-lo, n))
    w = rng.standard_normal(rank)
    x_true = v @ (w/scales if balanced else w)
    b = np.empty(m)
    for lo in range(0, m, chunk):
        hi = min(m, lo+chunk)
        b[lo:hi] = np.asarray(a[lo:hi], dtype=np.float64) @ x_true
    b += noise*np.linalg.norm(b) / np.sqrt(m) * rng.standard_normal(m)
    return a, b, x_true