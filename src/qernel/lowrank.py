from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .sampling import NormSampler
from .subspace import top_subspace_from_gram


@dataclass(frozen=True)
class LowRankSketch:
    v: np.ndarray
    sigma: np.ndarray
    fro_sq: float
    rows_read: int
    held_out_energy: float | None = None
    held_out_se: float | None = None

    @property
    def k(self) -> int:
        return len(self.sigma)

    @property
    def cond(self) -> float:
        return float(self.sigma[0]/self.sigma[-1]) if self.sigma[-1] > 0 else float("inf")

    @property
    def in_sample_energy(self) -> float:
        return float(np.clip(np.sum(self.sigma**2)/self.fro_sq, 0.0, 1.0))

    @property
    def tail_energy(self) -> float:
        return 1.0 - self.in_sample_energy

    @property
    def energy_gap(self) -> float:
        if self.held_out_energy is None:
            return None
        return self.in_sample_energy - self.held_out_energy

    def trusted(self, tol: float = 0.02, z: float = 2.0) -> bool:
        gap = self.energy_gap
        if gap is None:
            return False
        return gap + z*(self.held_out_se or 0.0) <= tol

def held_out_estimate(sampler:NormSampler, v: np.ndarray, rows: int, rng: np.random.Generator) -> tuple[float, float]:
    sample = sampler.sample_rows(rows, rng)
    z = sampler.gather(sample.indices) @ v
    z *= sample.weights[:, None]
    per_draw = sample.per_draw(np.einsum("ij,ij->i", z, z)) / sampler.fro_sq
    d = sample.n_draws
    ratios = per_draw * d
    se = float(np.std(ratios, ddof=1)/np.sqrt(d)) if d > 1 else float("inf")
    return float(per_draw.sum()), se

def held_out_energy(sampler: NormSampler, v: np.ndarray, rows: int, rng: np.random.Generator) -> float:
    return held_out_estimate(sampler, v, rows, rng)[0]

def sketch_subspace(sampler: NormSampler, k: int, rows: int, rng: np.random.Generator, *, validate: bool = True) -> LowRankSketch:
    if k < 1:
        raise ValueError("k must be >= 1")
    sample = sampler.sample_rows(rows, rng)
    s = sampler.gather(sample.indices)
    s *= sample.weights[:, None]
    r, n = s.shape
    if n <= r:
        v, sig = top_subspace_from_gram(s.T @ s, k)
    else:
        _, sig_all, vt = np.linalg.svd(s, full_matrices=False)
        kk = min(k, len(sig_all))
        v, sig = np.ascontiguousarray(vt[:kk].T), sig_all[:kk].copy()
    held, se = held_out_estimate(sampler, v, rows, rng) if validate else (None, None)
    return LowRankSketch(v=v, sigma=sig, fro_sq=sampler.fro_sq, rows_read=rows*(2 if validate else 1), held_out_energy=held, held_out_se=se)
