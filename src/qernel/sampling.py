from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import native

IO_BYTES = 64 << 10

def auto_block_rows(a: np.ndarray) -> int:
    if not isinstance(a, np.memmap):
        return 1
    return max(1, IO_BYTES//max(1, a.shape[1]*a.dtype.itemsize))

def chunk_rows(a: np.ndarray) -> int:
    return max(1024, (4 << 20)//max(1, a.shape[1]*a.dtype.itemsize))

def effective_block(block_rows: int, count: int, min_draws: int) -> int:
    if block_rows <= 1:
        return 1
    cap = max(1, count//max(1, min_draws))
    return max(1, min(block_rows, 1 << (cap.bit_length() - 1)))

@dataclass(frozen=True)
class RowSample:
    indices: np.ndarray
    probs: np.ndarray
    draws: int | None = None
    starts: np.ndarray | None = None

    @property
    def n_draws(self) -> int:
        return len(self.indices) if self.draws is None else self.draws

    @property
    def weights(self) -> np.ndarray:
        return 1.0/np.sqrt(self.n_draws*self.probs)

    def per_draw(self, values: np.ndarray) -> np.ndarray:
        return values if self.starts is None else np.add.reduceat(values, self.starts)

def row_norms_sq(a: np.ndarray) -> np.ndarray:
    fast = native.row_norms_sq(a)
    if fast is not None:
        return fast
    out = np.empty(a.shape[0], dtype=np.float64)
    step = chunk_rows(a)
    for lo in range(0, a.shape[0], step):
        block = np.asarray(a[lo: lo+step])
        if block.dtype.kind != "f" or block.dtype.itemsize < 4:
            block = block.astype(np.float64)
        out[lo:lo + len(block)] = np.einsum("ij, ij->i", block, block)
    return out

BUCKET_AFTER_DRAWS = 1 << 15

def weighted_draw(cdf: np.ndarray, norms_sq: np.ndarray, u: np.ndarray, fro_sq: float, buckets: native.Buckets | None = None) -> tuple[np.ndarray, np.ndarray]:
    fast = native.sample_rows(cdf, norms_sq, u, fro_sq, buckets)
    if fast is not None:
        return fast
    idx = np.searchsorted(cdf, u, side="right")
    np.minimum(idx, len(cdf)-1, out=idx)
    return idx.astype(np.int64, copy=False), norms_sq[idx]/fro_sq

class NormSampler:
    def __init__(self, a: np.ndarray, row_norms_sq_: np.ndarray | None = None, block_rows: int | str = 1, min_draws: int = 64, bucket_after_draws: int | None = BUCKET_AFTER_DRAWS):
        if a.ndim != 2:
            raise ValueError(f"expected 2-D , got {a.shape}")
        if block_rows == "auto":
            block_rows = auto_block_rows(a)
        if int(block_rows) < 1 or int(min_draws) < 1:
            raise ValueError("block_rows and min_draws must be >= 1")
        self.a = a
        self.block_rows = int(block_rows)
        self.min_draws = int(min_draws)
        cdf = None
        if row_norms_sq_ is None:
            fused = native.row_norms_cumsum(a)
            norms, cdf = fused if fused is not None else (row_norms_sq(a), None)
        else:
            norms = np.asarray(row_norms_sq_, np.float64)
        if norms.shape != (a.shape[0],):
            raise ValueError("row_norms_sq must have one entry per row")
        self.row_norms_sq = norms
        if cdf is None:
            cdf = native.cumsum(norms)
        self._cdf = np.cumsum(norms) if cdf is None else cdf
        self.fro_sq = float(self._cdf[-1])
        if not self.fro_sq > 0.0:
            raise ValueError("matrix is all zeros; nothing to sample")
        self._buckets: native.Buckets | None = None
        self.bucket_after_draws = None if bucket_after_draws is None else int(bucket_after_draws)
        self._draws_seen = 0
        self._bucket_tried = self.bucket_after_draws is None or len(self._cdf) < native.BUCKET_MIN_ROWS
        self._tables: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    @property
    def shape(self) -> tuple[int, int]:
        return self.a.shape

    def n_blocks(self, b: int | None = None) -> int:
        return -(-self.shape[0]//(b or self.block_rows))

    def effective_block_rows(self, count: int) -> int:
        return effective_block(self.block_rows, count, self.min_draws)

    def _table(self, b: int) -> tuple[np.ndarray, np.ndarray]:
        t = self._tables.get(b)
        if t is None:
            norms = np.add.reduceat(self.row_norms_sq, np.arange(0, self.shape[0], b))
            t = self._tables[b] = (norms, np.cumsum(norms))
        return t

    def _expand(self, blocks: np.ndarray, b: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        starts = blocks.astype(np.int64, copy=False) * b
        lens = np.minimum(starts+b, self.shape[0]) - starts
        first = np.cumsum(lens) - lens
        return np.repeat(starts-first, lens) + np.arange(int(lens.sum())), lens, first

    def sample_rows(self, count: int, rng: np.random.Generator) -> RowSample:
        b = self.effective_block_rows(count)
        if b == 1:
            if not self._bucket_tried and self._draws_seen >= self.bucket_after_draws:
                self._bucket_tried = True
                self._buckets = native.build_buckets(self._cdf)
            self._draws_seen += count
            u = np.sort(rng.random(count))*self.fro_sq
            idx, probs = weighted_draw(self._cdf, self.row_norms_sq, u, self.fro_sq, self._buckets)
            return RowSample(idx, probs)
        norms, cdf = self._table(b)
        draws = max(1, -(-count//b))
        u = np.sort(rng.random(draws))*self.fro_sq
        blocks = np.searchsorted(cdf, u, side="right")
        np.minimum(blocks, len(norms) - 1, out=blocks)
        indices, lens, first = self._expand(blocks, b)
        probs = np.repeat(norms[blocks]/self.fro_sq, lens)
        return RowSample(indices, probs, draws=draws, starts=first)

    def uniform_rows(self, count: int, rng: np.random.Generator) -> np.ndarray:
        b = self.effective_block_rows(count)
        if b == 1:
            return np.sort(rng.integers(0, self.shape[0], size=count))
        draws = max(1, -(-count//b))
        return self._expand(np.sort(rng.integers(0, self.n_blocks(b), size=draws)), b)[0]

    def gather(self, indices: np.ndarray) -> np.ndarray:
        idx = np.asarray(indices)
        fast = native.gather(self.a, idx)
        if fast is not None:
            return fast
        if self.block_rows > 1 and len(idx) > 1:
            breaks = np.flatnonzero(np.diff(idx) != 1) + 1
            starts = np.concatenate(([0], breaks))
            if len(idx) >= 4 * len(starts):
                ends = np.concatenate((breaks, [len(idx)]))
                out = np.empty((len(idx), self.shape[1]), dtype=np.float64)
                for s, e in zip(starts.tolist(), ends.tolist()):
                    lo = int(idx[s])
                    out[s:e] = self.a[lo : lo + (e-s)]
                return out
        return np.asarray(self.a[idx], dtype=np.float64)