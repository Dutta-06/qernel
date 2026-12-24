from __future__ import annotations

import os
import time
from dataclasses import dataclass

import numpy as np

PAGE = 4096


@dataclass(frozen=True)
class Storage:

    seq_gbs: float
    read_s: float

    def sequential_seconds(self, nbytes: float) -> float:
        return nbytes / (self.seq_gbs * 1e9)

    def random_seconds(self, reads: float, bytes_per_read: float) -> float:
        return reads * (self.read_s + max(0.0, bytes_per_read - PAGE) / (self.seq_gbs * 1e9))


def evict_file_cache(path: str) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)


def calibrate_storage(a: np.memmap, *, seq_mb: int = 128, reads: int = 1000, seed: int = 0) -> Storage:
    if not isinstance(a, np.memmap) or getattr(a, "filename", None) is None:
        raise ValueError("calibrate_storage needs an np.memmap backed by a file")
    if not hasattr(os, "posix_fadvise"):
        raise OSError("calibrate_storage needs os.posix_fadvise (Linux)")
    path, shape, dtype, offset = str(a.filename), a.shape, a.dtype, int(a.offset)
    row_bytes = shape[1] * dtype.itemsize
    rng = np.random.default_rng(seed)
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
        seq_bytes = min(int(seq_mb) << 20, shape[0] * row_bytes) // row_bytes * row_bytes
        seq_rows = seq_bytes // row_bytes
        first = int(rng.integers(0, shape[0] - seq_rows + 1))
        lo = offset + first * row_bytes
        os.posix_fadvise(fd, lo, seq_bytes, os.POSIX_FADV_DONTNEED)
        view = np.memmap(path, dtype=dtype, mode="r", offset=lo, shape=(seq_rows, shape[1]))
        t0 = time.perf_counter()
        np.array(view)
        seq_s = time.perf_counter() - t0
        del view
        idx = np.sort(rng.choice(shape[0], size=min(reads, shape[0]), replace=False))
        for i in idx:
            os.posix_fadvise(fd, offset + int(i) * row_bytes, row_bytes, os.POSIX_FADV_DONTNEED)
        fresh = np.memmap(path, dtype=dtype, mode="r", offset=offset, shape=shape)
        t0 = time.perf_counter()
        np.array(fresh[idx])
        rand_s = time.perf_counter() - t0
        del fresh
    finally:
        os.close(fd)
    return Storage(seq_gbs=seq_bytes / seq_s / 1e9, read_s=rand_s / len(idx))
