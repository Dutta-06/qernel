from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import statistics
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "c" / "python"), str(HERE.parent / "src")]

from c import qernel_c
from benchmarks.real_data import load_bin, standardise

from qernel import NormSampler
from qernel.quality import sampled_solve_with_check

libc = ctypes.CDLL(None, use_errno=True)
libc.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
MADV_DONTNEED = 4


def cached_gb() -> float:
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("Cached:"):
                return int(line.split()[1]) / 1e6
    return float("nan")


def drop_cache(mm: np.memmap, path: Path) -> None:
    libc.madvise(mm.ctypes.data, mm.nbytes, MADV_DONTNEED)
    fd = os.open(path, os.O_RDONLY)
    try:
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)


def write_file(path: Path, src: Path, cols: int, label_col: int, train_rows: int, tiles: int) -> np.ndarray:
    x, y = load_bin(src, cols, label_col)
    train, _ = standardise(x, train_rows)
    del x
    b = y[:train_rows] - y[:train_rows].mean()
    want = train.nbytes * tiles
    if not path.exists() or path.stat().st_size != want:
        t0 = time.perf_counter()
        with open(path, "wb") as f:
            for _ in range(tiles):
                f.write(np.ascontiguousarray(train).data)
            f.flush()
            os.fsync(f.fileno())
        print(f"wrote {path} ({want / 1e9:.1f} GB) in {time.perf_counter() - t0:.0f} s", flush=True)
    return b


def med(xs: list[float]) -> tuple[float, float, float]:
    return statistics.median(xs) * 1e3, min(xs) * 1e3, max(xs) * 1e3


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--src", type=Path, required=True)
    p.add_argument("--cols", type=int, required=True)
    p.add_argument("--label-col", type=int, default=0)
    p.add_argument("--train-rows", type=int, required=True)
    p.add_argument("--path", type=Path, required=True, help="the big matrix file (written if absent)")
    p.add_argument("--tiles", type=int, required=True, help="tiles in the file")
    p.add_argument("--sizes", type=int, nargs="+", required=True, help="prefixes to time, in tiles")
    p.add_argument("--shapes", nargs="+", default=["20:0.05", "5:0.1"], help="k:eps")
    p.add_argument("--seeds", type=int, default=21)
    p.add_argument("--cold-seeds", type=int, default=5)
    p.add_argument("--threads", type=int, default=os.cpu_count() or 1)
    p.add_argument("--no-python", action="store_true", help="skip the Python package's block sampler")
    p.add_argument("--plain-seeds", type=int, default=3, help="steady queries of the C core's plain-row path (they take seconds beyond RAM)")
    p.add_argument("--plain-cold-seeds", type=int, default=2)
    p.add_argument("--block-rows", default="auto", help="the C core's block size: 'auto' (64 KiB of rows) or a number")
    p.add_argument("--out", type=Path, default=None)
    a = p.parse_args()

    b_tile = write_file(a.path, a.src, a.cols, a.label_col, a.train_rows, a.tiles)
    n = a.cols - 1
    b_all = np.tile(b_tile, a.tiles)
    qernel_c.LIB.qn_set_threads(a.threads)
    shapes = [(int(s.split(":")[0]), float(s.split(":")[1])) for s in a.shapes]
    ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9
    print(f"{a.path.name}: n = {n}, {a.tiles} tiles of {a.train_rows:,} rows, RAM {ram:.1f} GB, {a.threads} threads", flush=True)
    results = []

    for t in a.sizes:
        m = t * a.train_rows
        b = b_all[:m]
        mm = np.memmap(a.path, dtype=np.float32, mode="r", shape=(m, n))
        gb = mm.nbytes / 1e9
        row: dict = {"tiles": t, "rows": m, "gb": gb}
        print(f"\n=== {m:,} rows, {gb:.1f} GB ({gb / ram:.1f}x RAM) ===", flush=True)

        br = a.block_rows if a.block_rows == "auto" else int(a.block_rows)
        drop_cache(mm, a.path)
        c0 = cached_gb()
        t0 = time.perf_counter()
        sampler = qernel_c.Sampler(mm)
        row["build_c_s"] = time.perf_counter() - t0
        row["block_rows"] = sampler.block_size(br)
        print(f"  C sampler build (cold pass): {row['build_c_s']:.2f} s ({gb / row['build_c_s']:.2f} GB/s); "
              f"page cache {c0:.1f} -> {cached_gb():.1f} GB; blocks of {row['block_rows']} rows", flush=True)
        steady_c, steady_b, first_b = {}, {}, {}
        for si, (k, eps) in enumerate(shapes):
            q = math.ceil(4 * k / eps**2)
            sb = 10_000 * si
            t0 = time.perf_counter()
            sampler.query(b, k, q, sb, block_rows=br)
            first_b[(k, eps)] = time.perf_counter() - t0
            for s in range(1, 3):
                sampler.query(b, k, q, sb + s, block_rows=br)
            steady = []
            for s in range(a.seeds):
                t0 = time.perf_counter()
                sampler.query(b, k, q, sb + 100 + s, block_rows=br)
                steady.append(time.perf_counter() - t0)
            steady_b[(k, eps)] = steady
            sampler.query(b, k, q, sb + 3)
            steady = []
            for s in range(a.plain_seeds):
                t0 = time.perf_counter()
                sampler.query(b, k, q, sb + 500 + s)
                steady.append(time.perf_counter() - t0)
            steady_c[(k, eps)] = steady
        for si, (k, eps) in enumerate(shapes):
            q = math.ceil(4 * k / eps**2)
            sb = 10_000 * si
            cold_c, cold_b = [], []
            for s in range(a.plain_cold_seeds):
                drop_cache(mm, a.path)
                t0 = time.perf_counter()
                sampler.query(b, k, q, sb + 600 + s)
                cold_c.append(time.perf_counter() - t0)
            for s in range(a.cold_seeds):
                drop_cache(mm, a.path)
                t0 = time.perf_counter()
                sampler.query(b, k, q, sb + 300 + s, block_rows=br)
                cold_b.append(time.perf_counter() - t0)
            steady = steady_c[(k, eps)]
            row[f"c_{k}_{eps}"] = {"rows": q, "steady_ms": med(steady), "cold_ms": med(cold_c)}
            print(f"  C rows    k={k:<3} eps={eps:<5} ({q:>6,} rows/sample): steady {med(steady)[0]:8.1f} ms "
                  f"[{med(steady)[1]:.1f}, {med(steady)[2]:.1f}]   cold {med(cold_c)[0]:8.1f} ms [{med(cold_c)[1]:.1f}, {med(cold_c)[2]:.1f}]", flush=True)
            steady = steady_b[(k, eps)]
            row[f"cb_{k}_{eps}"] = {"rows": q, "steady_ms": med(steady), "cold_ms": med(cold_b), "first_ms": first_b[(k, eps)] * 1e3}
            print(f"  C blocks  k={k:<3} eps={eps:<5} ({q:>6,} rows/sample): steady {med(steady)[0]:8.1f} ms "
                  f"[{med(steady)[1]:.1f}, {med(steady)[2]:.1f}]   cold {med(cold_b)[0]:8.1f} ms [{med(cold_b)[1]:.1f}, {med(cold_b)[2]:.1f}]"
                  f"   (first, with the block table: {first_b[(k, eps)] * 1e3:.0f} ms)", flush=True)
        del sampler

        drop_cache(mm, a.path)
        t0 = time.perf_counter()
        qernel_c.solve_exact(mm, b, 20)
        row["exact_cold_s"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        qernel_c.solve_exact(mm, b, 20)
        row["exact_repeat_s"] = time.perf_counter() - t0
        print(f"  exact solve: cold {row['exact_cold_s']:.2f} s ({gb / row['exact_cold_s']:.2f} GB/s), "
              f"straight again {row['exact_repeat_s']:.2f} s", flush=True)

        if not a.no_python:
            drop_cache(mm, a.path)
            t0 = time.perf_counter()
            psamp = NormSampler(mm, block_rows="auto")
            row["build_py_s"] = time.perf_counter() - t0
            print(f"  Python sampler build (cold pass, block_rows={psamp.block_rows}): {row['build_py_s']:.2f} s", flush=True)
            steady_p = {}
            for si, (k, eps) in enumerate(shapes):
                q = math.ceil(4 * k / eps**2)
                sb = 10_000 * si + 7_000
                for s in range(2):
                    sampled_solve_with_check(psamp, b, k, q, np.random.default_rng(sb + s))
                steady = []
                for s in range(max(5, a.seeds // 2)):
                    t0 = time.perf_counter()
                    sampled_solve_with_check(psamp, b, k, q, np.random.default_rng(sb + 100 + s))
                    steady.append(time.perf_counter() - t0)
                steady_p[(k, eps)] = steady
            for si, (k, eps) in enumerate(shapes):
                q = math.ceil(4 * k / eps**2)
                sb = 10_000 * si + 7_000
                cold = []
                for s in range(a.cold_seeds):
                    drop_cache(mm, a.path)
                    t0 = time.perf_counter()
                    sampled_solve_with_check(psamp, b, k, q, np.random.default_rng(sb + 200 + s))
                    cold.append(time.perf_counter() - t0)
                steady = steady_p[(k, eps)]
                row[f"py_{k}_{eps}"] = {"rows": q, "steady_ms": med(steady), "cold_ms": med(cold)}
                print(f"  Py blocks k={k:<3} eps={eps:<5} ({q:>6,} rows/sample): steady {med(steady)[0]:8.1f} ms "
                      f"[{med(steady)[1]:.1f}, {med(steady)[2]:.1f}]   cold {med(cold)[0]:8.1f} ms [{med(cold)[1]:.1f}, {med(cold)[2]:.1f}]", flush=True)
            del psamp
        results.append(row)
        del mm
        if a.out:
            a.out.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
