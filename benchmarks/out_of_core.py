from __future__ import annotations

import argparse
import gc
import itertools
import json
import os
import time
from pathlib import Path

import numpy as np

from qernel import NormSampler, solve
from qernel.cost_model import default_hardware
from qernel.solvers import truncated_solve_gram


def evict(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)


def read_gbs(path: Path, nbytes: int = 512 << 20) -> float:
    buf = bytearray(16 << 20)
    done, t0 = 0, time.perf_counter()
    with open(path, "rb", buffering=0) as f:
        while done < nbytes:
            k = f.readinto(buf)
            if not k:
                break
            done += k
    return done / (time.perf_counter() - t0) / 1e9


def open_features(path: Path, cols: int, train_rows: int) -> np.ndarray:
    return np.memmap(path, dtype=np.float32, mode="r").reshape(-1, cols)[:train_rows, 1:]


def standardise_to(src: Path, dst: Path, cols: int, train_rows: int) -> None:
    raw = np.memmap(src, dtype=np.float32, mode="r").reshape(-1, cols)
    step = 1 << 20
    s1, s2 = np.zeros(cols - 1), np.zeros(cols - 1)
    for lo in range(0, train_rows, step):
        blk = np.asarray(raw[lo : min(lo + step, train_rows), 1:], dtype=np.float64)
        s1 += blk.sum(axis=0)
        s2 += (blk**2).sum(axis=0)
    mu = s1 / train_rows
    sd = np.sqrt(np.maximum(s2 / train_rows - mu**2, 0.0))
    sd[sd == 0] = 1.0
    with open(dst, "wb") as out:
        for lo in range(0, raw.shape[0], step):
            blk = np.asarray(raw[lo : lo + step], dtype=np.float64)
            blk[:, 1:] = (blk[:, 1:] - mu) / sd
            blk.astype(np.float32).tofile(out)
    print(f"wrote {dst} ({raw.shape[0]:,} rows)")


def timed(fn):
    t0 = time.perf_counter()
    out = fn()
    return time.perf_counter() - t0, out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--bin", type=Path, required=True)
    p.add_argument("--cols", type=int, required=True, help="columns per row, target in column 0")
    p.add_argument("--train-rows", type=int, required=True)
    p.add_argument("--standardise-to", type=Path, help="write a z-scored copy here and exit")
    p.add_argument("--name", default="dataset")
    p.add_argument("--k", type=int, nargs="+", default=[5, 20])
    p.add_argument("--eps", type=float, nargs="+", default=[0.1, 0.05])
    p.add_argument("--block-rows", type=int, nargs="+", default=[1], help="sampler block sizes to compare")
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()

    if args.standardise_to:
        standardise_to(args.bin, args.standardise_to, args.cols, args.train_rows)
        return

    default_hardware()
    evict(args.bin)
    cold_gbs = read_gbs(args.bin)
    warm_gbs = read_gbs(args.bin)
    print(f"cache check: first read {cold_gbs:.2f} GB/s, repeat read {warm_gbs:.2f} GB/s "
          f"({'eviction looks effective' if cold_gbs < 0.75 * warm_gbs else 'WARNING: eviction may not be effective'})", flush=True)

    raw = np.memmap(args.bin, dtype=np.float32, mode="r").reshape(-1, args.cols)
    b = np.asarray(raw[: args.train_rows, 0], dtype=np.float64)
    y_mean = b.mean()
    b -= y_mean
    x_test = np.array(raw[args.train_rows :, 1:], dtype=np.float32)
    y_test = np.asarray(raw[args.train_rows :, 0], dtype=np.float64) - y_mean
    del raw
    gc.collect()
    m, n = args.train_rows, args.cols - 1
    gb = m * n * 4 / 1e9
    print(f"{args.name}: {m:,} x {n} float32 = {gb:.2f} GB on disk, test {len(y_test):,}", flush=True)

    def rmse(coef):
        return float(np.sqrt(np.mean((np.asarray(x_test, np.float64) @ coef - y_test) ** 2)))

    def cold():
        gc.collect()
        evict(args.bin)
        return open_features(args.bin, args.cols, args.train_rows)

    results = []
    combos = list(itertools.product(args.eps, args.block_rows))
    for k in args.k:
        a = cold()
        t_exact_cold, x_e = timed(lambda: truncated_solve_gram(a, b, k))
        t_exact_warm, x_w = timed(lambda: truncated_solve_gram(a, b, k))
        del x_w
        exact_rmse = rmse(x_e)
        t_build_warm, warm_sampler = timed(lambda: NormSampler(a))
        norms = warm_sampler.row_norms_sq.copy()
        warm_sampler = None
        t_query_warm = {}
        for eps, blk in combos:
            smp = NormSampler(a, row_norms_sq_=norms, block_rows=blk)
            t_query_warm[eps, blk], out = timed(lambda: solve(a, b, k, sampler=smp, eps=eps, seed=1, policy="sampling"))
            del out, smp
        a = None
        a = cold()
        t_build_cold, built = timed(lambda: NormSampler(a))
        built = None
        for eps, blk in combos:
            a = None
            a = cold()
            sampler = NormSampler(a, row_norms_sq_=norms, block_rows=blk)
            t_query_cold, (x_s, rep) = timed(lambda: solve(a, b, k, sampler=sampler, eps=eps, seed=0, policy="sampling"))
            sampler = None
            r = {"name": args.name, "m": m, "n": n, "k": k, "eps": eps, "block_rows": blk, "rows": rep.rows_sketch,
                 "gb": gb, "t_exact_cold": t_exact_cold, "t_exact_warm": t_exact_warm,
                 "t_build_cold": t_build_cold, "t_build_warm": t_build_warm,
                 "t_query_cold": t_query_cold, "t_query_warm": t_query_warm[eps, blk],
                 "test_rmse_exact": exact_rmse, "test_rmse_sampled": rmse(x_s),
                 "test_rmse_delta": rmse(x_s) / exact_rmse - 1.0, "spread": rep.spread}
            results.append(r)
            print(f"k={k:<3} eps={eps:<5} block={blk:<5} rows={r['rows']:>6,} | exact cold {t_exact_cold:.2f}s warm {t_exact_warm:.2f}s | "
                  f"norm pass cold {t_build_cold:.2f}s | query cold {t_query_cold*1e3:.0f} ms warm {t_query_warm[eps, blk]*1e3:.0f} ms | "
                  f"test RMSE {exact_rmse:.4f} -> {r['test_rmse_sampled']:.4f} ({r['test_rmse_delta']:+.2%})", flush=True)
        a = None

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.with_suffix(".json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
