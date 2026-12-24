from __future__ import annotations

import argparse
import time

import numpy as np

from qernel import core
from qernel.solvers import truncated_solve_gram

SHAPES = ((2_000_000, 28, "float32"), (2_000_000, 28, "float64"), (1_000_000, 90, "float32"), (500_000, 90, "float64"),
          (400_000, 256, "float32"), (200_000, 512, "float32"), (200_000, 512, "float64"))


def best(f, reps: int, settle: float) -> float:
    ts = []
    for _ in range(reps):
        time.sleep(settle)
        t = time.perf_counter()
        f()
        ts.append(time.perf_counter() - t)
    return min(ts) * 1e3


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--settle", type=float, default=0.3)
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    for m, n, dtype in SHAPES:
        a = rng.standard_normal((m, n)).astype(dtype)
        b = rng.standard_normal(m)
        xc, xp = core.solve_exact(a, b, args.k), truncated_solve_gram(a, b, args.k)
        tc = best(lambda: core.solve_exact(a, b, args.k), args.reps, args.settle)
        tp = best(lambda: truncated_solve_gram(a, b, args.k), args.reps, args.settle)
        print(f"{m:>9d} x {n:<4d} {dtype:8s} core {tc:7.1f} ms | python {tp:7.1f} ms | core / python {tc / tp:5.2f} | "
              f"answers differ by {np.linalg.norm(xc - xp) / np.linalg.norm(xp):.0e} relative")


if __name__ == "__main__":
    main()
