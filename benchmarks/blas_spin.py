from __future__ import annotations

import argparse
import time

import numpy as np

from qernel import native
from qernel.solvers import gram_and_atb


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--rows", type=int, default=463_715)
    p.add_argument("--cols", type=int, default=90)
    p.add_argument("--reps", type=int, default=10)
    args = p.parse_args()
    if not native.status()["available"]:
        raise SystemExit(f"native kernels unavailable: {native.status()['reason']}")
    rng = np.random.default_rng(0)
    a = rng.standard_normal((args.rows, args.cols), dtype=np.float32)
    b = rng.standard_normal(args.rows)
    g, _ = gram_and_atb(a, b)
    big = rng.standard_normal((600, 600))
    print(f"{args.rows:,} x {args.cols} float32, {native.status()['threads']} OpenMP threads")
    for name, blas in (("eigh of a 90 x 90", lambda: np.linalg.eigh(g)), ("matmul 600^3", lambda: big @ big)):
        print(name)
        for gap in (0.0, 0.05, 0.1, 0.2, 0.3, 0.6):
            ts = []
            for _ in range(args.reps):
                blas()
                time.sleep(gap)
                t = time.perf_counter()
                gram_and_atb(a, b)
                ts.append(time.perf_counter() - t)
            ts = sorted(ts[1:])
            print(f"   gap {gap * 1e3:4.0f} ms -> Gram min {ts[0] * 1e3:5.1f} ms, median {ts[len(ts) // 2] * 1e3:5.1f} ms")


if __name__ == "__main__":
    main()
