from __future__ import annotations

import argparse
import math
import os
import statistics
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "c" / "python")]

from c import qernel_c
from benchmarks.real_data import load_bin, standardise


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--bin", type=Path, required=True)
    p.add_argument("--cols", type=int, required=True)
    p.add_argument("--label-col", type=int, default=0)
    p.add_argument("--rows", type=int, required=True, help="training rows of the file")
    p.add_argument("--sizes", type=int, nargs="+", required=True, help="rows of the matrix to time; above --rows they are tiled")
    p.add_argument("--k", type=int, default=20)
    p.add_argument("--eps", type=float, default=0.05)
    p.add_argument("--seeds", type=int, default=41)
    p.add_argument("--threads", type=int, default=os.cpu_count() or 1)
    a = p.parse_args()

    x, y = load_bin(a.bin, a.cols, a.label_col)
    train, _ = standardise(x, a.rows)
    del x
    b_full = y[: a.rows] - y[: a.rows].mean()
    lib = qernel_c.LIB
    lib.qn_set_threads(a.threads)
    n = train.shape[1]
    q = math.ceil(4 * a.k / a.eps**2)
    print(f"{a.bin.name}: n = {n}, k = {a.k}, eps = {a.eps}: a query draws about {q:,} rows, {a.threads} threads")
    print(f"{'rows':>12} {'matrix MB':>10} {'build ms':>9} {'query ms':>9} {'exact ms':>9} {'exact / query':>14} {'query reads %':>14}")
    for m in a.sizes:
        reps = -(-m // a.rows)
        mat = train[:m] if m <= a.rows else np.ascontiguousarray(np.tile(train, (reps, 1))[:m])
        b = b_full[:m] if m <= a.rows else np.tile(b_full, reps)[:m]
        t = time.perf_counter()
        sampler = qernel_c.Sampler(mat)
        build = time.perf_counter() - t
        for s in range(5):
            sampler.query(b, a.k, q, s)
        qs = []
        for s in range(a.seeds):
            t = time.perf_counter()
            sampler.query(b, a.k, q, 100 + s)
            qs.append(time.perf_counter() - t)
        es = []
        for _ in range(5):
            time.sleep(0.3)
            t = time.perf_counter()
            qernel_c.solve_exact(mat, b, a.k)
            es.append(time.perf_counter() - t)
        qm, em = statistics.median(qs), statistics.median(es)
        print(f"{m:>12,} {mat.nbytes / 1e6:>10.0f} {build * 1e3:>9.1f} {qm * 1e3:>9.2f} {em * 1e3:>9.1f} {em / qm:>13.1f}x "
              f"{100 * 2 * q / m:>13.3f}%", flush=True)
        del sampler, mat


if __name__ == "__main__":
    main()
