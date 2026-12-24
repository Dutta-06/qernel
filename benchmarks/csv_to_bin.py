from __future__ import annotations

import argparse
import gzip
import itertools
import time
from pathlib import Path

import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument("src", type=Path)
    p.add_argument("dst", type=Path)
    p.add_argument("--cols", type=int, required=True, help="number of columns every row must have")
    p.add_argument("--chunk", type=int, default=250_000, help="lines parsed per step")
    p.add_argument("--skiprows", type=int, default=0)
    args = p.parse_args()

    opener = gzip.open if args.src.suffix == ".gz" else open
    rows, t0 = 0, time.perf_counter()
    with opener(args.src, "rb") as fin, open(args.dst, "wb") as fout:
        for _ in range(args.skiprows):
            next(fin)
        while True:
            lines = list(itertools.islice(fin, args.chunk))
            if not lines:
                break
            block = np.loadtxt(lines, delimiter=",", dtype=np.float32, ndmin=2)
            if block.shape[1] != args.cols:
                raise SystemExit(f"expected {args.cols} columns, got {block.shape[1]} near row {rows}")
            block.tofile(fout)
            rows += len(block)
            print(f"{rows:>12,} rows  ({time.perf_counter() - t0:.0f}s)", flush=True)
    print(f"wrote {args.dst}: {rows:,} rows x {args.cols} float32 = {rows * args.cols * 4 / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
