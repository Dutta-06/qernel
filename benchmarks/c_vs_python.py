from __future__ import annotations

import argparse
import json
import math
import sys
import time
from functools import partial
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "c" / "python")]

from c import qernel_c
from benchmarks.real_data import load_bin, standardise

from qernel import NormSampler
from qernel.quality import sampled_solve_with_check
from qernel.solvers import truncated_solve_gram


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="dataset")
    p.add_argument("--bin", type=Path, required=True)
    p.add_argument("--cols", type=int, required=True)
    p.add_argument("--label-col", type=int, default=0)
    p.add_argument("--rows", type=int, required=True)
    p.add_argument("--k", type=int, nargs="+", default=[5, 20])
    p.add_argument("--eps", type=float, nargs="+", default=[0.1, 0.05])
    p.add_argument("--seeds", type=int, default=9)
    p.add_argument("--reps", type=int, default=7)
    p.add_argument("--settle", type=float, default=0.3)
    p.add_argument("--out", type=Path, default=None)
    a = p.parse_args()

    x, y = load_bin(a.bin, a.cols, a.label_col)
    train, test = standardise(x, a.rows)
    del x
    ymean = y[: a.rows].mean()
    b, yt = y[: a.rows] - ymean, y[a.rows :] - ymean
    m, n = train.shape

    def timed(f):
        time.sleep(a.settle)
        t = time.perf_counter()
        out = f()
        return time.perf_counter() - t, out

    def interleave(fp, fc, reps):
        tp, tc, outp, outc = [], [], None, None
        for r in range(reps):
            order = (("p", fp), ("c", fc)) if r % 2 == 0 else (("c", fc), ("p", fp))
            for tag, f in order:
                dt, out = timed(f)
                (tp if tag == "p" else tc).append(dt)
                if tag == "p":
                    outp = out
                else:
                    outc = out
        return tp, tc, outp, outc

    kmax = max(a.k)
    ep, ec, _, _ = interleave(lambda: truncated_solve_gram(train, b, kmax), lambda: qernel_c.solve_exact(train, b, kmax), a.reps)
    bp, bc, _, _ = interleave(lambda: NormSampler(train), lambda: qernel_c.Sampler(train), a.reps)
    sp, sc = NormSampler(train), qernel_c.Sampler(train)
    res = {"name": a.name, "m": m, "n": n, "exact_py": min(ep), "exact_c": min(ec), "build_py": min(bp), "build_c": min(bc), "cells": []}
    print(f"{a.name}: train {m:,} x {n}; interleaved, best of {a.reps} for exact and build, median of {a.seeds} seeds for queries")
    print(f"exact solve (k={kmax}): Python {min(ep) * 1e3:7.1f} ms | C {min(ec) * 1e3:7.1f} ms | C/Python {min(ec) / min(ep):.2f}")
    print(f"sampler build:        Python {min(bp) * 1e3:7.1f} ms | C {min(bc) * 1e3:7.1f} ms | C/Python {min(bc) / min(bp):.2f}")
    print(f"{'k':>3} {'eps':>5} {'rows':>7} | {'Python ms':>9} {'C ms':>7} {'Python/C':>8} | {'dRMSE% Py':>9} {'dRMSE% C':>9} | trusted Py C")

    def rmse(coef):
        return float(np.sqrt(np.mean((test @ coef - yt) ** 2)))

    for k in a.k:
        xe = truncated_solve_gram(train, b, k)
        re = rmse(xe)
        for eps in a.eps:
            rows = math.ceil(4 * k / eps**2)
            if rows * 4 > m:
                continue
            sampled_solve_with_check(sp, b, k, rows, np.random.default_rng(424242))
            sc.query(b, k, rows, 424242)
            tps, tcs, drp, drc, trp, trc = [], [], [], [], 0, 0
            for s in range(a.seeds):
                seed = 1000 + s
                order = ("p", "c") if s % 2 == 0 else ("c", "p")
                for tag in order:
                    if tag == "p":
                        dt, (xs, _, ck) = timed(partial(sampled_solve_with_check, sp, b, k, rows, np.random.default_rng(seed)))
                        tps.append(dt)
                        drp.append(100 * (rmse(xs) - re) / re)
                        trp += bool(ck.trusted(0.01, loss_tol=0.03))
                    else:
                        dt, (xs, ck, _) = timed(partial(sc.query, b, k, rows, seed))
                        tcs.append(dt)
                        drc.append(100 * (rmse(xs) - re) / re)
                        trc += qernel_c.trusted(ck)
            mp, mc = float(np.median(tps)), float(np.median(tcs))
            res["cells"].append({"k": k, "eps": eps, "rows": rows, "py": mp, "c": mc, "dr_py": float(np.median(drp)),
                                 "dr_c": float(np.median(drc)), "trusted_py": trp, "trusted_c": trc, "seeds": a.seeds})
            print(f"{k:>3} {eps:>5.2f} {rows:>7} | {mp * 1e3:9.2f} {mc * 1e3:7.2f} {mp / mc:7.2f}x | {np.median(drp):+8.3f}% "
                  f"{np.median(drc):+8.3f}% | {trp}/{a.seeds} {trc}/{a.seeds}", flush=True)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
