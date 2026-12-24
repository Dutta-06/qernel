from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from qernel import NormSampler, native
from qernel.sampling import row_norms_sq
from qernel.solvers import gram_and_atb


SETTLE = float(os.environ.get("QERNEL_BENCH_SETTLE", "0.3"))


def best(f, repeats):
    f()
    ts = []
    for _ in range(repeats):
        time.sleep(SETTLE)
        t = time.perf_counter()
        f()
        ts.append(time.perf_counter() - t)
    return min(ts)


def alternate(f, repeats):
    on, off = [], []
    for flag in (True, False):
        native.set_enabled(flag)
        f()
    for _ in range(repeats):
        for flag, ts in ((True, on), (False, off)):
            native.set_enabled(flag)
            time.sleep(SETTLE)
            t = time.perf_counter()
            f()
            ts.append(time.perf_counter() - t)
    native.set_enabled(True)
    return min(on), min(off)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--shapes", type=str, nargs="+", default=["10500000x28", "466600x77", "1600000x128", "400000x256", "200000x512"])
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--gather-rows", type=int, default=3200)
    p.add_argument("--max-gb", type=float, default=1.5)
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()
    st = native.status()
    if not st["available"]:
        raise SystemExit(f"native kernels unavailable: {st['reason']}")
    head = f"kernels: {st['path']} ({st['flags']}), {st['threads']} threads"
    print(head)
    rng = np.random.default_rng(0)
    rows = []
    for shape in args.shapes:
        m, n = (int(x) for x in shape.split("x"))
        gb = m * n * 4 / 1e9
        if gb > args.max_gb:
            print(f"skip {shape}: {gb:.2f} GB")
            continue
        a = rng.standard_normal((m, n), dtype=np.float32)
        b = rng.standard_normal(m).astype(np.float32)
        r = {"m": m, "n": n, "gb": gb}
        r["norms_on"], r["norms_off"] = alternate(lambda: row_norms_sq(a), args.repeats)
        r["gram_on"], r["gram_off"] = alternate(lambda: gram_and_atb(a, b), args.repeats)
        idx = np.sort(rng.integers(0, m, args.gather_rows))
        sampler = NormSampler(a, row_norms_sq_=np.ones(m))
        r["gather_on"], r["gather_off"] = alternate(lambda: sampler.gather(idx), max(args.repeats, 20))
        native.set_enabled(True)
        g_on, c_on = gram_and_atb(a, b)
        native.set_enabled(False)
        g_off, c_off = gram_and_atb(a, b)
        native.set_enabled(True)
        if gb <= 0.6:
            a64, b64 = a.astype(np.float64), b.astype(np.float64)
            g_ref, c_ref = a64.T @ a64, a64.T @ b64
            gs, cs = np.abs(g_ref).max(), np.abs(c_ref).max()
            r["err"] = {"kernel": [float(np.abs(g_on - g_ref).max() / gs), float(np.abs(c_on - c_ref).max() / cs)],
                        "numpy": [float(np.abs(g_off - g_ref).max() / gs), float(np.abs(c_off - c_ref).max() / cs)]}
            del a64, b64
        rows.append(r)
        print(f"{m:>10,} x {n:<4} {gb:5.2f} GB | norms {r['norms_off']*1e3:7.1f} -> {r['norms_on']*1e3:6.1f} ms ({r['norms_off']/r['norms_on']:.1f}x)"
              f" | gram {r['gram_off']*1e3:7.1f} -> {r['gram_on']*1e3:6.1f} ms ({r['gram_off']/r['gram_on']:.1f}x)"
              f" | gather {args.gather_rows} rows {r['gather_off']*1e6:6.0f} -> {r['gather_on']*1e6:6.0f} us ({r['gather_off']/r['gather_on']:.2f}x)", flush=True)
        del a, b, sampler
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.with_suffix(".json").write_text(json.dumps({"kernels": st, "rows": rows}, indent=1))
        lines = [head, "", f"float32, best of {args.repeats} runs, kernels on and off alternating in one process", "",
                 "| m x n | size | row norms: NumPy / C | speedup | Gram + Aᵀb: NumPy / C | speedup | gather of "
                 f"{args.gather_rows} rows: NumPy / C | speedup | Gram error vs float64: C / NumPy |",
                 "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
        for r in rows:
            err = "-" if "err" not in r else f"{max(r['err']['kernel']):.1e} / {max(r['err']['numpy']):.1e}"
            lines.append(f"| {r['m']:,} x {r['n']} | {r['gb']:.2f} GB | {r['norms_off']*1e3:.1f} / {r['norms_on']*1e3:.1f} ms | "
                         f"{r['norms_off']/r['norms_on']:.1f}x | {r['gram_off']*1e3:.1f} / {r['gram_on']*1e3:.1f} ms | "
                         f"{r['gram_off']/r['gram_on']:.1f}x | {r['gather_off']*1e6:.0f} / {r['gather_on']*1e6:.0f} us | "
                         f"{r['gather_off']/r['gather_on']:.2f}x | {err} |")
        args.out.with_suffix(".md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
