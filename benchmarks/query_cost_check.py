from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "src")]

import numpy as np
from benchmarks.real_data import load_bin, standardise

from qernel import CoreSampler, NormSampler, calibrate, core, native
from qernel.cost_model import default_rows, estimate
from qernel.quality import sampled_solve_with_check

SETTLE = float(os.environ.get("QERNEL_BENCH_SETTLE", "0.3"))
SETTINGS = ((5, 0.10), (5, 0.05), (10, 0.10), (20, 0.10), (20, 0.05))
DATASETS = {
    "yearmsd": ("year.f32", 91, 0, 463_715),
    "buzz": ("buzz.f32", 78, 77, 466_600),
    "higgs": ("higgs.f32", 29, 0, 10_500_000),
}
SYNTHETIC = (
    (800_000, 48, "float32", 5, 2000), (800_000, 48, "float32", 20, 12000),
    (800_000, 77, "float32", 10, 4000), (800_000, 77, "float32", 20, 32000),
    (400_000, 160, "float32", 8, 4000), (400_000, 160, "float32", 20, 16000),
    (400_000, 256, "float32", 8, 4000), (400_000, 256, "float32", 20, 32000),
    (400_000, 64, "float64", 8, 4000), (400_000, 128, "float64", 20, 16000),
)
PLAIN_ROUTE = ((200_000, 384, "float32", 8, 4000), (200_000, 320, "float32", 20, 8000))


def time_query(sampler, b, k, rows, reps, engine="python"):
    val = max(512, rows)

    def once(i):
        t0 = time.perf_counter()
        if engine == "core":
            sampler.solve(b, k, rows, core.make_rng(100 + i), val_rows=val)
        else:
            sampled_solve_with_check(sampler, b, k, rows, np.random.default_rng(100 + i), val_rows=val)
        return time.perf_counter() - t0

    for i in range(3):
        once(i)
    steady = [once(10 + i) for i in range(reps)]
    settled = []
    for i in range(reps):
        time.sleep(SETTLE)
        settled.append(once(30 + i))
    return steady, settled


def measure(name, sampler, b, hw, m, n, itemsize, k, rows, reps, out, engine="python"):
    extra = max(0, max(512, rows) - rows)
    est = estimate(m, n, k, rows, rows, hw, itemsize=itemsize, extra_rows=extra, engine=engine).sampling
    steady, settled = time_query(sampler, b, k, rows, reps, engine)
    row = {
        "name": name, "m": m, "n": n, "itemsize": itemsize, "k": k, "rows": rows, "predicted_ms": est * 1e3,
        "steady_median_ms": float(np.median(steady)) * 1e3, "steady_min_ms": min(steady) * 1e3,
        "settled_median_ms": float(np.median(settled)) * 1e3, "settled_min_ms": min(settled) * 1e3,
    }
    row["ratio_steady"] = row["predicted_ms"] / row["steady_median_ms"]
    row["ratio_settled"] = row["predicted_ms"] / row["settled_median_ms"]
    tail = ""
    if engine == "core":
        row["python_model_ms"] = estimate(m, n, k, rows, rows, hw, itemsize=itemsize, extra_rows=extra).sampling * 1e3
        row["python_model_ratio_steady"] = row["python_model_ms"] / row["steady_median_ms"]
        row["python_model_ratio_settled"] = row["python_model_ms"] / row["settled_median_ms"]
        tail = f" | Python numbers {row['python_model_ms']:7.2f} ms ({row['python_model_ratio_settled']:4.2f}x settled)"
    out.append(row)
    print(f"  {name:>9} n={n:<3} k={k:<2} rows={rows:<6}: predicted {row['predicted_ms']:7.2f} ms | steady {row['steady_median_ms']:7.2f} ms "
          f"({row['ratio_steady']:4.2f}x) | settled {row['settled_median_ms']:7.2f} ms ({row['ratio_settled']:4.2f}x){tail}", flush=True)


def summarise(label, rows):
    if not rows:
        return None
    s = {}
    for key in ("ratio_steady", "ratio_settled", "python_model_ratio_steady", "python_model_ratio_settled"):
        if key in rows[0]:
            v = np.array([r[key] for r in rows])
            s[key] = {"min": float(v.min()), "median": float(np.median(v)), "max": float(v.max())}
    print(f"{label:>22}: {len(rows):2d} queries | steady {s['ratio_steady']['min']:.2f}-{s['ratio_steady']['max']:.2f}x "
          f"(median {s['ratio_steady']['median']:.2f}) | settled {s['ratio_settled']['min']:.2f}-{s['ratio_settled']['max']:.2f}x "
          f"(median {s['ratio_settled']['median']:.2f})")
    if "python_model_ratio_settled" in s:
        p = s["python_model_ratio_settled"]
        print(f"{'':>22}  with the Python path's numbers, settled: {p['min']:.2f}-{p['max']:.2f}x (median {p['median']:.2f})")
    return s


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="*", default=[], choices=sorted(DATASETS))
    ap.add_argument("--data-dir", type=Path, default=None, help="directory holding the float32 files (see csv_to_bin.py)")
    ap.add_argument("--no-synthetic", action="store_true")
    ap.add_argument("--native", choices=("on", "off"), default="on")
    ap.add_argument("--engine", choices=("python", "core"), default="python", help="which engine's queries to time and price")
    ap.add_argument("--reps", type=int, default=9)
    ap.add_argument("--out", type=Path, default=None, help="JSON results file")
    args = ap.parse_args()

    native.set_enabled(args.native == "on")
    t0 = time.perf_counter()
    hw = calibrate()
    print(f"calibrated in {time.perf_counter() - t0:.1f} s; native kernels {args.native}; fused coefficients "
          f"{[f'{c:.3g}' for c in hw.fused_coefs] or 'none (plain model)'}")
    print("draw curve (CDF entries -> ns per draw): " + ", ".join(f"{int(e):,} -> {t * 1e9:.1f}" for e, t in hw.draw_curve))
    engine = args.engine
    if engine == "core":
        if not core.enabled():
            raise SystemExit(f"the C core is not available: {core.status()['reason']}")
        print(f"core coefficients {[f'{c:.3g}' for c in hw.core_coefs] or 'none (Python numbers)'}")
        print("core draw curve: " + ", ".join(f"{int(e):,} -> {t * 1e9:.1f}" for e, t in hw.core_draw_curve))
    make_sampler = CoreSampler if engine == "core" else NormSampler

    groups: dict[str, list] = {}
    for name in args.datasets:
        fname, cols, label, train = DATASETS[name]
        x, y = load_bin(args.data_dir / fname, cols, label)
        a, _ = standardise(x, train)
        b = y[:train] - y[:train].mean()
        del x
        sampler = make_sampler(a)
        print(f"{name}: {a.shape[0]:,} x {a.shape[1]} {a.dtype}")
        out = groups.setdefault(name, [])
        for k, eps in SETTINGS:
            measure(name, sampler, b, hw, a.shape[0], a.shape[1], 4, k, default_rows(k, eps), args.reps, out, engine)
        del a, sampler

    if not args.no_synthetic:
        for label, cases in (("synthetic", SYNTHETIC), ("plain route", PLAIN_ROUTE)):
            out = groups.setdefault(label, [])
            print(f"{label}:")
            rng = np.random.default_rng(7)
            current = None
            for m, n, dtype, k, rows in cases:
                if current != (m, n, dtype):
                    a = (rng.standard_normal((m, 12), dtype=np.float32) @ rng.standard_normal((12, n), dtype=np.float32)
                         + 0.3 * rng.standard_normal((m, n), dtype=np.float32)).astype(dtype)
                    b = rng.standard_normal(m)
                    sampler, current = make_sampler(a), (m, n, dtype)
                measure(f"{dtype[-2:]}-bit", sampler, b, hw, m, n, np.dtype(dtype).itemsize, k, rows, args.reps, out, engine)

    print("\npredicted / measured, per group (1.00 is exact; below 1 the model is too cheap):")
    summary = {name: summarise(name, rows) for name, rows in groups.items()}
    everything = [r for rows in groups.values() for r in rows]
    summary["all"] = summarise("all", everything)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({
            "engine": engine, "native": native.status(), "settle_s": SETTLE, "reps": args.reps, "fused_coefs": list(hw.fused_coefs),
            "core_coefs": list(hw.core_coefs), "core_draw_curve": [list(p) for p in hw.core_draw_curve],
            "draw_curve": [list(p) for p in hw.draw_curve], "sample_s32": hw.sample_s32, "sample_s": hw.sample_s,
            "groups": groups, "summary": summary}, indent=1))
        print("wrote", args.out)


if __name__ == "__main__":
    main()
