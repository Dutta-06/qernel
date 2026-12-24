from __future__ import annotations

import argparse
import itertools
import json
import os
import statistics
import time
from pathlib import Path

import numpy as np

from qernel import NormSampler, solve
from qernel.cost_model import default_hardware
from qernel.solvers import relative_residual, truncated_solve_gram, truncated_solve_randomized


def load_csv(path: Path, target_col: int, skiprows: int = 0, delimiter: str = ",") -> tuple[np.ndarray, np.ndarray]:
    raw = np.loadtxt(path, delimiter=delimiter, dtype=np.float32, skiprows=skiprows)
    y = raw[:, target_col].astype(np.float64)
    x = np.delete(raw, target_col, axis=1)
    return x, y


def load_bin(path: Path, cols: int, target_col: int) -> tuple[np.ndarray, np.ndarray]:
    raw = np.memmap(path, dtype=np.float32, mode="r").reshape(-1, cols)
    target_col %= cols
    y = np.asarray(raw[:, target_col], dtype=np.float64)
    x = np.empty((raw.shape[0], cols - 1), dtype=np.float32)
    keep = [c for c in range(cols) if c != target_col]
    for lo in range(0, raw.shape[0], 1 << 20):
        x[lo : lo + (1 << 20)] = raw[lo : lo + (1 << 20)][:, keep]
    return x, y


def standardise(x: np.ndarray, train_rows: int) -> tuple[np.ndarray, np.ndarray]:
    mu = x[:train_rows].mean(axis=0, dtype=np.float64)
    sd = x[:train_rows].std(axis=0, dtype=np.float64)
    sd[sd == 0] = 1.0
    out = np.empty_like(x)
    for lo in range(0, x.shape[0], 1 << 16):
        out[lo : lo + (1 << 16)] = (x[lo : lo + (1 << 16)] - mu) / sd
    return out[:train_rows], out[train_rows:]


def spectrum(a: np.ndarray) -> np.ndarray:
    a64 = np.asarray(a, dtype=np.float64)
    evals = np.linalg.eigvalsh(a64.T @ a64)[::-1]
    return np.sqrt(np.clip(evals, 0.0, None))


SETTLE = float(os.environ.get("QERNEL_BENCH_SETTLE", "0.3"))


def timed(fn, repeats, reduce=statistics.median):
    ts, out = [], None
    for _ in range(repeats):
        time.sleep(SETTLE)
        t0 = time.perf_counter()
        out = fn()
        ts.append(time.perf_counter() - t0)
    return reduce(ts), out


def rmse(x_test, y_test, coef):
    return float(np.sqrt(np.mean((np.asarray(x_test, np.float64) @ coef - y_test) ** 2)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="dataset")
    p.add_argument("--csv", type=Path, help="numeric CSV (loaded with np.loadtxt; fine up to ~1M rows)")
    p.add_argument("--bin", type=Path, help="raw float32 file from csv_to_bin.py; needs --cols")
    p.add_argument("--cols", type=int, help="columns per row in --bin, target column included")
    p.add_argument("--target-col", type=int, default=0)
    p.add_argument("--skiprows", type=int, default=0)
    p.add_argument("--train-rows", type=int, required=True, help="first N rows are train, the rest test")
    p.add_argument("--k", type=int, nargs="+", default=[5, 10, 20])
    p.add_argument("--eps", type=float, nargs="+", default=[0.1, 0.05])
    p.add_argument("--block-rows", type=int, nargs="+", default=[1],
                   help="sampler block sizes to compare (1 = plain row sampling); see qernel.sampling")
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--repeats", type=int, default=7, help="runs of the exact baselines and the build; the fastest is reported")
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()

    if args.bin:
        if not args.cols:
            p.error("--bin needs --cols")
        x, y = load_bin(args.bin, args.cols, args.target_col)
    elif args.csv:
        x, y = load_csv(args.csv, args.target_col, args.skiprows)
    else:
        p.error("give --csv or --bin")
    a, x_test = standardise(x, args.train_rows)
    del x
    y_mean = y[: args.train_rows].mean()
    b, y_test = y[: args.train_rows] - y_mean, y[args.train_rows :] - y_mean
    m, n = a.shape
    hw = default_hardware()
    print(f"{args.name}: train {m:,} x {n}, test {len(y_test):,}; "
          f"calibrated {hw.gflops:.0f} GFLOP/s, {hw.gbs:.1f} GB/s", flush=True)

    sig = spectrum(a)
    energy = np.cumsum(sig**2) / np.sum(sig**2)
    print(f"stable rank {np.sum(sig**2) / sig[0]**2:.2f}; energy in top-k: "
          + ", ".join(f"k={k}: {energy[min(k, n) - 1]:.3f}" for k in args.k), flush=True)
    null = float(np.sqrt(np.mean(y_test**2)))
    ols = rmse(x_test, y_test, truncated_solve_gram(a, b, n))
    print(f"test RMSE: predict-the-mean {null:.4f}, full least squares {ols:.4f}\n", flush=True)

    t_build, sampler = timed(lambda: NormSampler(a), args.repeats, reduce=min)
    samplers = {blk: NormSampler(a, row_norms_sq_=sampler.row_norms_sq, block_rows=blk) for blk in args.block_rows}
    results = []
    for k in args.k:
        k = min(k, n)
        t_gram, x_g = timed(lambda: truncated_solve_gram(a, b, k), args.repeats, reduce=min)
        t_rsvd, _ = timed(lambda: truncated_solve_randomized(a, b, k, np.random.default_rng(0)), args.repeats, reduce=min)
        exact_rmse, exact_res = rmse(x_test, y_test, x_g), relative_residual(a, b, x_g)
        for eps, blk in itertools.product(args.eps, args.block_rows):
            smp = samplers[blk]
            times, rmses, excess, gaps, ses, trusts, louts, rows = [], [], [], [], [], [], [], 0
            for seed in range(args.seeds):
                t, (xs, rep) = timed(lambda: solve(a, b, k, sampler=smp, eps=eps, seed=seed, policy="sampling"), 1)
                times.append(t)
                rmses.append(rmse(x_test, y_test, xs))
                excess.append(relative_residual(a, b, xs) / exact_res - 1.0)
                gaps.append(rep.spread)
                ses.append(rep.spread_se)
                trusts.append(bool(rep.trusted))
                louts.append(rep.loss_upper)
                rows = rep.rows_sketch
            _, rep_auto = solve(a, b, k, sampler=smp, eps=eps, seed=0, policy="auto")
            base = min(t_gram, t_rsvd)
            r = {"name": args.name, "m": m, "n": n, "k": k, "eps": eps, "block_rows": blk, "rows": rows,
                 "t_build": t_build, "t_query": statistics.median(times), "t_gram": t_gram, "t_rsvd": t_rsvd,
                 "speedup_query": base / statistics.median(times),
                 "speedup_one_shot": base / (statistics.median(times) + t_build),
                 "test_rmse_exact": exact_rmse, "test_rmse_sampled_mean": statistics.mean(rmses),
                 "test_rmse_sampled_sd": statistics.stdev(rmses) if len(rmses) > 1 else 0.0,
                 "test_rmse_delta": statistics.mean(rmses) / exact_rmse - 1.0,
                 "train_residual_excess": statistics.mean(excess),
                 "spread_max": max(gaps), "spread_se_max": max(ses), "loss_upper_max": max(louts), "trusted_seeds": sum(trusts),
                 "seeds": len(trusts), "eff_block": smp.effective_block_rows(rows),
                 "test_rmse_delta_worst": max(rmses) / exact_rmse - 1.0, "auto_path": rep_auto.path, "auto_reason": rep_auto.reason,
                 "entries_read_fraction": rep_auto.entries_read / (m * n) if rep_auto.path == "sampling" else None}
            results.append(r)
            print(f"k={k:<3} eps={eps:<5} block={blk:<5} rows={rows:>6,} | test RMSE exact {exact_rmse:.4f} sampled "
                  f"{r['test_rmse_sampled_mean']:.4f}±{r['test_rmse_sampled_sd']:.4f} ({r['test_rmse_delta']:+.2%}) | "
                  f"eff.block {r['eff_block']} worst {r['test_rmse_delta_worst']:+.2%} spread {r['spread_max']:.4f} "
                  f"se {r['spread_se_max']:.4f} loss bound {r['loss_upper_max']:.4f} trusted {r['trusted_seeds']}/{r['seeds']} | query {r['t_query']*1000:.1f} ms vs {base*1000:.1f} ms "
                  f"({r['speedup_query']:.1f}x) | auto: {rep_auto.path}", flush=True)

    lines = ["| k | eps | block rows | rows | test RMSE exact | test RMSE sampled (mean ± sd) | Δ test RMSE | train residual excess | "
             "query | best CPU baseline | speedup (query / one-shot) | max est. distance | max se | max loss bound | trusted seeds | "
             "effective block | worst-seed Δ | auto |",
             "|" + " --- |" * 18]
    for r in results:
        base = min(r["t_gram"], r["t_rsvd"])
        lines.append(f"| {r['k']} | {r['eps']} | {r['block_rows']} | {r['rows']:,} | {r['test_rmse_exact']:.4f} | "
                     f"{r['test_rmse_sampled_mean']:.4f} ± {r['test_rmse_sampled_sd']:.4f} | {r['test_rmse_delta']:+.2%} | "
                     f"{r['train_residual_excess']:+.2%} | {r['t_query']*1000:.1f} ms | {base*1000:.1f} ms | "
                     f"{r['speedup_query']:.1f}x / {r['speedup_one_shot']:.1f}x | {r['spread_max']:.4f} | "
                     f"{r['spread_se_max']:.4f} | {r['loss_upper_max']:.4f} | {r['trusted_seeds']}/{r['seeds']} | {r['eff_block']} | "
                     f"{r['test_rmse_delta_worst']:+.2%} | {r['auto_path']} |")
    header = (f"{args.name}: train {m:,} x {n}, test {len(y_test):,}. Test RMSE: predict-the-mean {null:.4f}, "
              f"full least squares {ols:.4f}. Stable rank {np.sum(sig**2) / sig[0]**2:.2f}.\n")
    print("\n" + header + "\n".join(lines))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.with_suffix(".md").write_text(header + "\n" + "\n".join(lines) + "\n")
        args.out.with_suffix(".json").write_text(json.dumps({"name": args.name, "null_rmse": null, "ols_rmse": ols,
                                                             "singular_values": sig.tolist(), "results": results}, indent=2))


if __name__ == "__main__":
    main()
