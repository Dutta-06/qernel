from __future__ import annotations

import argparse
import json
import platform
import os
import statistics
import time
from pathlib import Path

import numpy as np

from qernel import NormSampler, solve
from qernel.cost_model import default_hardware, default_rows, estimate
from qernel.solvers import relative_residual, truncated_solve_gram, truncated_solve_randomized
from qernel.synthetic import low_rank_problem


SETTLE = float(os.environ.get("QERNEL_BENCH_SETTLE", "0.3"))


def timed(fn, repeats: int):
    times, out = [], None
    for _ in range(repeats):
        time.sleep(SETTLE)
        t0 = time.perf_counter()
        out = fn()
        times.append(time.perf_counter() - t0)
    return statistics.median(times), out


def run_case(m, n, k, rank, decay, noise, eps, repeats, seed, balanced):
    a, b, _ = low_rank_problem(m, n, rank, decay=decay, noise=noise, seed=seed, balanced=balanced)
    hw = default_hardware()
    rows = min(m, default_rows(k, eps))
    est = estimate(m, n, k, rows, rows, hw)

    t_build, sampler = timed(lambda: NormSampler(a), 1)
    t_query, (x_s, rep_s) = timed(lambda: solve(a, b, k, sampler=sampler, eps=eps, seed=seed, policy="sampling"), repeats)
    t_gram, x_g = timed(lambda: truncated_solve_gram(a, b, k), repeats)
    t_rsvd, x_r = timed(lambda: truncated_solve_randomized(a, b, k, np.random.default_rng(seed)), repeats)
    x_a, rep_a = solve(a, b, k, sampler=sampler, eps=eps, seed=seed, policy="auto")

    res = {name: relative_residual(a, b, x) for name, x in [("sampling", x_s), ("gram", x_g), ("rsvd", x_r), ("auto", x_a)]}
    best_base = min(t_gram, t_rsvd)
    gain = best_base - t_query
    return {
        "m": m, "n": n, "k": k, "rank": rank, "decay": decay, "balanced": balanced, "noise": noise, "eps": eps, "rows": rows,
        "t_build": t_build, "t_query": t_query, "t_gram": t_gram, "t_rsvd": t_rsvd,
        "speedup_query_vs_best_baseline": best_base / t_query,
        "queries_to_repay_build": (t_build / gain) if gain > 0 else None,
        "entries_read_fraction": rep_s.entries_read / (m * n),
        "trusted": rep_s.trusted, "spread": rep_s.spread, "loss_upper": rep_s.loss_upper, "cond": rep_s.cond, "tail_energy": rep_s.tail_energy,
        "est_rel_residual": rep_s.est_rel_residual,
        "residual": res, "residual_excess_vs_exact": res["sampling"] / res["gram"] - 1.0,
        "auto_path": rep_a.path, "auto_reason": rep_a.reason,
        "predicted": {"gram": est.gram, "rsvd": est.randomized, "sampling_query": est.sampling, "sampling_build": est.sampling_build},
    }


def fmt(rows) -> str:
    head = ("| m | n | rank | decay | target | rows | build s | query s | gram s | rsvd s | query speedup | queries to repay build "
            "| entries read | est. distance from exact | loss bound | trusted | residual excess | auto chose |\n" + "|" + " --- |" * 18)
    lines = [head]
    for r in rows:
        repay = "never" if r["queries_to_repay_build"] is None else f"{r['queries_to_repay_build']:.1f}"
        lines.append(
            f"| {r['m']:,} | {r['n']} | {r['rank']} | {r['decay']} | {'balanced' if r['balanced'] else 'random'} | {r['rows']:,} | {r['t_build']:.3f} | {r['t_query']:.4f} | {r['t_gram']:.3f} "
            f"| {r['t_rsvd']:.3f} | {r['speedup_query_vs_best_baseline']:.1f}x | {repay} "
            f"| {r['entries_read_fraction']:.2%} | {r['spread']:.4f} | {r['loss_upper']:.4f} | {r['trusted']} | {r['residual_excess_vs_exact']:+.1%} | {r['auto_path']} |"
        )
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--m", type=int, nargs="+", default=[100_000, 400_000, 1_600_000])
    p.add_argument("--n", type=int, nargs="+", default=[128])
    p.add_argument("--balanced", action="store_true", help="target with equal energy on every singular direction")
    p.add_argument("--k", type=int, default=8)
    p.add_argument("--rank", type=int, default=None, help="signal rank of the synthetic matrix (default: k)")
    p.add_argument("--decay", type=float, nargs="+", default=[1.0, 0.7])
    p.add_argument("--noise", type=float, default=0.05)
    p.add_argument("--eps", type=float, default=0.1)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=Path(__file__).parent / "results" / "latest")
    args = p.parse_args()

    hw = default_hardware()
    print(f"machine: {platform.processor() or platform.machine()}, numpy {np.__version__}; "
          f"calibrated {hw.gflops:.0f} GFLOP/s, {hw.gbs:.1f} GB/s", flush=True)
    results = []
    for n, decay, m in [(n, d, m) for n in args.n for d in args.decay for m in args.m]:
        if True:
            r = run_case(m, n, args.k, args.rank or args.k, decay, args.noise, args.eps, args.repeats, args.seed, args.balanced)
            results.append(r)
            print(f"  m={m:>9,} n={n} decay={decay}: query {r['t_query']:.4f}s vs best baseline "
                  f"{min(r['t_gram'], r['t_rsvd']):.3f}s, excess residual {r['residual_excess_vs_exact']:+.1%}, "
                  f"auto -> {r['auto_path']}", flush=True)

    table = fmt(results)
    print("\n" + table)
    pred = ["", "Cost model, predicted vs measured seconds (query / gram / rsvd):", ""]
    for r in results:
        pr = r["predicted"]
        pred.append(f"- m={r['m']:,}, n={r['n']}, decay={r['decay']}: predicted {pr['sampling_query']:.4f} / {pr['gram']:.3f} / {pr['rsvd']:.3f}; "
                    f"measured {r['t_query']:.4f} / {r['t_gram']:.3f} / {r['t_rsvd']:.3f}")
    print("\n".join(pred))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    meta = {"numpy": np.__version__, "cpus": __import__("os").cpu_count(), "calibrated_gflops": hw.gflops, "calibrated_gbs": hw.gbs, "args": {k: str(v) for k, v in vars(args).items()}}
    args.out.with_suffix(".json").write_text(json.dumps({"meta": meta, "results": results}, indent=2))
    args.out.with_suffix(".md").write_text(table + "\n" + "\n".join(pred) + "\n")


if __name__ == "__main__":
    main()
