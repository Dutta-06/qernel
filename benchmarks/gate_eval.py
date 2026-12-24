from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
from benchmarks.real_data import load_bin, load_csv, standardise

import time

from qernel import NormSampler, solve
from qernel.cost_model import default_rows
from qernel.lowrank import sketch_subspace
from qernel.quality import sampled_solve_with_check
from qernel.solvers import gram_and_atb, solve_in_subspace_sampled, truncated_solve_gram
from qernel.synthetic import low_rank_problem


def ranks(v: np.ndarray) -> np.ndarray:
    return np.argsort(np.argsort(v)).astype(float)


def spearman(x, y) -> float:
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3:
        return float("nan")
    return float(np.corrcoef(ranks(x[ok]), ranks(y[ok]))[0, 1])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="dataset")
    p.add_argument("--csv", type=Path)
    p.add_argument("--bin", type=Path)
    p.add_argument("--cols", type=int)
    p.add_argument("--target-col", type=int, default=0)
    p.add_argument("--train-rows", type=int)
    p.add_argument("--synthetic", choices=["gapped", "broad", "decay"],
                   help="gapped: rank 8; broad: rank 64 flat balanced; decay: rank 64, random target, singular scales --decay**i")
    p.add_argument("--decay", type=float, default=0.95, help="spectrum decay of --synthetic decay")
    p.add_argument("--pseed", type=int, default=3, help="seed of the synthetic problem")
    p.add_argument("--loss-tols", type=float, nargs="+", default=[0.01, 0.02, 0.03],
                   help="tolerances to try for the loss-noise gate (relative loss excess over the exact answer's)")
    p.add_argument("--e2e-loss-tol", type=float, default=0.03,
                   help="loss_tol of the end-to-end solve(policy='auto') call (None = distance only: pass a negative number)")
    p.add_argument("--bad-loss", type=float, default=0.02,
                   help="an answer is bad by loss when its residual energy exceeds the exact answer's by more than this fraction")
    p.add_argument("--m", type=int, default=400_000, help="rows of the synthetic problem")
    p.add_argument("--n", type=int, default=128, help="columns of the synthetic problem (wide: 1024)")
    p.add_argument("--method", choices=["auto", "exact", "iterative"], default="auto",
                   help="subspace route of the new gate's check (the end-to-end solve() call always uses auto)")
    p.add_argument("--k", type=int, nargs="+", default=[5, 20])
    p.add_argument("--eps", type=float, nargs="+", default=[0.3, 0.2, 0.1, 0.05])
    p.add_argument("--block-rows", type=int, nargs="+", default=[1, 585])
    p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--splits", type=int, default=4)
    p.add_argument("--tol", type=float, default=0.01, help="tolerance of the new gate (the library default)")
    p.add_argument("--bad", type=float, default=0.02)
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()

    if args.synthetic:
        rank, balanced = {"gapped": (8, False), "broad": (64, True), "decay": (64, False)}[args.synthetic]
        decay = args.decay if args.synthetic == "decay" else 1.0
        a, b, _ = low_rank_problem(args.m, args.n, rank, decay=decay, noise=0.05, balanced=balanced, seed=args.pseed, dtype=np.float32)
        args.k = [8] if args.k == [5, 20] else args.k
    else:
        x, y = load_csv(args.csv, args.target_col) if args.csv else load_bin(args.bin, args.cols, args.target_col)
        a, _ = standardise(x, args.train_rows)
        b = y[: args.train_rows] - y[: args.train_rows].mean()
        del x
    m, n = a.shape
    print(f"{args.name}: {m:,} x {n} {a.dtype}, check route requested: {args.method}", flush=True)

    g, c = gram_and_atb(a, b)
    bb = float(b @ b)
    base = NormSampler(a)

    def rho(x):
        return float((x @ g @ x - 2 * c @ x + bb) / bb)

    rows_out = []
    for k in args.k:
        k = min(k, n)
        xs = truncated_solve_gram(a, b, k)
        rho_star = rho(xs)

        def truth(x):
            d = x - xs
            return rho(x) / rho_star - 1.0, float(d @ g @ d / (rho_star * bb))

        for eps, cap in itertools.product(args.eps, args.block_rows):
            smp = NormSampler(a, row_norms_sq_=base.row_norms_sq, block_rows=cap)
            rows = min(m, default_rows(k, eps))
            for seed in range(args.seeds):
                rng = np.random.default_rng(1000 * seed + 1)
                sk = sketch_subspace(smp, k, rows, rng)
                x_old = solve_in_subspace_sampled(smp, b, sk, rows, rng)
                ex_o, d_o = truth(x_old)
                x_new, _, ck = sampled_solve_with_check(smp, b, k, rows, np.random.default_rng(1000 * seed + 2), splits=args.splits, method=args.method)
                ex_n, d_n = truth(x_new)
                t0 = time.perf_counter()
                x_auto, rep = solve(a, b, k, sampler=smp, eps=eps, seed=seed, policy="auto", min_speedup=0.0,
                                    loss_tol=None if args.e2e_loss_tol < 0 else args.e2e_loss_tol)
                t_auto = time.perf_counter() - t0
                if rep.path == "sampling":
                    retried = rep.rows_sketch > rows
                    auto_dist = truth(x_auto)[1]
                else:
                    passes = 1 if rep.path == "gram" else 5
                    retried = rep.entries_read - passes * m * n > 1.01 * (2 * rows + max(512, rows)) * n
                    auto_dist = truth(x_auto)[1]
                rows_out.append({
                    "auto_path": rep.path, "auto_rows": rep.rows_sketch, "auto_retried": bool(retried),
                    "auto_dist": auto_dist, "auto_excess": truth(x_auto)[0], "auto_seconds": t_auto,
                    "k": k, "eps": eps, "cap": cap, "eff_block": smp.effective_block_rows(rows), "rows": rows, "seed": seed,
                    "old_trusted": bool(sk.trusted(0.02)), "old_gap": sk.energy_gap, "old_se": sk.held_out_se,
                    "old_excess": ex_o, "old_dist": d_o,
                    "new_excess_hat": ck.excess, "new_excess_se": ck.excess_se, "new_spread_hat": ck.spread, "new_spread_se": ck.spread_se,
                    "new_trusted_excess": bool(ck.excess + 2 * ck.excess_se <= 0.02), "new_trusted_spread": ck.trusted(args.tol),
                    "new_excess": ex_n, "new_dist": d_n, "method": ck.method,
                    "new_loss_sd": ck.loss_sd,
                })
            print(f"k={k} eps={eps} cap={cap} done", flush=True)

    R = rows_out
    print(f"\n{args.name}: {len(R)} runs, bad = true error > {args.bad}; "
          f"check route used: {sorted({r['method'] for r in R})}")
    print("true error of the answers: median dist old {:.4f} new {:.4f}; share bad by dist old {:.0%} new {:.0%}; by |excess| old {:.0%} new {:.0%}".format(
        np.median([r["old_dist"] for r in R]), np.median([r["new_dist"] for r in R]),
        np.mean([r["old_dist"] > args.bad for r in R]), np.mean([r["new_dist"] > args.bad for r in R]),
        np.mean([abs(r["old_excess"]) > args.bad for r in R]), np.mean([abs(r["new_excess"]) > args.bad for r in R])))
    summary = {}
    for label, trusted, err in [
        ("energy audit (old, tol 0.02)", "old_trusted", "old_dist"),
        ("paired excess (dropped, tol 0.02)", "new_trusted_excess", "new_dist"),
        (f"split spread (new gate, tol {args.tol})", "new_trusted_spread", "new_dist"),
    ]:
        acc = np.array([r[trusted] for r in R])
        bad = np.array([r[err] > args.bad for r in R])
        fa, fr = int(np.sum(acc & bad)), int(np.sum(~acc & ~bad))
        summary[label] = {"accepted": int(acc.sum()), "false_accepts": fa, "bad": int(bad.sum()),
                          "rejected": int((~acc).sum()), "false_rejects": fr, "fine": int((~bad).sum())}
        print(f"{label:32s} accepted {acc.sum():3d}/{len(R)} (of which bad: {fa:3d} of {bad.sum():3d} bad answers) | "
              f"rejected {(~acc).sum():3d} (of which fine: {fr:3d} of {(~bad).sum():3d} fine answers)")
    print(f"\nloss view: bad by loss = residual energy more than {args.bad_loss:.0%} above the exact answer's (about +{args.bad_loss / 2:.0%} RMSE);"
          f" bad by distance = dist > {args.bad}")
    dist_bad = np.array([r["new_dist"] > args.bad for r in R])
    loss_bad = np.array([r["new_excess"] > args.bad_loss for r in R])
    either = dist_bad | loss_bad
    print(f"  bad by distance {dist_bad.sum()}, bad by loss {loss_bad.sum()}, both {(dist_bad & loss_bad).sum()}, either {either.sum()} of {len(R)}")
    gates = {"distance gate (the library default so far)": np.array([r["new_trusted_spread"] for r in R])}
    for tol in args.loss_tols:
        lg = np.array([np.isfinite(r["new_loss_sd"]) and r["new_spread_hat"] + 2 * r["new_loss_sd"] <= tol for r in R])
        gates[f"loss gate alone, tol {tol}"] = lg
        gates[f"distance AND loss gate, tol {tol}"] = lg & gates["distance gate (the library default so far)"]
    loss_summary = {}
    for label, acc in gates.items():
        fa_d, fa_l, fa_e = int((acc & dist_bad).sum()), int((acc & loss_bad).sum()), int((acc & either).sum())
        fr = int((~acc & ~either).sum())
        loss_summary[label] = {"accepted": int(acc.sum()), "bad_by_dist_accepted": fa_d, "bad_by_loss_accepted": fa_l,
                               "either_accepted": fa_e, "fine_rejected": fr, "fine": int((~either).sum())}
        print(f"  {label:45s} accepted {acc.sum():3d}/{len(R)} | bad accepted: by distance {fa_d:2d} of {dist_bad.sum():3d}, by loss {fa_l:2d} of {loss_bad.sum():3d}, either {fa_e:2d} of {either.sum():3d} | fine rejected {fr:3d} of {(~either).sum():3d}")
    sd = np.array([r["new_loss_sd"] for r in R]); ex = np.array([r["new_excess"] for r in R]); spr = np.array([r["new_spread_hat"] for r in R])
    ok = np.isfinite(sd)
    print(f"  loss_sd calibration: |excess - spread| <= 2 loss_sd in {np.mean(np.abs(ex[ok] - spr[ok]) <= 2 * sd[ok]):.0%} of runs; "
          f"median loss_sd {np.median(sd[ok]):.4f}, median |excess| {np.median(np.abs(ex)):.4f}")
    summary["loss_view"] = loss_summary
    A = np.array([r["auto_path"] == "sampling" for r in R])
    A_bad = np.array([r["auto_dist"] > args.bad for r in R])
    A_bad_loss = np.array([r["auto_excess"] > args.bad_loss for r in R])
    A_retry = np.array([r["auto_retried"] for r in R])
    print(f"end to end, solve(policy='auto', min_speedup=0, loss_tol={None if args.e2e_loss_tol < 0 else args.e2e_loss_tol}): "
          f"sampling kept {A.sum()}/{len(R)} "
          f"({(A & A_retry).sum()} of them after a retry), fell back {(~A).sum()} ({(~A & A_retry).sum()} after a retry); "
          f"returned answers bad by distance (> {args.bad}): {(A_bad).sum()} (all sampled: {(A & A_bad).sum()}), "
          f"bad by loss (> {args.bad_loss}): {(A_bad_loss).sum()} (all sampled: {(A & A_bad_loss).sum()}); "
          f"median seconds {np.median([r['auto_seconds'] for r in R]):.3f}")
    print("Spearman, predicted vs true dist: energy gap {:+.2f}, paired excess {:+.2f}, split spread {:+.2f}".format(
        spearman([r["old_gap"] + 2 * r["old_se"] for r in R], [r["old_dist"] for r in R]),
        spearman([r["new_excess_hat"] for r in R], [r["new_dist"] for r in R]),
        spearman([r["new_spread_hat"] for r in R], [r["new_dist"] for r in R])))
    ratio = [r["new_spread_hat"] / r["new_dist"] for r in R if r["new_dist"] > 1e-6]
    print(f"split spread / true dist: median {np.median(ratio):.2f}, 10-90% {np.percentile(ratio, 10):.2f} to {np.percentile(ratio, 90):.2f}")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.with_suffix(".json").write_text(json.dumps({"name": args.name, "bad": args.bad, "summary": summary, "runs": R}, indent=1))


if __name__ == "__main__":
    main()
