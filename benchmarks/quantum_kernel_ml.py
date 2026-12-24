from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from qernel import mps
from qernel.qkernel import feature_states

HIGGS = Path("/tmp/claude-0/s/721634936257/scratchpad/higgs_bin/higgs.f32")
COLS = 29


def load(path: Path, rows: int, offset: int) -> tuple[np.ndarray, np.ndarray]:
    raw = np.memmap(path, dtype=np.float32, mode="r").reshape(-1, COLS)[offset : offset + rows]
    return np.asarray(raw[:, 1:], dtype=np.float64), np.where(raw[:, 0] > 0.5, 1.0, -1.0)


def auc(score: np.ndarray, y: np.ndarray) -> float:
    order = np.argsort(score, kind="stable")
    ranks = np.empty(len(score))
    ranks[order] = np.arange(1, len(score) + 1)
    s = score[order]
    start = 0
    for end in np.flatnonzero(np.diff(s) != 0).tolist() + [len(s) - 1]:
        if end > start:
            ranks[order[start : end + 1]] = 0.5 * (start + end) + 1.0
        start = end + 1
    pos = y > 0
    npos, nneg = int(pos.sum()), int((~pos).sum())
    return float((ranks[pos].sum() - npos * (npos + 1) / 2) / (npos * nneg))


class Ridge:

    def __init__(self, k_train: np.ndarray, y: np.ndarray):
        self.w, self.v = np.linalg.eigh(k_train)
        self.proj = self.v.T @ y
        self.m = len(y)

    def alpha(self, lam: float) -> np.ndarray:
        return self.v @ (self.proj / (np.maximum(self.w, 0.0) + lam * self.m))


LAMBDAS = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)


def pick(k_train, k_val, k_test, y_train, y_val, y_test):
    ridge = Ridge(k_train, y_train)
    best = None
    for lam in LAMBDAS:
        a = ridge.alpha(lam)
        v = auc(k_val @ a, y_val)
        if best is None or v > best[0]:
            best = (v, lam, a)
    v, lam, a = best
    s = k_test @ a
    return v, auc(s, y_test), float(np.mean(np.sign(s) == y_test)), lam


def standardise(train, *others):
    mu, sd = train.mean(axis=0), train.std(axis=0)
    sd[sd == 0] = 1.0
    return [(x - mu) / sd for x in (train, *others)]


def sigmoid_angles(z: np.ndarray, scale: float) -> np.ndarray:
    return scale * np.pi / (1.0 + np.exp(-z))


def rbf(a: np.ndarray, b: np.ndarray, gamma: float) -> np.ndarray:
    d2 = (a * a).sum(1)[:, None] + (b * b).sum(1)[None, :] - 2.0 * a @ b.T
    return np.exp(-gamma * np.maximum(d2, 0.0))


def quantum_gram(parts, reps, scale):
    z_tr, z_va, z_te = parts
    s_tr = feature_states(sigmoid_angles(z_tr, scale), reps)
    s_va = feature_states(sigmoid_angles(z_va, scale), reps)
    s_te = feature_states(sigmoid_angles(z_te, scale), reps)
    t = time.perf_counter()
    k_tr = mps.fidelity_matrix(s_tr)
    k_va = mps.fidelity_matrix(s_va, s_tr)
    k_te = mps.fidelity_matrix(s_te, s_tr)
    dt = time.perf_counter() - t
    bond = max(s.info().bond_max for s in s_tr[:20])
    pairs = k_tr.size // 2 + k_va.size + k_te.size
    for s in (*s_tr, *s_va, *s_te):
        s.close()
    return k_tr, k_va, k_te, dt, pairs, bond


def run_seed(seed, m_train, m_val, m_test, feats, scales, reps_list, gammas):
    x, y = load(HIGGS, m_train + m_val + m_test, 1_000_000 + seed * 200_000)
    x = x[:, feats]
    tr, va, te = slice(0, m_train), slice(m_train, m_train + m_val), slice(m_train + m_val, None)
    z_tr, z_va, z_te = standardise(x[tr], x[va], x[te])
    y_tr, y_va, y_te = y[tr], y[va], y[te]
    d = x.shape[1]
    out = {}

    a_tr, a_va, a_te = (np.hstack([z, np.ones((len(z), 1))]) for z in (z_tr, z_va, z_te))
    out["linear"] = pick(a_tr @ a_tr.T, a_va @ a_tr.T, a_te @ a_tr.T, y_tr, y_va, y_te) + ({},)

    best = None
    for g in gammas:
        r = pick(rbf(z_tr, z_tr, g / d), rbf(z_va, z_tr, g / d), rbf(z_te, z_tr, g / d), y_tr, y_va, y_te) + ({"gamma": g},)
        if best is None or r[0] > best[0]:
            best = r
    out["rbf"] = best

    best, gram_s, pair_count, grid = None, 0.0, 0, []
    for reps in reps_list:
        for scale in scales:
            k_tr, k_va, k_te, dt, pairs, bond = quantum_gram((z_tr, z_va, z_te), reps, scale)
            gram_s += dt
            pair_count += pairs
            r = pick(k_tr, k_va, k_te, y_tr, y_va, y_te) + ({"reps": reps, "scale": scale, "bond": bond, "offdiag_mean": float((k_tr.sum() - m_train) / (m_train * (m_train - 1)))},)
            grid.append((reps, scale, r[0], r[1]))
            if best is None or r[0] > best[0]:
                best = r
                keep = (k_tr, k_va, k_te)
    out["quantum"] = best
    out["quantum_grid"] = grid
    out["quantum_gram_s"], out["quantum_pairs"] = gram_s, pair_count

    rng = np.random.default_rng(seed)
    y_shuf = rng.permutation(y_tr)
    out["quantum_shuffled_test_auc"] = pick(keep[0], keep[1], keep[2], y_shuf, rng.permutation(y_va), y_te)[1]
    return out


def null_check(report_path: Path, shuffles: int, seeds: int):
    report = json.loads(report_path.read_text())
    p = report["protocol"]
    sets = {"7 high-level features": list(range(21, 28)), "all 28 features": list(range(28))}
    rows = []
    for row in report["runs"]:
        feats, m = sets[row["features"]], row["m_train"]
        aucs = []
        for seed in range(seeds):
            cfg = row["quantum"]["chosen"][seed]
            x, y = load(HIGGS, m + p["val"] + p["test"], 1_000_000 + seed * 200_000)
            x = x[:, feats]
            z_tr, z_va, z_te = standardise(x[:m], x[m : m + p["val"]], x[m + p["val"] :])
            y_tr, y_va, y_te = y[:m], y[m : m + p["val"]], y[m + p["val"] :]
            k_tr, k_va, k_te, *_ = quantum_gram((z_tr, z_va, z_te), cfg["reps"], cfg["scale"])
            w, v = np.linalg.eigh(k_tr)
            rng = np.random.default_rng(seed)
            for _ in range(shuffles):
                ys, yv = rng.permutation(y_tr), rng.permutation(y_va)
                proj = v.T @ ys
                best = max((auc(k_va @ (v @ (proj / (np.maximum(w, 0.0) + lam * m))), yv), lam) for lam in LAMBDAS)
                a = v @ (proj / (np.maximum(w, 0.0) + best[1] * m))
                aucs.append(auc(k_te @ a, y_te))
        out = {"features": row["features"], "m_train": m, "shuffles": len(aucs), "mean_auc": float(np.mean(aucs)), "std_auc": float(np.std(aucs)),
               "sem": float(np.std(aucs) / np.sqrt(len(aucs)))}
        rows.append(out)
        print(f"{row['features']:22s} m={m:5d} | {len(aucs)} shuffled fits: test AUC {out['mean_auc']:.4f} +- {out['sem']:.4f} (sd {out['std_auc']:.4f})", flush=True)
    path = report_path.with_name(report_path.stem + "_null.json")
    path.write_text(json.dumps(rows, indent=1))
    print(f"wrote {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--train", type=int, nargs="+", default=[500, 1500])
    ap.add_argument("--val", type=int, default=500)
    ap.add_argument("--test", type=int, default=2000)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--scales", type=float, nargs="+", default=[0.05, 0.1, 0.25, 0.5], help="bandwidths of the quantum feature map (angles are scale * pi * sigmoid(z))")
    ap.add_argument("--reps", type=int, nargs="+", default=[1, 2, 3], help="repetitions of the feature map")
    ap.add_argument("--sets", nargs="+", default=["7", "28"], choices=["7", "28"], help="7 high-level features, 28 features, or both")
    ap.add_argument("--null", type=Path, metavar="REPORT.json", help="run the multi-shuffle null check for the configurations a finished run chose")
    ap.add_argument("--shuffles", type=int, default=20)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    if args.null:
        return null_check(args.null, args.shuffles, args.seeds)
    if args.quick:
        args.seeds, args.train, args.val, args.test = 1, [300], 300, 500
    scales = tuple(args.scales)
    reps_list = tuple(args.reps)
    gammas = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0)
    sets = {"7 high-level features": list(range(21, 28)), "all 28 features": list(range(28))}
    sets = {name: f for name, f in sets.items() if name[0] in args.sets or (name.startswith("all") and "28" in args.sets)}
    report = {"protocol": {"val": args.val, "test": args.test, "seeds": args.seeds, "scales": scales, "reps": reps_list, "gammas": gammas, "lambdas": LAMBDAS}, "runs": []}
    print(f"HIGGS, kernel ridge, hyperparameters on validation AUC ({args.seeds} seeds, {args.val} val, {args.test} test rows)\n", flush=True)
    for name, feats in sets.items():
        for m in args.train:
            res = [run_seed(s, m, args.val, args.test, feats, scales, reps_list, gammas) for s in range(args.seeds)]
            row = {"features": name, "qubits": len(feats), "m_train": m}
            line = f"{name:22s} m={m:5d} |"
            for model in ("linear", "rbf", "quantum"):
                a = np.array([r[model][1] for r in res])
                acc = np.array([r[model][2] for r in res])
                row[model] = {"test_auc_mean": float(a.mean()), "test_auc_std": float(a.std()), "test_acc_mean": float(acc.mean()), "chosen": [r[model][4] for r in res]}
                line += f" {model} AUC {a.mean():.4f}+-{a.std():.4f} acc {acc.mean():.3f} |"
            row["quantum_shuffled_auc"] = [r["quantum_shuffled_test_auc"] for r in res]
            row["quantum_gram_s"] = [r["quantum_gram_s"] for r in res]
            row["quantum_pairs"] = [r["quantum_pairs"] for r in res]
            row["quantum_grid_seed0"] = res[0]["quantum_grid"]
            report["runs"].append(row)
            print(line, flush=True)
            print(f"{'':22s}          quantum: chosen {res[0]['quantum'][4]}; shuffled-label test AUC {np.mean(row['quantum_shuffled_auc']):.3f}; "
                  f"{np.mean(row['quantum_pairs']):.3g} overlaps in {np.mean(row['quantum_gram_s']):.1f} s over the whole grid", flush=True)
    if args.out:
        args.out.write_text(json.dumps(report, indent=1, default=float))
        print(f"wrote {args.out}")


if __name__ == "__main__":
    sys.exit(main())
