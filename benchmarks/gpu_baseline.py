"""GPU baselines for the truncated (rank-k) least-squares problem that qernel solves on the CPU.

Standalone: needs only NumPy and PyTorch, so it can be copied to any machine with an NVIDIA GPU. It uses the same
data conventions as ``real_data.py``: a raw float32 file from ``csv_to_bin.py``, features z-scored
with training statistics, the target centred on the training mean, the first ``--train-rows`` rows for training and the
rest for held-out RMSE.

What is timed (every GPU timing is bracketed by ``torch.cuda.synchronize``; warm-up calls are excluded):

* ``exact, resident``  one pass over A already on the GPU: chunked fp32 products summed into float64 (the same
                       arithmetic shape as qernel's C Gram: float chunks, float64 accumulation), an n x n eigh on the
                       GPU, then ``x = V_k (L_k + ridge)^-1 V_k^T A^T b``.
* ``exact, eigh on CPU``  the same pass, with the n x n eigendecomposition done by NumPy on the host.
* ``exact + copy``     the same, charged with copying A to the GPU first (from ordinary or from pinned host memory).
* ``sampled``          the importance-sampled solve (norm-proportional rows, weights 1/sqrt(r p)), on the GPU: a
                       sketch sample gives the top-k subspace, a second sample solves the problem inside it. This is
                       **not** qernel's query: it has no validation sample, no quality gate and no fallback, so it is
                       a speed reference for the sampling idea on a GPU, not an answer you could ship. ``build`` is the
                       row-norm pass and the cumulative sum, paid once per matrix.

The float64 reference solution is computed on the host with chunked float64 products; it is also timed, as the
NumPy-on-this-host CPU baseline. Accuracy is reported as held-out RMSE and as the relative distance from the reference.

    python gpu_baseline.py --name HIGGS --bin higgs.f32 --cols 29 --target-col 0 --train-rows 10500000 \\
        --k 5 20 --eps 0.1 0.05 --out higgs_gpu.json
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from functools import partial
from pathlib import Path

import numpy as np
import torch


def load(path: Path, cols: int, target_col: int, train_rows: int):
    """Features (z-scored with training statistics, float32) and centred targets, as in ``real_data.py``."""
    raw = np.fromfile(path, dtype=np.float32).reshape(-1, cols)
    target_col %= cols
    y = raw[:, target_col].astype(np.float64)
    x = np.ascontiguousarray(np.delete(raw, target_col, axis=1))
    del raw
    mu = x[:train_rows].mean(axis=0, dtype=np.float64)
    sd = x[:train_rows].std(axis=0, dtype=np.float64)
    sd[sd == 0] = 1.0
    for lo in range(0, x.shape[0], 1 << 16):
        x[lo : lo + (1 << 16)] = (x[lo : lo + (1 << 16)] - mu) / sd
    ym = y[:train_rows].mean()
    return x[:train_rows], y[:train_rows] - ym, x[train_rows:], y[train_rows:] - ym


def truncate(evals: np.ndarray, evecs: np.ndarray, atb: np.ndarray, k: int, ridge: float) -> np.ndarray:
    """``x = V_k (L_k + ridge)^-1 V_k^T A^T b`` from the Gram matrix's eigendecomposition, dropping eigenvalues
    below rounding noise (the same rule as ``truncated_solve_gram``)."""
    order = np.argsort(evals)[::-1][:k]
    lam, v = evals[order], evecs[:, order]
    keep = lam > len(evals) * np.finfo(np.float64).eps * max(lam[0], 0.0)
    lam, v = lam[keep], v[:, keep]
    return v @ ((v.T @ atb) / (lam + ridge))


def cpu_reference(a: np.ndarray, b: np.ndarray, chunk: int = 1 << 18):
    """Float64 Gram and A^T b on the host (chunked), the reference solution's inputs."""
    n = a.shape[1]
    g, atb = np.zeros((n, n)), np.zeros(n)
    for lo in range(0, a.shape[0], chunk):
        c = a[lo : lo + chunk].astype(np.float64)
        g += c.T @ c
        atb += c.T @ b[lo : lo + chunk]
    return g, atb


def gram_gpu(a, b32, chunk: int):
    """Chunked fp32 products summed into float64 on the device."""
    n = a.shape[1]
    g = torch.zeros(n, n, dtype=torch.float64, device=a.device)
    atb = torch.zeros(n, dtype=torch.float64, device=a.device)
    for lo in range(0, a.shape[0], chunk):
        c = a[lo : lo + chunk]
        g += (c.T @ c).double()
        atb += (c.T @ b32[lo : lo + chunk]).double()
    return g, atb


def eigh_gpu(g: torch.Tensor):
    evals, evecs = torch.linalg.eigh(g)
    return evals.cpu().numpy(), evecs.cpu().numpy()


def exact_copy(a_host: torch.Tensor, device, b32, k: int, ridge: float, chunk: int):
    """The exact solve charged with copying A to the device first (the n x n eigh runs on the host)."""
    return exact_gpu(a_host.to(device), b32, k, ridge, chunk, "cpu")


def exact_gpu(a, b32, k: int, ridge: float, chunk: int, eigh_on: str):
    g, atb = gram_gpu(a, b32, chunk)
    evals, evecs = eigh_gpu(g) if eigh_on == "gpu" else np.linalg.eigh(g.cpu().numpy())
    return truncate(evals, evecs, atb.cpu().numpy(), k, ridge)


class GpuSampler:
    """Row norms and their running sum on the device; ``draw`` samples rows proportionally to squared norm."""

    def __init__(self, a, chunk: int):
        parts = [(a[lo : lo + chunk].square().sum(dim=1)).double() for lo in range(0, a.shape[0], chunk)]
        self.norms = torch.cat(parts)
        self.cdf = torch.cumsum(self.norms, dim=0)
        self.fro_sq = self.cdf[-1]
        self.m = a.shape[0]

    def draw(self, count: int, gen: torch.Generator):
        u = torch.rand(count, dtype=torch.float64, device=self.cdf.device, generator=gen) * self.fro_sq
        idx = torch.searchsorted(self.cdf, u, right=True).clamp_(max=self.m - 1)
        p = self.norms[idx] / self.fro_sq
        return idx, (1.0 / torch.sqrt(count * p)).float()


def sampled_gpu(a, b32, smp: GpuSampler, k: int, rows: int, seed: int, ridge: float = 0.0):
    gen = torch.Generator(device=a.device)
    gen.manual_seed(seed)
    idx, w = smp.draw(rows, gen)
    s = a[idx] * w[:, None]
    evals, evecs = torch.linalg.eigh((s.T @ s).double())
    v = evecs[:, torch.argsort(evals, descending=True)[: min(k, a.shape[1])]]
    idx2, w2 = smp.draw(rows, gen)
    z = ((a[idx2] @ v.float()) * w2[:, None]).double()
    ztz = z.T @ z + ridge * torch.eye(v.shape[1], dtype=torch.float64, device=a.device)
    coef = torch.linalg.lstsq(ztz.cpu(), (z.T @ (b32[idx2].double() * w2.double())).cpu()[:, None]).solution[:, 0]
    return (v.cpu() @ coef).numpy()


def timed(fn, reps: int, gpu: bool = True, warm: int = 2):
    for _ in range(warm):
        fn()
    ts, out = [], None
    for _ in range(reps):
        if gpu:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = fn()
        if gpu:
            torch.cuda.synchronize()
        ts.append(time.perf_counter() - t0)
    return {"median": statistics.median(ts), "min": min(ts), "max": max(ts), "reps": reps}, out


def rmse(x_test: np.ndarray, y_test: np.ndarray, coef: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(x_test, np.float64) @ coef - y_test) ** 2)))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", default="dataset")
    p.add_argument("--bin", type=Path, required=True)
    p.add_argument("--cols", type=int, required=True)
    p.add_argument("--target-col", type=int, default=0)
    p.add_argument("--train-rows", type=int, required=True)
    p.add_argument("--k", type=int, nargs="+", default=[5, 20])
    p.add_argument("--eps", type=float, nargs="+", default=[0.1, 0.05])
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--reps", type=int, default=15)
    p.add_argument("--chunk", type=int, default=1 << 20, help="rows per GPU product")
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = False  # keep fp32 products honest on Ampere and later
    dev = torch.device("cuda")
    a, b, x_test, y_test = load(args.bin, args.cols, args.target_col, args.train_rows)
    m, n = a.shape
    info = {"name": args.name, "m": m, "n": n, "test_rows": len(y_test), "gpu": torch.cuda.get_device_name(0),
            "torch": torch.__version__, "cuda": torch.version.cuda, "chunk": args.chunk, "results": []}
    print(f"{args.name}: train {m:,} x {n}, test {len(y_test):,} | {info['gpu']} | torch {info['torch']}", flush=True)

    t_ref, (g64, atb64) = timed(lambda: cpu_reference(a, b), 2, gpu=False, warm=0)
    info["cpu_numpy_f64_gram"] = t_ref
    ref_eig = np.linalg.eigh(g64)
    print(f"host float64 Gram pass (NumPy, this machine's CPU): {t_ref['min'] * 1e3:.0f} ms", flush=True)

    a_pageable = torch.from_numpy(a)  # a view of the host array: copying it is an ordinary pageable copy
    a_dev = a_pageable.to(dev)
    b32 = torch.from_numpy(b.astype(np.float32)).to(dev)
    a_pin = a_pageable.pin_memory()
    t_h2d, _ = timed(partial(a_pageable.to, dev), 5)
    t_h2d_pin, _ = timed(partial(a_pin.to, dev), 5)
    info["copy"] = {"pageable": t_h2d, "pinned": t_h2d_pin, "gb": a.nbytes / 1e9}
    print(f"copy A to GPU: pageable {t_h2d['median'] * 1e3:.0f} ms, pinned {t_h2d_pin['median'] * 1e3:.0f} ms "
          f"({a.nbytes / 1e9:.2f} GB)", flush=True)

    t_build, smp = timed(lambda: GpuSampler(a_dev, args.chunk), args.reps)
    info["sampler_build"] = t_build
    print(f"sampler build (row norms + running sum, on GPU): {t_build['median'] * 1e3:.1f} ms", flush=True)

    for k in args.k:
        k = min(k, n)
        x_ref = truncate(*ref_eig, atb64, k, 0.0)
        ref_norm = float(np.linalg.norm(x_ref))
        row = {"k": k, "rmse_ref": rmse(x_test, y_test, x_ref)}
        for label, fn in {
            "exact_resident": partial(exact_gpu, a_dev, b32, k, 0.0, args.chunk, "gpu"),
            "exact_resident_cpu_eigh": partial(exact_gpu, a_dev, b32, k, 0.0, args.chunk, "cpu"),
            "exact_copy_pageable": partial(exact_copy, a_pageable, dev, b32, k, 0.0, args.chunk),
            "exact_copy_pinned": partial(exact_copy, a_pin, dev, b32, k, 0.0, args.chunk),
        }.items():
            t, x = timed(fn, args.reps if "copy" not in label else 5)
            row[label] = {**t, "rmse": rmse(x_test, y_test, x), "rel_dist": float(np.linalg.norm(x - x_ref)) / ref_norm}
            print(f"k={k:<3} {label:<24} {t['median'] * 1e3:8.1f} ms (min {t['min'] * 1e3:.1f}) | test RMSE "
                  f"{row[label]['rmse']:.4f} (ref {row['rmse_ref']:.4f}) | rel. dist {row[label]['rel_dist']:.1e}", flush=True)
        row["sampled"] = []
        for eps in args.eps:
            rows = math.ceil(4 * k / eps**2)
            ts, rm, dist = [], [], []
            for seed in range(args.seeds):
                t, x = timed(partial(sampled_gpu, a_dev, b32, smp, k, rows, seed), 5)
                ts.append(t["median"])
                rm.append(rmse(x_test, y_test, x))
                dist.append(float(np.linalg.norm(x - x_ref)) / ref_norm)
            s = {"eps": eps, "rows": rows, "query_median": statistics.median(ts), "query_max": max(ts),
                 "rmse_mean": statistics.mean(rm), "rmse_worst": max(rm), "rel_dist_max": max(dist),
                 "delta_rmse_mean": statistics.mean(rm) / row["rmse_ref"] - 1.0,
                 "delta_rmse_worst": max(rm) / row["rmse_ref"] - 1.0}
            row["sampled"].append(s)
            print(f"k={k:<3} sampled eps={eps:<5} rows={rows:>6,} {s['query_median'] * 1e3:8.1f} ms | test RMSE "
                  f"{s['rmse_mean']:.4f} (delta {s['delta_rmse_mean']:+.2%}, worst {s['delta_rmse_worst']:+.2%}) | "
                  f"max rel. dist {s['rel_dist_max']:.1e}", flush=True)
        info["results"].append(row)
    if args.out:
        args.out.write_text(json.dumps(info, indent=1))
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
