from __future__ import annotations

import time

import numpy as np

from .quality import (
    ConvergenceCheck,
    _draw_ids,
    _finish,
    _solve_normal,
    sampled_solve_with_check,
)
from .sampling import NormSampler
from .subspace import choose_method, top_subspace_from_gram

STAGES = ("draw", "gather", "copy", "gram", "eigh", "project", "small", "predict", "finish")


def _import_torch():
    try:
        import torch
    except ImportError as err:
        raise ImportError("qernel.hybrid needs PyTorch (pip install torch)") from err
    return torch


class HybridSolver:

    def __init__(self, sampler: NormSampler, device: str = "cuda", eigh_on: str = "device", precision: str = "float64"):
        if eigh_on not in ("device", "cpu"):
            raise ValueError("eigh_on must be 'device' or 'cpu'")
        if precision not in ("float64", "float32"):
            raise ValueError("precision must be 'float64' or 'float32'")
        self._torch = torch = _import_torch()
        self.sampler, self.eigh_on, self.precision = sampler, eigh_on, precision
        self.device = torch.device(device)
        self._pin = self.device.type == "cuda"
        self._np_dtype = np.float32 if sampler.a.dtype == np.float32 else np.float64
        self._t_dtype = torch.float32 if self._np_dtype is np.float32 else torch.float64
        self._rows = None
        self._vec = None
        self.route = ""
        self.stages: dict[str, float] = {}

    def _buffers(self, total_rows: int, vec_len: int):
        torch, n = self._torch, self.sampler.shape[1]
        if self._rows is None or self._rows.shape[0] < total_rows:
            self._rows = torch.empty((int(total_rows * 1.25) + 1, n), dtype=self._t_dtype, pin_memory=self._pin)
        if self._vec is None or self._vec.shape[0] < vec_len:
            self._vec = torch.empty(int(vec_len * 1.25) + 1, dtype=torch.float64, pin_memory=self._pin)
        return self._rows, self._vec

    def _take(self, dst: np.ndarray, indices: np.ndarray) -> None:
        a = self.sampler.a
        if a.dtype == self._np_dtype:
            np.take(a, indices, axis=0, out=dst, mode="clip")
        else:
            dst[:] = a[indices]

    def solve(self, b: np.ndarray, k: int, rows: int, rng: np.random.Generator, *, ridge: float = 0.0,
              solve_rows: int | None = None, val_rows: int | None = None, shrink: int = 4, splits: int = 4,
              profile: bool = False) -> tuple[np.ndarray, ConvergenceCheck]:
        if k < 1:
            raise ValueError("k must be >= 1")
        if shrink < 2 or not 1 <= splits <= shrink:
            raise ValueError("need shrink >= 2 and 1 <= splits <= shrink")
        torch, sampler, dev = self._torch, self.sampler, self.device
        n = sampler.shape[1]
        method = choose_method(rows, n, k)
        solve_rows = rows if solve_rows is None else solve_rows
        val_rows = max(512, rows) if val_rows is None else val_rows
        kk = min(k, n)
        f64 = torch.float64
        dense = f64 if self.precision == "float64" else torch.float32
        stages: dict[str, float] = dict.fromkeys(STAGES, 0.0)
        last = [time.perf_counter()]

        def mark(name: str) -> None:
            if profile:
                if dev.type == "cuda":
                    torch.cuda.synchronize()
                now = time.perf_counter()
                stages[name] += now - last[0]
                last[0] = time.perf_counter()

        def cpu_version():
            rng.bit_generator.state = state
            x, _, check = sampled_solve_with_check(sampler, b, k, rows, rng, ridge=ridge, solve_rows=solve_rows,
                                                   val_rows=val_rows, shrink=shrink, splits=splits, method=method)
            self.route, self.stages = "cpu-fallback", stages
            return x, check

        state = rng.bit_generator.state
        if method != "exact":
            return cpu_version()

        sk = sampler.sample_rows(rows, rng)
        sk_group = rng.permutation(sk.n_draws)[_draw_ids(sk)] % shrink
        so = sampler.sample_rows(solve_rows, rng)
        w_s_all = so.weights
        b_s_all = np.asarray(b[so.indices], dtype=np.float64)
        so_group = rng.permutation(so.n_draws)[_draw_ids(so)] % shrink
        counts_k = np.bincount(sk_group, minlength=shrink)
        if len(sk.indices) < n or counts_k.min() < n:
            return cpu_version()
        idx_v = sampler.uniform_rows(val_rows, rng)
        b_v = np.asarray(b[idx_v], dtype=np.float64)
        mark("draw")

        ord_k = np.argsort(sk_group, kind="stable")
        ord_s = np.argsort(so_group, kind="stable")
        idx_k, idx_s = sk.indices[ord_k], so.indices[ord_s]
        w_k, w_s, bw_s = sk.weights[ord_k], w_s_all[ord_s], (w_s_all * b_s_all)[ord_s]
        counts_s = np.bincount(so_group, minlength=shrink)
        off_k = np.concatenate(([0], np.cumsum(counts_k)))
        off_s = np.concatenate(([0], np.cumsum(counts_s)))
        nk, ns, nv = len(idx_k), len(idx_s), len(idx_v)
        rows_t, vec_t = self._buffers(nk + ns + nv, nk + 2 * ns)
        rows_np, vec_np = rows_t.numpy(), vec_t.numpy()
        self._take(rows_np[:nk], idx_k)
        self._take(rows_np[nk : nk + ns], idx_s)
        self._take(rows_np[nk + ns : nk + ns + nv], idx_v)
        vec_np[:nk], vec_np[nk : nk + ns], vec_np[nk + ns : nk + 2 * ns] = w_k, w_s, bw_s
        mark("gather")

        rows_g = rows_t[: nk + ns + nv].to(dev, non_blocking=True)
        vec_g = vec_t[: nk + 2 * ns].to(dev, non_blocking=True)
        mark("copy")

        xk = rows_g[:nk].to(dense) * vec_g[:nk].to(dense)[:, None]
        gram = torch.stack([xk[off_k[j] : off_k[j + 1]].T @ xk[off_k[j] : off_k[j + 1]] for j in range(shrink)]).to(f64)
        mark("gram")

        if self.eigh_on == "cpu":
            grams = gram.cpu().numpy()
            v_np = np.stack([top_subspace_from_gram(grams.sum(axis=0), k)[0],
                             *[top_subspace_from_gram(grams[j], k)[0] for j in range(splits)]])
            v = torch.from_numpy(v_np).to(dev)
        else:
            stack = torch.cat([gram.sum(dim=0, keepdim=True), gram[:splits]])
            v = torch.linalg.eigh(stack)[1][:, :, n - kk :].flip(-1).contiguous()
        mark("eigh")

        xs = rows_g[nk : nk + ns].to(dense)
        ws = vec_g[nk : nk + ns].to(dense)[:, None]
        bw = vec_g[nk + ns : nk + 2 * ns].to(dense)
        v_d = v.to(dense)
        z_full = (xs @ v_d[0]) * ws
        ztz, ztb = [z_full.T @ z_full], [z_full.T @ bw]
        for j in range(splits):
            lo, hi = off_s[j], off_s[j + 1]
            z = (xs[lo:hi] @ v_d[1 + j]) * ws[lo:hi]
            ztz.append((z.T @ z) * shrink)
            ztb.append((z.T @ bw[lo:hi]) * shrink)
        packed = torch.cat([torch.stack(ztz).to(f64).reshape(-1), torch.stack(ztb).to(f64).reshape(-1)])
        if self.eigh_on == "device":
            packed = torch.cat([packed, v.reshape(-1)])
        mark("project")

        host = packed.cpu().numpy()
        m = 1 + splits
        ztz_np = host[: m * kk * kk].reshape(m, kk, kk)
        ztb_np = host[m * kk * kk : m * kk * kk + m * kk].reshape(m, kk)
        v_host = v_np if self.eigh_on == "cpu" else host[m * kk * kk + m * kk :].reshape(m, n, kk)
        coefs = np.empty((n, m))
        for j in range(m):
            coefs[:, j] = v_host[j] @ _solve_normal(ztz_np[j], ztb_np[j], ridge)
        coefs_g = torch.from_numpy(coefs).to(dev)
        mark("small")

        pred = (rows_g[nk + ns :].to(f64) @ coefs_g).cpu().numpy()
        mark("predict")
        check = _finish(sampler, idx_v, b_v, pred, shrink, splits, method)
        mark("finish")
        self.route, self.stages = "hybrid", stages
        return coefs[:, 0].copy(), check
