from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import native
from .lowrank import LowRankSketch
from .sampling import NormSampler
from .solvers import _solve_small
from .subspace import METHODS, choose_method, top_subspace, top_subspace_from_gram


@dataclass(frozen=True)
class ConvergenceCheck:
    spread: float
    spread_se: float
    rel_residual: float
    shrink: int
    splits: int
    val_draws: int
    excess: float = float("nan")
    excess_se: float = float("inf")
    method: str = "exact"
    loss_sd: float = float("nan")

    @property
    def upper(self) -> float:
        return self.spread + 2.0*self.spread_se

    def loss_upper(self, z: float = 2.0) -> float:
        if not (np.isfinite(self.spread) and np.isfinite(self.loss_sd)):
            return float("inf")
        return self.spread + z*self.loss_sd

    def trusted(self, tol: float = 0.01, z: float = 2.0, loss_tol: float | None = None) -> bool:
        ok = bool(np.isfinite(self.spread) and np.isfinite(self.spread_se) and self.spread + z*self.spread_se <= tol)
        if ok and loss_tol is not None:
            ok = self.loss_upper(z) <= loss_tol
        return ok

    def rows_needed(self, rows: int, tol:float = 0.01, z: float = 2.0, margin: float = 1.25, loss_tol: float | None = None) -> int:
        if not np.isfinite(self.spread) or not np.isfinite(self.spread_se):
            return 2 * rows
        need = margin*rows*(self.spread + z*self.spread_se)/tol
        if loss_tol is not None:
            if not np.isfinite(self.loss_sd) or loss_tol <= 0.0:
                return 2*rows
            a, bq = self.spread, z*self.loss_sd
            u = loss_tol/bq if a <= 0.0 else (-bq+np.sqrt(bq*bq+4.0*a*loss_tol))/(2.0*a)
            need = max(need, margin*rows/max(u*u, 1e-12))
        return int(np.ceil(min(need, 1e15)))

def _draw_ids(sample) -> np.ndarray:
    if sample.starts is None:
        return np.arange(len(sample.indices))
    lens = np.diff(np.append(sample.starts, len(sample.indices)))
    return np.repeat(np.arange(len(lens)), lens)

def _group_grams(sampler: NormSampler, idx: np.ndarray, w: np.ndarray, grp: np.ndarray, ngrp: int) -> np.ndarray:
    g = native.group_grams(sampler.a, idx, w, grp, ngrp)
    if g is not None:
        return g
    s = sampler.gather(idx)
    s *= w[:, None]
    return np.stack([s[grp == j].T @ s[grp == j] for j in range(ngrp)])

def _normal_equations(sampler: NormSampler, idx: np.ndarray, w: np.ndarray, bw: np.ndarray, grp: np.ndarray, nshare: int, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    out = native.project_normal(sampler.a, idx, w, bw,grp, nshare, v)
    if out is not None:
        return out
    a_s = sampler.gather(idx)
    k = v.shape[2]
    ztz, ztb = np.empty((1+nshare, k, k)), np.empty((1+nshare, k))
    for j in range(1+nshare):
        rows = slice(None) if j == 0 else grp == j - 1
        z = (a_s[rows] @ v[j])*w[rows][:, None]
        ztz[j], ztb[j] = z.T @ z, z.T @ bw[rows]
    return ztz, ztb

def _predict(sampler: NormSampler, idx: np.ndarray, coefs: np.ndarray) -> np.ndarray:
    p = native.predict(sampler.a, idx, coefs)
    return p  if p is not None else sampler.gather(idx) @ coefs

def _solve_normal(ztz: np.ndarray, ztb: np.ndarray, ridge: float) -> np.ndarray:
    if ridge > 0.0:
        ztz = ztz + ridge * np.eye(ztz.shape[0])
    return np.linalg.lstsq(ztz, ztb, rcond=None)[0]

def sampled_solve_with_check(sampler: NormSampler, b: np.ndarray, k: int, rows: int, rng: np.random.Generator, *, ridge: float = 0.0, solve_rows: int | None = None, val_rows: int | None = None, shrink: int = 4, splits: int = 4, method: str = "auto", fused: bool | None = None) -> tuple[np.ndarray, LowRankSketch, ConvergenceCheck]:
    if k < 1:
        raise ValueError("k must be >= 1")
    if shrink < 2 or not 1 <= splits <= shrink:
        raise ValueError("need shrink >= 2 and 1 <= splits <= shrink")
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, got {method!r}")
    if method == "auto":
        method = choose_method(rows, sampler.shape[1], k)
    solve_rows = rows if solve_rows is None else solve_rows
    val_rows = max(512, rows) if val_rows is None else val_rows
    root = np.sqrt(float(shrink))
    n = sampler.shape[1]
    sk = sampler.sample_rows(rows, rng)
    w_k = sk.weights
    sk_group = rng.permutation(sk.n_draws)[_draw_ids(sk)]%shrink
    so = sampler.sample_rows(solve_rows, rng)
    w_s = so.weights
    b_s = np.asarray(b[so.indices], dtype=np.float64)
    so_group = rng.permutation(so.n_draws)[_draw_ids(so)]%shrink
    if fused is not False and method == "exact" and len(sk.indices) >= n and np.bincount(sk_group, minlength=shrink).min() >= n and native.fused_ready(sampler.a):
        grams = _group_grams(sampler, sk.indices, w_k, sk_group, shrink)
        v_full, sig_full = top_subspace_from_gram(grams.sum(axis=0), k)
        shares = [top_subspace_from_gram(grams[j]*shrink, k)[0] for j in range(splits)]
        v = np.stack([v_full, *shares])
        ztz, ztb = _normal_equations(sampler, so.indices, w_s, b_s*w_s, so_group, splits, v)
        x_full = v_full @ _solve_normal(ztz[0], ztb[0], ridge)
        xs = [shares[j] @ _solve_normal(ztz[1+j]*shrink, ztb[1+j]*shrink, ridge) for j in range(splits)]
    else:
        s = sampler.gather(sk.indices)
        s *= w_k[:, None]
        a_s = sampler.gather(so.indices)
        def solution(sketch, a_rows, w, bw):
            vv, sig = top_subspace(sketch, k, rng, method)
            return vv @ _solve_small((a_rows @ vv) * w[:, None], bw, ridge), vv, sig
        x_full, v_full, sig_full = solution(s, a_s, w_s, b_s*w_s)
        xs = []
        for j in range(splits):
            in_k, in_s = sk_group == j, so_group == j
            share = s[in_k]
            share *= root
            xs.append(solution(share, a_s[in_s], w_s[in_s]*root, b_s[in_s]*w_s[in_s]*root)[0])

    idx = sampler.uniform_rows(val_rows, rng)
    b_v = np.asarray(b[idx], dtype=np.float64)
    pred_all = _predict(sampler, idx, np.column_stack([x_full, *xs]))
    check = _finish(sampler, idx, b_v, pred_all, shrink, splits, method)
    sketch = LowRankSketch(v=v_full, sigma=sig_full, fro_sq=sampler.fro_sq, rows_read=rows)
    return x_full, sketch, check

def _finish(sampler: NormSampler, idx: np.ndarray, b_v: np.ndarray, pred_all: np.ndarray, shrink: int, splits: int, method: str) -> ConvergenceCheck:
    res = pred_all - b_v[:, None]
    sq = res*res
    full = sq[:, 0]
    paired = sq[:, 1:] - full[:, None]
    diff = paired.mean(axis=1)
    blk = sampler.effective_block_rows(len(idx))
    if blk > 1:
        gid = idx//blk
        starts = np.flatnonzero(np.concatenate(([True], gid[1:] != gid[:-1])))
    else:
        starts = np.arange(len(idx))
    counts = np.diff(np.append(starts, len(idx)))
    g = len(starts)
    full_g = np.add.reduceat(full, starts)/counts
    diff_g = np.add.reduceat(diff, starts)/counts
    denom = float(full_g.mean())
    if denom <= 0.0:
        return ConvergenceCheck(float("inf"), float("inf"), 0.0, shrink, splits, g, method=method)
    se = float(np.std(diff_g, ddof=1)/np.sqrt(g)/denom) if g > 1 else float("inf")
    rel = float(np.sqrt(full.sum()/max(float(b_v @ b_v), np.finfo(float).tiny)))
    spread, spread_se = float("inf"), float("inf")
    if splits >= 2:
        pred = pred_all[:, 1:]
        pairs = [(pred[:,i]-pred[:,j]) ** 2 for i in range(splits) for j in range(i+1, splits)]
        dis_g = np.add.reduceat(np.mean(pairs, axis=0), starts)/counts/(2.0*shrink)
        spread = float(dis_g.mean()/denom)
        spread_se = float(np.std(dis_g, ddof=1)/np.sqrt(g)/denom) if g > 1 else float("inf")
    loss_sd = float("nan")
    if splits >= 3 and g > 1:
        share_g = np.add.reduceat(paired, starts, axis=0)/counts[:, None]
        delta = share_g.mean(axis=0)/denom
        noise_var = float(np.mean(np.var(share_g, axis=0, ddof=1)/g))/denom**2
        var_delta = float(np.var(delta, ddof=1))
        loss_sd = float(np.sqrt(max(0.0, var_delta - noise_var)/shrink))
    return ConvergenceCheck(spread, spread_se, rel, shrink, splits, g, float(diff_g.mean()/denom), se, method, loss_sd)
