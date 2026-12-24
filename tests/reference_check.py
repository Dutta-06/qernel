from __future__ import annotations
import numpy as np

from qernel.lowrank import LowRankSketch
from qernel.quality import ConvergenceCheck, _draw_ids
from qernel.sampling import NormSampler
from qernel.solvers import _solve_small
from qernel.subspace import METHODS, choose_method, top_subspace

def reference_solve_with_check(
    sampler: NormSampler,
    b: np.ndarray,
    k: int,
    rows: int,
    rng: np.random.Generator,
    *,
    ridge: float = 0.0,
    solve_rows: int | None = None,
    val_rows: int | None = None,
    shrink: int = 4,
    splits: int = 4,
    method: str = "auto",
) -> tuple[np.ndarray, LowRankSketch, ConvergenceCheck]:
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
    sk = sampler.sample_rows(rows, rng)
    s = sampler.gather(sk.indices)
    s *= sk.weights[:, None]
    sk_group = rng.permutation(sk.n_draws)[_draw_ids(sk)] % shrink
    so = sampler.sample_rows(solve_rows, rng)
    a_s = sampler.gather(so.indices)
    b_s = np.asarray(b[so.indices], dtype=np.float64)
    w_s = so.weights
    so_group = rng.permutation(so.n_draws)[_draw_ids(so)] % shrink

    def solution(sketch_mask, solve_mask, scale):
        v, sig = top_subspace(s[sketch_mask] * scale, k, rng, method)
        z = (a_s[solve_mask] @ v) * (w_s[solve_mask] * scale)[:, None]
        return v @ _solve_small(z, b_s[solve_mask] * w_s[solve_mask] * scale, ridge), v, sig

    x_full, v_full, sig_full = solution(slice(None), slice(None), 1.0)
    xs = [solution(sk_group == j, so_group == j, root)[0] for j in range(splits)]
    idx = sampler.uniform_rows(val_rows, rng)
    a_v = sampler.gather(idx)
    b_v = np.asarray(b[idx], dtype=np.float64)
    res = a_v @ np.column_stack([x_full, *xs]) - b_v[:, None]
    sq = res * res
    full = sq[:, 0]
    diff = (sq[:, 1:] - full[:, None]).mean(axis=1)  
    blk = sampler.effective_block_rows(val_rows)
    if blk > 1:
        gid = idx // blk
        starts = np.flatnonzero(np.concatenate(([True], gid[1:] != gid[:-1])))
    else:
        starts = np.arange(len(idx))
    counts = np.diff(np.append(starts, len(idx)))
    g = len(starts)
    full_g = np.add.reduceat(full, starts) / counts
    diff_g = np.add.reduceat(diff, starts) / counts
    share_g = np.add.reduceat(sq[:, 1:] - full[:, None], starts, axis=0) / counts[:, None]
    denom = float(full_g.mean())
    if denom <= 0.0:
        check = ConvergenceCheck(float("inf"), float("inf"), 0.0, shrink, splits, g, method=method)
    else:
        se = float(np.std(diff_g, ddof=1) / np.sqrt(g) / denom) if g > 1 else float("inf")
        rel = float(np.sqrt(full.sum() / max(float(b_v @ b_v), np.finfo(float).tiny)))
        spread, spread_se = float("inf"), float("inf")
        if splits >= 2:
            pred = a_v @ np.column_stack(xs)
            pairs = [(pred[:, i] - pred[:, j]) ** 2 for i in range(splits) for j in range(i + 1, splits)]
            dis_g = np.add.reduceat(np.mean(pairs, axis=0), starts) / counts / (2.0 * shrink)
            spread = float(dis_g.mean() / denom)
            spread_se = float(np.std(dis_g, ddof=1) / np.sqrt(g) / denom) if g > 1 else float("inf")
        loss_sd = float("nan")
        if splits >= 3 and g > 1:
            delta = share_g.mean(axis=0) / denom
            noise_var = float(np.mean(np.var(share_g, axis=0, ddof=1) / g)) / denom**2
            var_delta = float(np.var(delta, ddof=1))
            loss_sd = float(np.sqrt(max(0.0, var_delta - noise_var) / shrink))
        check = ConvergenceCheck(spread, spread_se, rel, shrink, splits, g, float(diff_g.mean() / denom), se, method, loss_sd)
    sketch = LowRankSketch(v=v_full, sigma=sig_full, fro_sq=sampler.fro_sq, rows_read=rows)
    return x_full, sketch, check
