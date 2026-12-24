from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import core, cost_model, solvers
from .quality import sampled_solve_with_check
from .sampling import NormSampler, auto_block_rows, effective_block
from .storage import Storage


@dataclass
class SolveReport:
    path: str
    reason: str
    entries_read: int = 0
    sampler_built: bool = False
    rows_sketch: int = 0
    rows_solve: int = 0
    trusted: bool | None = None
    spread: float | None = None
    spread_se: float | None = None
    loss_sd: float | None = None
    loss_upper: float | None = None
    block_rows: int | None = None
    subspace: str | None = None
    tail_energy: float | None = None
    cond: float | None = None
    est_rel_residual: float | None = None
    predicted_seconds: dict[str, float] = field(default_factory=dict)
    engine: str = "python"


def solve(
    a: np.ndarray,
    b: np.ndarray,
    k: int,
    *,
    sampler: NormSampler | core.CoreSampler | None = None,
    eps: float = 0.1,
    ridge: float = 0.0,
    seed: int | None = None,
    policy: str = "auto",
    hardware: cost_model.Hardware | None = None,
    max_rows_fraction: float = 0.25,
    min_speedup: float = 2.0,
    quality_tol: float = 0.01,
    loss_tol: float | None = 0.03,
    residual_rows: int = 512,
    storage: Storage | None = None,
) -> tuple[np.ndarray, SolveReport]:
    if policy not in {"auto", "sampling", "gram", "randomized"}:
        raise ValueError(f"unknown policy {policy!r}")
    m, n = a.shape
    k = min(k, n)
    rng = np.random.default_rng(seed)
    explicit = isinstance(sampler, core.CoreSampler)
    core_a = explicit or (sampler is None and core.enabled() and core.supported(a))
    use_core = core_a and core.target_ok(b, m)
    engine = "core" if use_core else "python"
    hw = hardware or cost_model.default_hardware()
    rows = min(m, cost_model.default_rows(k, eps))
    itemsize = a.dtype.itemsize if a.dtype.kind == "f" else cost_model.BYTES
    blk = sampler.effective_block_rows(rows) if sampler is not None else effective_block(auto_block_rows(a), rows, 64)
    est = cost_model.estimate(m, n, k, rows, rows, hw, itemsize=itemsize, storage=storage,
                              block_rows=blk, extra_rows=max(0, min(residual_rows, m) - rows), engine=engine)
    predicted = {
        "gram": est.gram,
        "randomized": est.randomized,
        "sampling_query": est.sampling,
        "sampling_build": 0.0 if sampler is not None else est.sampling_build,
    }

    def baseline(reason: str, name: str | None = None) -> tuple[np.ndarray, SolveReport]:
        name = name or est.best_baseline()
        if name == "gram":
            x, passes = solvers.truncated_solve_gram(a, b, k, ridge), 1
        else:
            x, passes = solvers.truncated_solve_randomized(a, b, k, rng, ridge), 5
        return x, SolveReport(name, reason, entries_read=passes * m * n, predicted_seconds=predicted)

    if policy in {"gram", "randomized"}:
        return baseline(f"forced policy={policy}", policy)

    if policy == "auto":
        if rows > max_rows_fraction * m:
            return baseline(f"needs {rows} of {m} rows (> {max_rows_fraction:.0%}); sampling cannot help")
        sampling_cost = est.sampling + predicted["sampling_build"]
        if sampling_cost * min_speedup > est.baseline_seconds():
            return baseline(
                f"cost model: sampling {sampling_cost:.3g}s vs {est.best_baseline()} "
                f"{est.baseline_seconds():.3g}s is under the {min_speedup}x margin"
            )

    built = sampler is None
    tgt = core.target(b, m) if use_core else None
    if explicit and not use_core:
        raise ValueError("a CoreSampler needs b as a float64 vector of m entries (a memory-mapped b of another dtype is not converted)")
    if sampler is None:
        sampler = core.CoreSampler(a, block_rows="auto") if use_core else NormSampler(a, block_rows="auto")
    entries = m * n if built else 0
    crng = core.make_rng(seed) if use_core else None

    def attempt(count: int):
        val = min(m, max(residual_rows, count))
        read = (2 * count + val) * n
        if use_core:
            x_, ck_ = sampler.solve(tgt, k, count, crng, ridge=ridge, val_rows=val)
            return x_, None, ck_, read
        x_, sk_, ck_ = sampled_solve_with_check(sampler, b, k, count, rng, ridge=ridge, val_rows=val)
        return x_, sk_, ck_, read

    x, sketch, check, read = attempt(rows)
    entries += read
    trusted = check.trusted(quality_tol, loss_tol=loss_tol)
    if not trusted and policy == "auto":
        bigger = min(m, max(2 * rows, check.rows_needed(rows, quality_tol, loss_tol=loss_tol)))
        no_retry = ""
        if bigger > max_rows_fraction * m:
            no_retry = f"; a retry would need about {bigger} of {m} rows (> {max_rows_fraction:.0%})"
        elif min_speedup > 0:
            est2 = cost_model.estimate(m, n, k, bigger, bigger, hw, itemsize=itemsize, storage=storage,
                                       block_rows=sampler.effective_block_rows(bigger),
                                       extra_rows=max(0, min(residual_rows, m) - bigger), engine=engine)
            if (est.sampling + est2.sampling + predicted["sampling_build"]) * min_speedup > est.baseline_seconds():
                no_retry = f"; a retry with {bigger} rows would no longer beat {est.best_baseline()} by {min_speedup}x"
        if not no_retry:
            rows = bigger
            x, sketch, check, read = attempt(rows)
            entries += read
            trusted = check.trusted(quality_tol, loss_tol=loss_tol)
        if not trusted:
            if check.trusted(quality_tol):
                why = (f"estimated loss excess over the exact answer's {check.spread:.3f} + 2*sd({check.loss_sd:.3f}) > "
                       f"loss_tol={loss_tol} with {rows} rows")
            else:
                why = (f"estimated distance from the exact answer {check.spread:.3f} + 2*se({check.spread_se:.3f}) > "
                       f"{quality_tol} with {rows} rows")
            shape = f" (tail={sketch.tail_energy:.3f}, cond={sketch.cond:.1f})" if sketch is not None else ""
            x, report = baseline(f"{why}{shape}{no_retry}; falling back")
            report.entries_read += entries
            report.sampler_built, report.trusted = built, False
            report.spread, report.spread_se = check.spread, check.spread_se
            report.loss_sd, report.loss_upper = check.loss_sd, check.loss_upper()
            report.subspace = check.method
            return x, report

    return x, SolveReport(
        "sampling",
        "cost model predicts a win and the convergence check passes"
        if policy == "auto" else "forced policy=sampling",
        entries_read=entries,
        sampler_built=built,
        rows_sketch=rows,
        rows_solve=rows,
        trusted=trusted,
        spread=check.spread,
        spread_se=check.spread_se,
        loss_sd=check.loss_sd,
        loss_upper=check.loss_upper(),
        block_rows=sampler.effective_block_rows(rows),
        subspace=check.method,
        tail_energy=sketch.tail_energy if sketch is not None else None,
        cond=sketch.cond if sketch is not None else None,
        est_rel_residual=check.rel_residual,
        predicted_seconds=predicted,
        engine=engine,
    )
