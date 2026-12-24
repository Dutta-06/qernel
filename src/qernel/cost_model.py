from __future__ import annotations

import math
import time
from dataclasses import dataclass
from functools import lru_cache, partial
from typing import TYPE_CHECKING

import numpy as np

from . import core, native
from .subspace import OVERSAMPLE as SUB_OVERSAMPLE
from .subspace import POWER as SUB_POWER
from .subspace import choose_method

if TYPE_CHECKING:
    from .storage import Storage

BYTES = 8


@dataclass(frozen=True)
class Hardware:
    gflops: float
    gbs: float
    lapack_gflops: float = 5.0
    eigh_gflops: float = 20.0
    qr_gflops: float = 5.0
    gflops32: float = 0.0
    gram_gbs: float = 0.0
    gram_gbs32: float = 0.0
    sample_s: float = 0.0
    sample_s32: float = 0.0
    norm_gbs: float = 0.0
    norm_gbs32: float = 0.0
    norm_row_s: float = 0.0
    norm_row_s32: float = 0.0
    norm_serial: float = 1.0
    norm_serial32: float = 1.0
    cdf_row_s: float = 6e-9
    gram_row_b32: float = 0.0
    gram_row_c32: float = 0.0
    gram_native_max_n: int = 0
    fused_coefs: tuple[float, ...] = ()
    draw_curve: tuple[tuple[float, float], ...] = ()
    core_coefs: tuple[float, ...] = ()
    core_draw_curve: tuple[tuple[float, float], ...] = ()
    core_sample_s: float = 0.0
    core_sample_s32: float = 0.0

    def sample_cost(self, itemsize: int, engine: str = "python") -> float:
        if engine == "core":
            c = self.core_sample_s32 if itemsize == 4 else self.core_sample_s
            if c > 0:
                return c
        s = self.sample_s32 if itemsize == 4 else self.sample_s
        return s if s > 0 else 40e-9

    def rate(self, itemsize: int) -> float:
        return self.gflops32 if itemsize == 4 and self.gflops32 > 0 else self.gflops

    def gram_rate(self, itemsize: int) -> float:
        g = self.gram_gbs32 if itemsize == 4 else self.gram_gbs
        return g if g > 0 else self.gbs

    def gram_native_seconds(self, m: int, n: int) -> float | None:
        if self.gram_row_b32 <= 0 or n > self.gram_native_max_n:
            return None
        return m * (self.gram_row_b32 * n + self.gram_row_c32 * n * n)

    def norm_rate(self, itemsize: int) -> float:
        g = self.norm_gbs32 if itemsize == 4 else self.norm_gbs
        return g if g > 0 else self.gbs

    def norm_seconds(self, m: int, n: int, itemsize: int) -> float:
        row = self.norm_row_s32 if itemsize == 4 else self.norm_row_s
        seconds = row * m + float(m) * n * itemsize / (self.norm_rate(itemsize) * 1e9)
        if m * n < native.NORM_PAR_MIN_ELEMS:
            seconds *= self.norm_serial32 if itemsize == 4 else self.norm_serial
        return seconds

    def draw_seconds(self, entries: float, curve: tuple[tuple[float, float], ...] | None = None) -> float:
        curve = self.draw_curve if curve is None else curve
        xs = [math.log(e) for e, _ in curve]
        ys = [t for _, t in curve]
        return float(np.interp(math.log(max(entries, 1.0)), xs, ys))

    def draw_extra(self, draws: float, entries: float, engine: str = "python") -> float:
        curve = self.core_draw_curve if engine == "core" and self.core_draw_curve else self.draw_curve
        if not curve or draws <= 0:
            return 0.0
        return draws * max(0.0, self.draw_seconds(entries, curve) - curve[0][1])


def _nnls(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    m, n = a.shape
    x = np.zeros(n)
    passive = np.zeros(n, dtype=bool)
    tol = 10 * np.finfo(np.float64).eps * np.abs(a).sum(axis=0).max() * max(m, n)
    grad = a.T @ (b - a @ x)
    for _ in range(30 * n):
        free = ~passive
        if not free.any() or grad[free].max() <= tol:
            break
        passive[np.flatnonzero(free)[np.argmax(grad[free])]] = True
        for _ in range(3 * n + 10):
            z = np.zeros(n)
            z[passive] = np.linalg.lstsq(a[:, passive], b, rcond=None)[0]
            if (z[passive] > 0).all():
                x = z
                break
            neg = passive & (z <= 0)
            x = x + np.min(x[neg] / (x[neg] - z[neg])) * (z - x)
            passive &= x > tol
        grad = a.T @ (b - a @ x)
    return x


def _nnls_scaled(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64)
    scale = np.abs(a).max(axis=0)
    scale[scale == 0] = 1.0
    return _nnls(a / scale, b) / scale


def fused_features(r: int, s: int, v: int, n: int, k: int, splits: int) -> np.ndarray:
    kp = -(-k // 8) * 8
    rows = r + s + v
    return np.array([1.0, rows, rows * n, s * n * kp, (1 + splits) * n * n], dtype=np.float64)


_CORE_MACS_CAP = 1e7
_CORE_NCOEF = 7
_CORE_PROBE_PAUSE = 0.01


def core_features(r: int, s: int, v: int, n: int, k: int, splits: int) -> np.ndarray:
    rows = r + s + v
    macs = float(rows) * n * n
    return np.append(fused_features(r, s, v, n, k, splits), [min(macs, _CORE_MACS_CAP), macs])


_FUSED_PROBES = ((16, 3, 1200), (32, 3, 2000), (32, 20, 8000), (64, 8, 4000), (90, 8, 8000), (128, 3, 2000),
                 (128, 20, 16000), (192, 8, 4000))
_CORE_PROBES = (*_FUSED_PROBES, (32, 8, 32000), (64, 20, 32000), (128, 8, 32000), (90, 20, 64000))
_PROBE_ROWS = 100_000
_DRAW_SIZES = (100_000, 400_000, 1_600_000, 6_400_000)
_CHECK_SPLITS = 4
_PROBE_REPS = 5


def _calibrate_draws(draws: int = 16_000) -> tuple[tuple[float, float], ...]:
    from .sampling import weighted_draw

    rng = np.random.default_rng(21)
    norms = rng.random(max(_DRAW_SIZES)) + 0.5
    cdf = np.cumsum(norms)
    curve = []
    for size in _DRAW_SIZES:
        c, w, fro = cdf[:size], norms[:size], float(cdf[size - 1])
        weighted_draw(c, w, np.sort(rng.random(draws)) * fro, fro)
        best = float("inf")
        for _ in range(5):
            t0 = time.perf_counter()
            weighted_draw(c, w, np.sort(rng.random(draws)) * fro, fro)
            best = min(best, time.perf_counter() - t0)
        curve.append((float(size), best / draws))
    return tuple(curve)


def _fit_probes(feats: list, secs: list) -> tuple[float, ...]:
    f, t = np.array(feats), np.array(secs)
    a = f / t[:, None]
    coefs = _nnls_scaled(a, np.ones(len(t)))
    ratio = f @ coefs / t
    if not np.all(np.isfinite(coefs)) or not coefs.any() or np.any(ratio < 0.5) or np.any(ratio > 2.0):
        return ()
    return tuple(float(c) for c in coefs)


def _calibrate_fused() -> tuple[float, ...]:
    from .quality import sampled_solve_with_check
    from .sampling import NormSampler

    if not native.enabled():
        return ()
    rng = np.random.default_rng(31)
    target = rng.standard_normal(_PROBE_ROWS)
    feats, secs = [], []
    sampler, width = None, 0
    for n, k, rows in _FUSED_PROBES:
        if n != width:
            sampler, width = NormSampler(rng.random((_PROBE_ROWS, n), dtype=np.float32)), n
        val = max(512, rows)
        sampled_solve_with_check(sampler, target, k, rows, np.random.default_rng(1), val_rows=val)
        best = float("inf")
        for i in range(_PROBE_REPS):
            t0 = time.perf_counter()
            sampled_solve_with_check(sampler, target, k, rows, np.random.default_rng(2 + i), val_rows=val, fused=True)
            best = min(best, time.perf_counter() - t0)
        feats.append(fused_features(rows, rows, val, n, k, _CHECK_SPLITS))
        secs.append(best)
    return _fit_probes(feats, secs)


def _calibrate_core_fused() -> tuple[float, ...]:
    if not core.enabled():
        return ()
    rng = np.random.default_rng(31)
    target = rng.standard_normal(_PROBE_ROWS)
    feats, secs = [], []
    sampler, width = None, 0
    for n, k, rows in sorted(_CORE_PROBES):
        if n != width:
            sampler, width = core.CoreSampler(rng.random((_PROBE_ROWS, n), dtype=np.float32)), n
        val = max(512, rows)
        sampler.solve(target, k, rows, core.make_rng(1), val_rows=val)
        best = float("inf")
        for i in range(_PROBE_REPS):
            time.sleep(_CORE_PROBE_PAUSE)
            t0 = time.perf_counter()
            sampler.solve(target, k, rows, core.make_rng(2 + i), val_rows=val)
            best = min(best, time.perf_counter() - t0)
        feats.append(core_features(rows, rows, val, n, k, _CHECK_SPLITS))
        secs.append(best)
    return _fit_probes(feats, secs)


def _calibrate_core_draws(draws: int = 16_000) -> tuple[tuple[float, float], ...]:
    if not core.enabled():
        return ()
    rng = np.random.default_rng(21)
    curve = []
    for size in _DRAW_SIZES:
        a = rng.random((size, 1), dtype=np.float32) + 0.5
        best = float("inf")
        for rep in range(6):
            smp = core.CoreSampler(a)
            t0 = time.perf_counter()
            smp.sample_blocks(draws, rep, block_rows=1)
            if rep:
                best = min(best, time.perf_counter() - t0)
        curve.append((float(size), best / draws))
    return tuple(curve)


def _calibrate_core_plain() -> tuple[float, float]:
    if not core.enabled():
        return 0.0, 0.0
    out = []
    rows, pn, pm = 4000, 64, _PROBE_ROWS
    target = np.random.default_rng(10).standard_normal(pm)
    for dt in (np.float64, np.float32):
        sampler = core.CoreSampler(np.random.default_rng(6).standard_normal((pm, pn)).astype(dt))
        val = max(512, rows)
        sampler.query(target, 8, rows, rng=core.make_rng(7), val_rows=val, fused=False, block_rows=1)
        best = float("inf")
        for i in range(4):
            t0 = time.perf_counter()
            sampler.query(target, 8, rows, rng=core.make_rng(9 + i), val_rows=val, fused=False, block_rows=1)
            best = min(best, time.perf_counter() - t0)
        out.append(best / ((2 * rows + val) * pn))
    return out[0], out[1]


_NORM_NARROW, _NORM_WIDE = 32, 512
_NORM_SERIAL_SHAPE = (32_768, 64)


@dataclass(frozen=True)
class _NormProbe:
    gbs: float
    row_s: float
    serial: float
    cdf_row_s: float


def _norm_terms(t_narrow: float, m_narrow: int, t_wide: float, m_wide: int, nbytes: int) -> tuple[float, float]:
    row_s = max((t_narrow - t_wide) / (m_narrow - m_wide), 0.0)
    return row_s, max(t_wide - row_s * m_wide, 0.1 * t_wide) / nbytes


def _best_of(fns: list, reps: int, before=None) -> list[float]:
    for f in fns:
        f()
    best = [float("inf")] * len(fns)
    for _ in range(reps):
        for i, f in enumerate(fns):
            if before is not None:
                before()
            t0 = time.perf_counter()
            f()
            best[i] = min(best[i], time.perf_counter() - t0)
    return best


def _calibrate_norm_pass(big: np.ndarray) -> tuple[_NormProbe, _NormProbe]:
    from .sampling import NormSampler, row_norms_sq

    out = []
    for flat in (big, np.ones(big.nbytes // 4, dtype=np.float32)):
        narrow, wide = flat.reshape(-1, _NORM_NARROW), flat.reshape(-1, _NORM_WIDE)
        t_narrow, built, t_wide = _best_of(
            [partial(row_norms_sq, narrow), partial(NormSampler, narrow, bucket_after_draws=None), partial(row_norms_sq, wide)], 7)
        row_s, byte_s = _norm_terms(t_narrow, narrow.shape[0], t_wide, wide.shape[0], flat.nbytes)
        serial = 1.0
        if native.enabled():
            small = flat[: _NORM_SERIAL_SHAPE[0] * _NORM_SERIAL_SHAPE[1]].reshape(_NORM_SERIAL_SHAPE)
            (t_small,) = _best_of([partial(row_norms_sq, small)], 5, before=big.sum)
            threaded = row_s * small.shape[0] + small.nbytes * byte_s
            serial = max(1.0, t_small / threaded)
        out.append(_NormProbe(1.0 / byte_s / 1e9, row_s, serial, max(built - t_narrow, 0.0) / narrow.shape[0]))
    return out[0], out[1]


def calibrate(target_seconds: float = 0.4) -> Hardware:
    n = 1024
    a = np.random.default_rng(0).standard_normal((n, n))
    a @ a
    reps, t0 = 0, time.perf_counter()
    while time.perf_counter() - t0 < target_seconds / 2:
        a @ a
        reps += 1
    gflops = 2 * n**3 * reps / (time.perf_counter() - t0) / 1e9
    a32 = a.astype(np.float32)
    a32 @ a32
    reps, t0 = 0, time.perf_counter()
    while time.perf_counter() - t0 < target_seconds / 4:
        a32 @ a32
        reps += 1
    gflops32 = 2 * n**3 * reps / (time.perf_counter() - t0) / 1e9

    big = np.ones(1 << 25)
    big.sum()
    reps, t0 = 0, time.perf_counter()
    while time.perf_counter() - t0 < target_seconds / 2:
        big.sum()
        reps += 1
    gbs = big.nbytes * reps / (time.perf_counter() - t0) / 1e9
    from .sampling import NormSampler

    norm = _calibrate_norm_pass(big)
    x = np.random.default_rng(1).standard_normal((2000, 200))
    np.linalg.svd(x, full_matrices=False)
    t0 = time.perf_counter()
    np.linalg.svd(x, full_matrices=False)
    lapack = 4 * 2000 * 200**2 / (time.perf_counter() - t0) / 1e9
    g = np.random.default_rng(2).standard_normal((768, 768))
    g = g + g.T
    np.linalg.eigh(g)
    t0 = time.perf_counter()
    np.linalg.eigh(g)
    eigh = 10 * 768**3 / (time.perf_counter() - t0) / 1e9
    tall = np.random.default_rng(3).standard_normal((100_000, 18))
    np.linalg.qr(tall)
    t0 = time.perf_counter()
    np.linalg.qr(tall)
    qr = 2 * 100_000 * 18**2 / (time.perf_counter() - t0) / 1e9
    from .solvers import gram_and_atb

    probe_b = np.random.default_rng(4).standard_normal(100_000)
    gram_rates = []
    for dt in (np.float64, np.float32):
        probe = np.random.default_rng(5).standard_normal((100_000, 64)).astype(dt)
        (best,) = _best_of([partial(gram_and_atb, probe, probe_b)], 3)
        gram_rates.append(probe.nbytes / best / 1e9)
    gram_b = gram_c = 0.0
    if native.enabled():
        taus = []
        for pm_, pn_ in ((1_000_000, 32), (300_000, 192)):
            probe = np.random.default_rng(11).standard_normal((pm_, pn_)).astype(np.float32)
            tb_ = np.random.default_rng(12).standard_normal(pm_).astype(np.float32)
            (best,) = _best_of([partial(gram_and_atb, probe, tb_)], 3)
            taus.append((pn_, best / pm_))
        (n1, t1), (n2, t2) = taus
        c_ = (t2 / n2 - t1 / n1) / (n2 - n1)
        b_ = t1 / n1 - c_ * n1
        if c_ < 0 or b_ <= 0:
            b_, c_ = 0.0, t2 / n2**2
        gram_b, gram_c = b_, c_
    from .quality import sampled_solve_with_check

    sample_costs = []
    rows, pn, pm = 4000, 64, _PROBE_ROWS
    probe_target = np.random.default_rng(10).standard_normal(pm)
    for dt in (np.float64, np.float32):
        probe = np.random.default_rng(6).standard_normal((pm, pn)).astype(dt)
        sampler = NormSampler(probe)
        sampled_solve_with_check(sampler, probe_target, 8, rows, np.random.default_rng(7), fused=False)
        best = float("inf")
        for i in range(4):
            t0 = time.perf_counter()
            sampled_solve_with_check(sampler, probe_target, 8, rows, np.random.default_rng(9 + i), fused=False)
            best = min(best, time.perf_counter() - t0)
        sample_costs.append(best / ((2 * rows + max(512, rows)) * pn))
    draw_curve = _calibrate_draws()
    fused_coefs = _calibrate_fused()
    core_coefs, core_draw_curve = _calibrate_core_fused(), _calibrate_core_draws()
    core_sample = _calibrate_core_plain()
    return Hardware(gflops=gflops, gbs=gbs, lapack_gflops=lapack, eigh_gflops=eigh, qr_gflops=qr,
                    gflops32=gflops32, gram_gbs=gram_rates[0], gram_gbs32=gram_rates[1],
                    sample_s=sample_costs[0], sample_s32=sample_costs[1], norm_gbs=norm[0].gbs, norm_gbs32=norm[1].gbs,
                    norm_row_s=norm[0].row_s, norm_row_s32=norm[1].row_s, norm_serial=norm[0].serial, norm_serial32=norm[1].serial,
                    gram_row_b32=gram_b, gram_row_c32=gram_c, gram_native_max_n=native.GRAM_MAX_N if gram_c > 0 else 0,
                    fused_coefs=fused_coefs, draw_curve=draw_curve, core_coefs=core_coefs, core_draw_curve=core_draw_curve,
                    core_sample_s=core_sample[0], core_sample_s32=core_sample[1], cdf_row_s=max((norm[0].cdf_row_s + norm[1].cdf_row_s) / 2, 16.0 / (gbs * 1e9)))


@lru_cache(maxsize=1)
def default_hardware() -> Hardware:
    return calibrate()


def subspace_seconds(r: int, n: int, k: int, method: str, hw: Hardware) -> float:
    if method == "iterative":
        ell = min(k + SUB_OVERSAMPLE, r, n)
        products = (2 * SUB_POWER + 2) * 2.0 * r * n * ell / (hw.gflops * 1e9)
        qrs = 2.0 * ell * ell * (r * (SUB_POWER + 1) + n * SUB_POWER) / (hw.qr_gflops * 1e9)
        return products + qrs + 4.0 * ell * ell * n / (hw.lapack_gflops * 1e9)
    small = min(r, n)
    return 2.0 * r * n * small / (hw.gflops * 1e9) + 10.0 * small**3 / (hw.eigh_gflops * 1e9) \
        + 2.0 * small * max(r, n) * k / (hw.gflops * 1e9)


def _roofline(flops: float, nbytes: float, hw: Hardware, itemsize: int = BYTES) -> float:
    return max(flops / (hw.rate(itemsize) * 1e9), nbytes / (hw.gbs * 1e9))


def default_rows(k: int, eps: float) -> int:
    return math.ceil(4 * k / eps**2)


@dataclass(frozen=True)
class Estimates:
    gram: float
    randomized: float
    sampling: float
    sampling_build: float

    def best_baseline(self) -> str:
        return "gram" if self.gram <= self.randomized else "randomized"

    def baseline_seconds(self) -> float:
        return min(self.gram, self.randomized)


def _fused_applies(hw: Hardware, n: int, itemsize: int, method: str, r: int, check_splits: int, check_shrink: int,
                   engine: str = "python") -> bool:
    have = len(hw.core_coefs) == _CORE_NCOEF and core.enabled() if engine == "core" else bool(hw.fused_coefs) and native.enabled()
    return have and itemsize in (4, 8) and n <= native.FUSED_MAX_N and method == "exact" \
        and check_splits >= 1 and r // check_shrink >= n


def estimate(m: int, n: int, k: int, rows_sketch: int, rows_solve: int, hw: Hardware,
             oversample: int = 10, power: int = 1, itemsize: int = BYTES,
             storage: Storage | None = None, block_rows: int = 1, extra_rows: int = 0,
             check_splits: int = 4, check_shrink: int = 4, engine: str = "python") -> Estimates:
    mn = float(m) * n
    gram_pass = hw.gram_native_seconds(m, n) if itemsize == 4 else None
    if gram_pass is None:
        gram_pass = max((2 * mn * n + 2 * mn) / (hw.rate(itemsize) * 1e9), mn * itemsize / (hw.gram_rate(itemsize) * 1e9))
    gram = gram_pass + 10 * n**3 / (hw.eigh_gflops * 1e9)
    p = 2 * power + 2
    qr_flops = (2 * power + 1) * 2.0 * m * (k + oversample) ** 2
    randomized = _roofline(2 * mn * (k + oversample) * p + 2 * mn * k, (p + 1) * mn * itemsize, hw, itemsize) + qr_flops / (hw.qr_gflops * 1e9)
    r, s = rows_sketch, rows_solve
    method = choose_method(r, n, k)
    blk = max(1, block_rows)
    if engine == "core" and _fused_applies(hw, n, itemsize, method, r, check_splits, check_shrink, "core"):
        sampling = float(np.dot(hw.core_coefs, core_features(r, s, r + extra_rows, n, k, check_splits)))
    elif _fused_applies(hw, n, itemsize, method, r, check_splits, check_shrink):
        sampling = float(np.dot(hw.fused_coefs, fused_features(r, s, r + extra_rows, n, k, check_splits)))
    else:
        memory = hw.sample_cost(itemsize, engine) * (2 * r + s) * n
        sketch = subspace_seconds(r, n, k, method, hw)
        projections = 2.0 * (r + s) * n * k / (hw.gflops * 1e9) + 2.0 * s * k * k / (hw.gflops * 1e9)
        if check_splits:
            sketch += check_splits * subspace_seconds(max(1, r // check_shrink), n, k, method, hw)
        sampling = memory + sketch + projections
    sampling += hw.draw_extra(math.ceil((r + s) / blk), m / blk, engine)
    build = max(2 * mn / (hw.rate(itemsize) * 1e9), hw.norm_seconds(m, n, itemsize)) + hw.cdf_row_s * m
    if storage is not None:
        cold_pass = storage.sequential_seconds(mn * itemsize)
        gram += cold_pass
        randomized += cold_pass
        build += cold_pass
        draws = math.ceil((2 * r + s + extra_rows) / blk)
        sampling += storage.random_seconds(draws, blk * n * itemsize)
    return Estimates(gram, randomized, sampling, build)
