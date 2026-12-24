from __future__ import annotations

import numpy as np
import pytest
from tests.reference_check import reference_solve_with_check

from qernel import NormSampler, native, quality
from qernel.quality import sampled_solve_with_check
from qernel.synthetic import low_rank_problem

needs_native = pytest.mark.skipif(not native.status()["available"], reason=f"native kernels unavailable: {native.status()['reason']}")


@pytest.fixture(autouse=True)
def _restore_native_switch():
    before = native._enabled
    yield
    native.set_enabled(before)


CASES = [(37, 5, 700, 4), (8, 8, 9, 1), (90, 20, 3000, 4), (3, 1, 17, 2), (130, 13, 513, 4), (256, 16, 300, 3), (9, 3, 257, 16)]


def _setup(dtype, n, k, r, ngrp, seed=0):
    rng = np.random.default_rng(seed)
    m = 4000
    big = rng.standard_normal((m, n + 3)).astype(dtype)
    a = big[:, 1 : 1 + n]
    idx = rng.integers(0, m, r)
    w = rng.random(r) + 0.5
    b = rng.standard_normal(r)
    grp = rng.integers(0, ngrp, r).astype(np.uint8)
    subs = np.stack([np.linalg.qr(rng.standard_normal((n, k)))[0] for _ in range(1 + ngrp)])
    return a, idx, w, b, grp, subs


def _rel(x, ref):
    return np.abs(x - ref).max() / (np.abs(ref).max() + 1e-300)


@needs_native
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("n,k,r,ngrp", CASES)
def test_group_grams_match_numpy(dtype, n, k, r, ngrp):
    a, idx, w, _, grp, _ = _setup(dtype, n, k, r, ngrp)
    g = native.group_grams(a, idx, w, grp, ngrp)
    assert g is not None and g.shape == (ngrp, n, n) and g.dtype == np.float64
    rows = a[idx].astype(np.float64) * w[:, None]
    for j in range(ngrp):
        ref = rows[grp == j].T @ rows[grp == j]
        assert _rel(g[j], ref) < 1e-12
        assert np.array_equal(g[j], g[j].T)


@needs_native
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("n,k,r,ngrp", CASES)
def test_project_normal_matches_numpy(dtype, n, k, r, ngrp):
    a, idx, w, b, grp, subs = _setup(dtype, n, k, r, ngrp)
    out = native.project_normal(a, idx, w, w * b, grp, ngrp, subs)
    assert out is not None
    ztz, ztb = out
    assert ztz.shape == (1 + ngrp, k, k) and ztb.shape == (1 + ngrp, k)
    rows = a[idx].astype(np.float64)
    for s in range(1 + ngrp):
        sel = np.ones(r, bool) if s == 0 else grp == s - 1
        z = (rows[sel] @ subs[s]) * w[sel, None]
        assert _rel(ztz[s], z.T @ z) < 1e-12
        assert _rel(ztb[s], z.T @ (w[sel] * b[sel])) < 1e-12


@needs_native
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("n,k,r,ngrp", CASES)
def test_predict_matches_numpy(dtype, n, k, r, ngrp):
    a, idx, *_ = _setup(dtype, n, k, r, ngrp)
    coefs = np.random.default_rng(1).standard_normal((n, 1 + ngrp))
    got = native.predict(a, idx, coefs)
    assert got is not None and got.shape == (r, 1 + ngrp)
    assert _rel(got, a[idx].astype(np.float64) @ coefs) < 1e-12


@needs_native
def test_row_kernels_read_a_memmap(tmp_path):
    a0 = np.random.default_rng(2).standard_normal((2000, 20)).astype(np.float32)
    path = tmp_path / "a.f32"
    a0.tofile(path)
    a = np.memmap(path, dtype=np.float32, mode="r", shape=a0.shape)
    idx = np.sort(np.random.default_rng(3).integers(0, 2000, 300))
    w, grp = np.ones(300), np.zeros(300, np.uint8)
    assert np.array_equal(native.group_grams(a, idx, w, grp, 1), native.group_grams(a0, idx, w, grp, 1))
    assert np.array_equal(native.predict(a, idx, np.ones((20, 2))), native.predict(a0, idx, np.ones((20, 2))))


@needs_native
def test_row_kernels_refuse_what_they_cannot_do():
    rng = np.random.default_rng(0)
    a = rng.standard_normal((50, 6)).astype(np.float32)
    ok = dict(indices=np.array([0, 1]), weights=np.ones(2), groups=np.zeros(2, np.uint8))
    assert native.group_grams(a, ok["indices"], ok["weights"], ok["groups"], 1) is not None
    assert native.group_grams(a, np.array([0, 50]), ok["weights"], ok["groups"], 1) is None
    assert native.group_grams(a, np.array([-1, 1]), ok["weights"], ok["groups"], 1) is None
    assert native.group_grams(a, ok["indices"], ok["weights"], np.array([0, 5], np.uint8), 2) is None
    assert native.group_grams(a, ok["indices"], ok["weights"], ok["groups"], 17) is None
    assert native.group_grams(a, ok["indices"], np.ones(3), ok["groups"], 1) is None
    assert native.group_grams(a, np.array([], dtype=np.int64), np.ones(0), np.zeros(0, np.uint8), 1) is None
    assert native.group_grams(a.astype(np.int32), ok["indices"], ok["weights"], ok["groups"], 1) is None
    wide = np.zeros((4, native.FUSED_MAX_N + 1), np.float32)
    assert native.group_grams(wide, np.array([0]), np.ones(1), np.zeros(1, np.uint8), 1) is None
    assert not native.fused_ready(wide) and native.fused_ready(a)
    v = np.zeros((2, 6, 2))
    assert native.project_normal(a, np.array([0, 50]), np.ones(2), np.ones(2), np.zeros(2, np.uint8), 1, v) is None
    assert native.project_normal(a, ok["indices"], np.ones(2), np.ones(2), np.array([0, 99], np.uint8), 1, v) is None
    assert native.project_normal(a, ok["indices"], np.ones(2), np.ones(2), ok["groups"], 1, np.zeros((3, 6, 2))) is None
    assert native.predict(a, np.array([0, 50]), np.ones((6, 1))) is None
    assert native.predict(a, ok["indices"], np.ones((5, 1))) is None


def test_fused_ready_is_false_with_the_kernels_off():
    a = np.zeros((10, 4), np.float32)
    native.set_enabled(False)
    assert not native.fused_ready(a)


@needs_native
@pytest.mark.parametrize("m", [1, 2, 3, 7, 15, 16, 17, 255, 1000, 65_537])
@pytest.mark.parametrize("zero_frac", [0.0, 0.5, 0.99])
def test_sample_rows_kernel_is_bit_identical_to_searchsorted(m, zero_frac):
    rng = np.random.default_rng(m)
    norms = rng.random(m) * (rng.random(m) >= zero_frac)
    if norms.sum() == 0:
        norms[rng.integers(0, m)] = 1.0
    cdf = np.cumsum(norms)
    fro = float(cdf[-1])
    for count in (0, 1, 15, 16, 17, 33, 1000):
        u = np.sort(rng.random(count)) * fro
        if count:
            u = np.sort(np.concatenate([u, cdf[rng.integers(0, m, min(5, m))], [0.0, fro, np.nextafter(fro, 0)]]))
        got = native.sample_rows(cdf, norms, u, fro)
        idx = np.minimum(np.searchsorted(cdf, u, side="right"), m - 1)
        assert got is not None
        assert np.array_equal(got[0], idx) and got[0].dtype == np.int64
        assert np.array_equal(got[1], norms[idx] / fro)


@needs_native
def test_sample_rows_kernel_refuses_what_it_cannot_do():
    cdf = np.cumsum(np.ones(100))
    norms = np.ones(100)
    u = np.array([1.0, 2.0])
    assert native.sample_rows(cdf, norms, u, 100.0) is not None
    assert native.sample_rows(cdf.astype(np.float32), norms, u, 100.0) is None
    assert native.sample_rows(cdf[::2], norms[::2], u, 100.0) is None
    assert native.sample_rows(cdf, norms[:50], u, 100.0) is None
    assert native.sample_rows(cdf, norms, u, float("inf")) is None
    assert native.sample_rows(cdf, norms, u, float("nan")) is None
    native.set_enabled(False)
    assert native.sample_rows(cdf, norms, u, 100.0) is None


@needs_native
def test_sampler_draws_are_the_same_with_and_without_the_kernel():
    a = np.random.default_rng(4).standard_normal((30_000, 12)).astype(np.float32)
    s = NormSampler(a)
    for count in (1, 50, 1000, 7777):
        native.set_enabled(True)
        fast = s.sample_rows(count, np.random.default_rng(count))
        native.set_enabled(False)
        slow = s.sample_rows(count, np.random.default_rng(count))
        assert np.array_equal(fast.indices, slow.indices)
        assert np.array_equal(fast.probs, slow.probs)


FIELDS = ("spread", "spread_se", "rel_residual", "excess", "excess_se", "loss_sd")


def _same(sampler, b, k, rows, seed, **kw):
    x0, sk0, c0 = reference_solve_with_check(sampler, b, k, rows, np.random.default_rng(seed), **kw)
    x1, sk1, c1 = sampled_solve_with_check(sampler, b, k, rows, np.random.default_rng(seed), **kw)
    assert np.abs(x1 - x0).max() <= 1e-8 * np.abs(x0).max()
    assert np.abs(sk1.v @ sk1.v.T - sk0.v @ sk0.v.T).max() <= 1e-9
    assert np.abs(sk1.sigma - sk0.sigma).max() <= 1e-9 * sk0.sigma.max()
    assert c1.method == c0.method
    for f in FIELDS:
        u, v = getattr(c0, f), getattr(c1, f)
        assert (np.isnan(u) and np.isnan(v)) or abs(u - v) <= 1e-8 * max(abs(u), 1e-12), (f, u, v)
    return x1, sk1, c1


class Spy:

    def __init__(self, monkeypatch):
        self.calls = {"group_grams": 0, "project_normal": 0, "predict": 0}
        for name in self.calls:
            real = getattr(native, name)

            def wrapper(*args, _real=real, _name=name, **kw):
                self.calls[_name] += 1
                return _real(*args, **kw)

            monkeypatch.setattr(native, name, wrapper)

    @property
    def fused(self) -> bool:
        return all(c == 1 for c in self.calls.values())

    @property
    def plain(self) -> bool:
        return self.calls["group_grams"] == 0 and self.calls["project_normal"] == 0


def _problem(n, nm, dtype, m=30_000, seed=3):
    rank = min(8, n) if nm == "gapped" else min(40, n)
    a, b, _ = low_rank_problem(m, n, rank, decay=1.0 if nm == "gapped" else 0.95, noise=0.05, seed=seed)
    return a.astype(dtype), b


@needs_native
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("n,k,rows", [(12, 3, 900), (37, 8, 3000), (90, 8, 3000), (90, 3, 900)])
@pytest.mark.parametrize("nm", ["gapped", "broad"])
def test_fused_query_matches_the_plain_original(monkeypatch, dtype, n, k, rows, nm):
    a, b = _problem(n, nm, dtype)
    sampler = NormSampler(a)
    spy = Spy(monkeypatch)
    for seed in (0, 1):
        _same(sampler, b, k, rows, seed)
    assert spy.calls == {"group_grams": 2, "project_normal": 2, "predict": 2}


@needs_native
@pytest.mark.parametrize("kw", [dict(ridge=0.5), dict(splits=2), dict(shrink=3, splits=3), dict(solve_rows=500, val_rows=700), dict(shrink=8, splits=8)])
def test_fused_query_options(monkeypatch, kw):
    a, b = _problem(24, "broad", np.float32)
    sampler = NormSampler(a)
    spy = Spy(monkeypatch)
    _same(sampler, b, 5, 4000, 7, **kw)
    assert spy.fused, spy.calls


@needs_native
def test_fused_query_on_a_memmap_with_block_sampling(monkeypatch, tmp_path):
    a0, b = _problem(20, "gapped", np.float32, m=40_000)
    path = tmp_path / "a.f32"
    a0.tofile(path)
    a = np.memmap(path, dtype=np.float32, mode="r", shape=a0.shape)
    sampler = NormSampler(a, block_rows=64, min_draws=8)
    spy = Spy(monkeypatch)
    _same(sampler, b, 4, 2000, 3)
    assert spy.fused, spy.calls


def test_plain_steps_run_when_the_kernels_are_off(monkeypatch):
    a, b = _problem(20, "gapped", np.float32)
    sampler = NormSampler(a)
    native.set_enabled(False)
    spy = Spy(monkeypatch)
    _same(sampler, b, 4, 1500, 1)
    assert spy.plain, spy.calls


@needs_native
def test_plain_steps_run_for_unsupported_matrices(monkeypatch):
    spy = Spy(monkeypatch)
    a, b = _problem(20, "gapped", np.float32)
    _same(NormSampler(a.astype(np.float16)), b, 4, 1500, 1)
    a, b = _problem(native.FUSED_MAX_N + 8, "broad", np.float32, m=20_000)
    _same(NormSampler(a), b, 4, 2000, 1)
    assert spy.plain, spy.calls


@needs_native
def test_plain_steps_run_when_the_shares_are_shorter_than_n(monkeypatch):
    a, b = _problem(90, "broad", np.float64)
    spy = Spy(monkeypatch)
    _same(NormSampler(a), b, 3, 200, 2, shrink=4)
    assert spy.plain, spy.calls


@needs_native
def test_plain_steps_run_on_the_iterative_route(monkeypatch):
    a, b = _problem(120, "broad", np.float32, m=50_000)
    spy = Spy(monkeypatch)
    _same(NormSampler(a), b, 2, 6000, 5, method="iterative")
    assert spy.plain, spy.calls


@needs_native
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_fused_false_forces_the_plain_steps_and_the_same_answer(monkeypatch, dtype):
    a, b = _problem(40, "broad", dtype)
    sampler = NormSampler(a)
    spy = Spy(monkeypatch)
    x_plain, _, c_plain = sampled_solve_with_check(sampler, b, 6, 3000, np.random.default_rng(3), fused=False)
    assert spy.plain, spy.calls
    x_none, _, c_none = sampled_solve_with_check(sampler, b, 6, 3000, np.random.default_rng(3))
    x_true, _, _ = sampled_solve_with_check(sampler, b, 6, 3000, np.random.default_rng(3), fused=True)
    assert spy.calls["group_grams"] == 2 and spy.calls["project_normal"] == 2
    for x in (x_none, x_true):
        assert _rel(x, x_plain) < 1e-8
    assert abs(c_plain.spread - c_none.spread) <= 1e-8 * max(abs(c_none.spread), 1e-12)


@needs_native
def test_fused_true_cannot_force_a_fused_path_that_does_not_apply(monkeypatch):
    a, b = _problem(90, "broad", np.float64)
    sampler = NormSampler(a)
    spy = Spy(monkeypatch)
    x, _, _ = sampled_solve_with_check(sampler, b, 3, 200, np.random.default_rng(2), shrink=4, fused=True)
    x0, _, _ = reference_solve_with_check(sampler, b, 3, 200, np.random.default_rng(2), shrink=4)
    assert spy.plain, spy.calls
    assert _rel(x, x0) < 1e-8


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_fused_algebra_in_numpy_matches_the_plain_original(monkeypatch, dtype):
    a, b = _problem(30, "broad", dtype)
    sampler = NormSampler(a)
    native.set_enabled(False)
    monkeypatch.setattr(native, "fused_ready", lambda a: True)
    _same(sampler, b, 6, 3000, 4)
    _same(sampler, b, 6, 3000, 5, ridge=0.25, splits=2)


@needs_native
def test_the_numpy_helpers_match_the_kernels(monkeypatch):
    a, idx, w, b, grp, subs = _setup(np.float32, 40, 6, 900, 4)
    sampler = NormSampler(a)
    g_c = quality._group_grams(sampler, idx, w, grp, 4)
    ne_c = quality._normal_equations(sampler, idx, w, w * b, grp, 4, subs)
    pr_c = quality._predict(sampler, idx, subs[0])
    native.set_enabled(False)
    assert _rel(quality._group_grams(sampler, idx, w, grp, 4), g_c) < 1e-12
    ztz, ztb = quality._normal_equations(sampler, idx, w, w * b, grp, 4, subs)
    assert _rel(ztz, ne_c[0]) < 1e-12 and _rel(ztb, ne_c[1]) < 1e-12
    assert _rel(quality._predict(sampler, idx, subs[0]), pr_c) < 1e-12
