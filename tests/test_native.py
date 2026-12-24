from __future__ import annotations

import numpy as np
import pytest

from qernel import NormSampler, native, solve
from qernel.sampling import row_norms_sq
from qernel.solvers import gram_and_atb, truncated_solve_gram
from qernel.synthetic import low_rank_problem

needs_native = pytest.mark.skipif(not native.status()["available"], reason=f"native kernels unavailable: {native.status()['reason']}")


@pytest.fixture(autouse=True)
def _restore_native_switch():
    before = native._enabled
    yield
    native.set_enabled(before)


def ref_norms(a):
    a64 = np.asarray(a, dtype=np.float64)
    return np.einsum("ij,ij->i", a64, a64)


@needs_native
@pytest.mark.parametrize("dtype,rtol", [(np.float32, 2e-6), (np.float64, 1e-12)])
@pytest.mark.parametrize("m,n", [(1, 1), (3, 5), (1000, 28), (4097, 77), (50_000, 3)])
def test_row_norms_match_numpy(dtype, rtol, m, n):
    a = np.random.default_rng(0).standard_normal((m, n)).astype(dtype)
    got = native.row_norms_sq(a)
    assert got is not None and got.dtype == np.float64 and got.shape == (m,)
    np.testing.assert_allclose(got, ref_norms(a), rtol=rtol)


@needs_native
def test_row_norms_on_strided_views_and_memmap(tmp_path):
    a = np.random.default_rng(1).standard_normal((3000, 30)).astype(np.float32)
    cols = a[:, 1:]
    np.testing.assert_allclose(native.row_norms_sq(cols), ref_norms(cols), rtol=2e-6)
    every_other = a[::2]
    np.testing.assert_allclose(native.row_norms_sq(every_other), ref_norms(every_other), rtol=2e-6)
    path = tmp_path / "a.f32"
    a.tofile(path)
    mm = np.memmap(path, dtype=np.float32, mode="r", shape=a.shape)
    np.testing.assert_allclose(native.row_norms_sq(mm[:, 1:]), ref_norms(a[:, 1:]), rtol=2e-6)


@needs_native
def test_unsupported_inputs_return_none():
    f = np.random.default_rng(2).standard_normal((100, 8))
    assert native.row_norms_sq(f.T) is None
    assert native.row_norms_sq(np.asfortranarray(f)) is None
    assert native.row_norms_sq(f.astype(np.float16)) is None
    assert native.row_norms_sq(np.arange(80).reshape(10, 8)) is None
    assert native.row_norms_sq(np.empty((0, 8))) is None
    assert native.row_norms_sq(f[0]) is None
    assert native.row_norms_sq([[1.0, 2.0]]) is None
    assert native.gather(f.astype(np.float16), np.array([0])) is None
    assert native.gram_atb(f, np.zeros(100)) is None
    f32 = f.astype(np.float32)
    assert native.gram_atb(f32, np.zeros(99)) is None
    assert native.gram_atb(f32, np.zeros(100, dtype=np.int64)) is None
    wide = np.zeros((10, native.GRAM_MAX_N + 1), dtype=np.float32)
    assert native.gram_atb(wide, np.zeros(10)) is None
    np.testing.assert_allclose(row_norms_sq(f.T), ref_norms(f.T))
    np.testing.assert_allclose(row_norms_sq(np.arange(80).reshape(10, 8)), ref_norms(np.arange(80).reshape(10, 8)))


@needs_native
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_gather_matches_fancy_indexing(dtype):
    rng = np.random.default_rng(3)
    a = rng.standard_normal((5000, 29)).astype(dtype)
    idx = rng.integers(0, 5000, size=700)
    got = native.gather(a, idx)
    assert got is not None and got.dtype == np.float64 and got.shape == (700, 29)
    np.testing.assert_array_equal(got, a[idx].astype(np.float64))
    w = rng.random(700) + 0.5
    np.testing.assert_allclose(native.gather(a, idx, w), a[idx].astype(np.float64) * w[:, None], rtol=1e-14)
    np.testing.assert_array_equal(native.gather(a[:, 1:], idx), a[idx][:, 1:].astype(np.float64))
    assert native.gather(a, np.array([], dtype=np.int64)).shape == (0, 29)
    assert native.gather(a, np.array([5000])) is None
    assert native.gather(a, np.array([-1])) is None
    assert native.gather(a, idx.astype(np.float64)) is None
    assert native.gather(a, idx, w[:-1]) is None


@needs_native
@pytest.mark.parametrize("m", [1, 3, 4, 5, 511, 512, 513, 1025, 10_001])
@pytest.mark.parametrize("n", [1, 3, 16, 17, 28, 100, 256])
def test_gram_matches_float64_reference(m, n):
    rng = np.random.default_rng(m * 1000 + n)
    a = rng.standard_normal((m, n)).astype(np.float32)
    b = rng.standard_normal(m).astype(np.float32)
    got = native.gram_atb(a, b)
    assert got is not None
    g, c = got
    a64, b64 = a.astype(np.float64), b.astype(np.float64)
    scale = max(1.0, np.abs(a64.T @ a64).max())
    np.testing.assert_allclose(g, a64.T @ a64, atol=2e-6 * scale, rtol=0)
    np.testing.assert_allclose(c, a64.T @ b64, atol=2e-6 * max(1.0, np.abs(a64.T @ b64).max()), rtol=0)
    np.testing.assert_array_equal(g, g.T)


@needs_native
def test_gram_with_float64_or_strided_target_and_strided_data():
    rng = np.random.default_rng(5)
    data = rng.standard_normal((3000, 30)).astype(np.float32)
    a, b32 = data[:, 1:], data[:, 0]
    g32, c32 = native.gram_atb(a, b32)
    a64 = a.astype(np.float64)
    np.testing.assert_allclose(g32, a64.T @ a64, atol=2e-6 * np.abs(a64.T @ a64).max(), rtol=0)
    np.testing.assert_allclose(c32, a64.T @ b32.astype(np.float64), atol=2e-6 * 60, rtol=0)
    b64 = data[:, 0].astype(np.float64)
    g2, c2 = native.gram_atb(a, b64)
    np.testing.assert_array_equal(g2, g32)
    np.testing.assert_allclose(c2, c32, atol=1e-9)


@needs_native
def test_gram_is_more_accurate_than_one_float32_sum():
    a = np.ones((200_000, 4), dtype=np.float32) * np.float32(1.1)
    g, _ = native.gram_atb(a, np.ones(200_000, dtype=np.float32))
    expect = 200_000 * float(np.float32(1.1)) ** 2
    assert abs(g[0, 0] / expect - 1) < 1e-6


@needs_native
def test_thread_count_changes_speed_not_answers():
    rng = np.random.default_rng(6)
    a = rng.standard_normal((60_000, 40)).astype(np.float32)
    b = rng.standard_normal(60_000).astype(np.float32)
    full = native.status()["threads"]
    g_many, c_many = native.gram_atb(a, b)
    n_many = native.row_norms_sq(a)
    try:
        native.set_threads(1)
        g_one, c_one = native.gram_atb(a, b)
        n_one = native.row_norms_sq(a)
    finally:
        native.set_threads(full)
    np.testing.assert_allclose(g_many, g_one, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(c_many, c_one, rtol=1e-6, atol=1e-6)
    np.testing.assert_array_equal(n_many, n_one)


@needs_native
def test_package_functions_use_the_kernels_and_agree_with_the_numpy_path():
    a, b, _ = low_rank_problem(30_000, 40, 6, decay=0.9, noise=0.05, balanced=False, seed=1, dtype=np.float32)
    native.set_enabled(True)
    g_n, c_n = gram_and_atb(a, b)
    norms_n = row_norms_sq(a)
    sampler_n = NormSampler(a)
    idx = np.array([5, 0, 29_999, 77])
    rows_n = sampler_n.gather(idx)
    x_n = truncated_solve_gram(a, b, 6)
    native.set_enabled(False)
    g_p, c_p = gram_and_atb(a, b)
    norms_p = row_norms_sq(a)
    rows_p = NormSampler(a).gather(idx)
    x_p = truncated_solve_gram(a, b, 6)
    np.testing.assert_allclose(g_n, g_p, rtol=1e-4, atol=1e-3)
    np.testing.assert_allclose(c_n, c_p, rtol=1e-4, atol=1e-3)
    np.testing.assert_allclose(norms_n, norms_p, rtol=2e-6)
    np.testing.assert_array_equal(rows_n, rows_p)
    np.testing.assert_allclose(x_n, x_p, rtol=1e-3, atol=1e-5)


@needs_native
def test_solve_gives_the_same_answer_with_and_without_the_kernels():
    a, b, _ = low_rank_problem(80_000, 32, 4, decay=1.0, noise=0.05, balanced=False, seed=2, dtype=np.float32)
    out = {}
    for flag in (True, False):
        native.set_enabled(flag)
        sampler = NormSampler(a)
        x, rep = solve(a, b, 4, sampler=sampler, eps=0.2, seed=3, policy="sampling")
        xe, rep_e = solve(a, b, 4, policy="gram")
        out[flag] = (x, xe, rep, rep_e)
    np.testing.assert_allclose(out[True][1], out[False][1], rtol=1e-3, atol=1e-5)
    assert out[True][2].path == out[False][2].path == "sampling"
    exact = out[False][1]
    for flag in (True, False):
        d = out[flag][0] - exact
        assert np.linalg.norm(d) <= 0.2 * np.linalg.norm(exact)


def test_everything_works_when_the_library_is_missing(monkeypatch):
    saved = dict(native._state)
    try:
        monkeypatch.setitem(native._state, "tried", True)
        monkeypatch.setitem(native._state, "lib", None)
        monkeypatch.setitem(native._state, "reason", "simulated")
        a = np.random.default_rng(7).standard_normal((500, 12)).astype(np.float32)
        b = np.random.default_rng(8).standard_normal(500).astype(np.float32)
        assert native.row_norms_sq(a) is None and native.gather(a, np.array([1])) is None and native.gram_atb(a, b) is None
        assert native.status()["available"] is False and not native.enabled()
        np.testing.assert_allclose(row_norms_sq(a), ref_norms(a), rtol=2e-6)
        g, c = gram_and_atb(a, b)
        np.testing.assert_allclose(g, a.astype(np.float64).T @ a.astype(np.float64), rtol=1e-4, atol=1e-3)
        assert NormSampler(a).gather(np.array([3, 3])).shape == (2, 12)
    finally:
        native._state.clear()
        native._state.update(saved)


def test_environment_switch_and_missing_compiler_are_reported(monkeypatch):
    saved = dict(native._state)
    try:
        native._state.update(tried=False, lib=None, reason="not tried yet", path=None, flags=None)
        monkeypatch.setenv("QERNEL_NATIVE", "0")
        assert native._load() is None and "QERNEL_NATIVE=0" in native.status()["reason"]
        native._state.update(tried=False, lib=None, reason="not tried yet", path=None, flags=None)
        monkeypatch.setenv("QERNEL_NATIVE", "1")
        monkeypatch.setattr(native, "_compiler", lambda: None)
        assert native._load() is None and "no C compiler" in native.status()["reason"]
    finally:
        native._state.clear()
        native._state.update(saved)
