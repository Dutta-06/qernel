import numpy as np
import pytest
from qernel.solvers import gram_and_atb, truncated_solve_dense_svd, truncated_solve_gram, truncated_solve_randomized

def _problem(m=6000, n=24, seed=0):
    rng = np.random.default_rng(seed)
    scales = np.array([6, 5, 4, 3, 2, 1, 0.3] + [0.05]*(n-7))
    a = rng.standard_normal((m, n))*scales
    b = a @ rng.standard_normal(n) + 0.1*rng.standard_normal(m)
    return a, b

def _rel(x, ref):
    return np.linalg.norm(x - ref)/np.linalg.norm(ref)

@pytest.mark.parametrize("ridge", [0.0, 3.0])
def test_one_pass_gram_matches_full_svd_pcr(ridge):
    a, b = _problem()
    ref = truncated_solve_dense_svd(a, b, 5, ridge)
    assert _rel(truncated_solve_gram(a, b, 5, ridge), ref) < 1e-10

def test_float32_input_stays_close_to_float64_reference():
    a, b = _problem()
    ref = truncated_solve_dense_svd(a, b, 5)
    assert _rel(truncated_solve_gram(a.astype(np.float32), b, 5), ref) < 1e-3

def test_chunked_gram_equals_single_gemm():
    a, b = _problem(m=70_000, n=8)
    g, atb = gram_and_atb(a.astype(np.float32), b)
    assert _rel(g, a.T @ a) < 1e-5 and _rel(atb, a.T @ b) < 1e-4

def test_memmap_is_streamed_and_matches(tmp_path):
    a, b = _problem()
    a32 = a.astype(np.float32)
    mm = np.memmap(tmp_path/"a.dat", dtype=np.float32, mode="w+", shape=a32.shape)
    mm[:] = a32
    mm.flush()
    ro = np.memmap(tmp_path/"a.dat", dtype=np.float32, mode="r", shape=a32.shape)
    assert _rel(truncated_solve_gram(ro, b, 5), truncated_solve_gram(a32, b, 5)) < 1e-6

def test_k_beyond_numerical_rank_does_not_blow_up():
    rng = np.random.default_rng(1)
    a = rng.standard_normal((3000, 3)) @ rng.standard_normal((3, 12))
    b = a @ rng.standard_normal(12)
    x = truncated_solve_gram(a, b, 8)
    assert np.all(np.isfinite(x))
    assert np.linalg.norm(a @ x - b) < 1e-6 * np.linalg.norm(b)

def test_randomized_baseline_close_to_exact_withgap():
    a, b = _problem()
    ref = truncated_solve_gram(a, b, 5)
    x = truncated_solve_randomized(a, b, 5, np.random.default_rng(0))
    assert np.linalg.norm(a @ x - b) < 1.05 * np.linalg.norm(a @ ref - b)