import numpy as np
import pytest
from qernel import NormSampler, sketch_subspace
from qernel.synthetic import low_rank_problem

def test_row_probabilities_match_squared_norms():
    rng = np.random.default_rng(0)
    a = rng.standard_normal((50, 8)) * rng.uniform(0.1, 3.0, size=(50, 1))
    s = NormSampler(a)
    draws = s.sample_rows(400_000, rng)
    freq = np.bincount(draws.indices, minlength=50)/400_000
    expected = (a**2).sum(1)/(a**2).sum()
    assert np.abs(freq-expected).max() < 3e-3
    np.testing.assert_allclose(draws.probs, expected[draws.indices])

def test_zero_rows_are_never_sampled():
    a = np.zeros((10, 3))
    a[[2,7]] = 1.0
    draws = NormSampler(a).sample_rows(10_000, np.random.default_rng(1))
    assert set(np.unique(draws.indices)) <= {2,7}

def test_all_zero_matrix_is_rejected():
    with pytest.raises(ValueError):
        NormSampler(np.zeros((4,4)))

def test_weighted_sketch_gram_is_unbiased_and_improves_with_rows():
    rng = np.random.default_rng(2)
    a, _, _ = low_rank_problem(20_000, 16, 4, noise=0.05, seed=3)
    s = NormSampler(a)
    exact = a.T @ a

    def err(r):
        d = s.sample_rows(r, rng)
        sk = s.gather(d.indices) * d.weights[:, None]
        return np.linalg.norm(sk.T @ sk - exact)/np.linalg.norm(exact)

    small = np.mean([err(100) for _ in range(20)])
    large = np.mean([err(4000) for _ in range(20)])
    assert large < small/3

def test_subspace_matches_exact_top_singular_vectors():
    a, _, _ = low_rank_problem(50_000, 32, 4, noise=0.01, seed=4)
    sk = sketch_subspace(NormSampler(a), 4, 3000, np.random.default_rng(5))
    _, _, vt = np.linalg.svd(a, full_matrices=False)
    cos = np.linalg.svd(sk.v.T @ vt[:4].T, compute_uv=False)
    assert cos.min() > 0.97
    assert sk.trusted()

def test_memmap_matric_is_supported(tmp_path):
    mm = np.lib.format.open_memmap(tmp_path / "a.npy", mode="w+", dtype=np.float32, shape=(30_000, 24))
    low_rank_problem(30_000, 24, 3, noise=0.02, seed=6, out=mm)
    mm.flush()
    ro = np.load(tmp_path/"a.npy", mmap_mode="r")
    sk = sketch_subspace(NormSampler(ro), 3, 2000, np.random.default_rng(7))
    assert sk.v.shape == (24, 3)