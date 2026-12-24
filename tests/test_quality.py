import numpy as np
import pytest

from qernel import NormSampler
from qernel.quality import ConvergenceCheck, sampled_solve_with_check
from qernel.solvers import gram_and_atb, truncated_solve_gram
from qernel.synthetic import low_rank_problem

def _true_distance(a, b, x, x_exact):
    g, _ = gram_and_atb(a, b)
    d = x - x_exact
    resid = np.asarray(a, np.float64) @ x_exact - b
    return float(d @ g @ d / (resid @ resid))

def test_spread_tracks_the_true_distance_and_shrinks_with_rows():
    a, b, _ = low_rank_problem(100_000, 32, 4, decay=1.0, noise=0.05, seed=3)
    sampler = NormSampler(a)
    x_exact = truncated_solve_gram(a, b, 4)
    mean_true, mean_spread = {}, {}
    for rows in (200, 3200):
        true, est = [], []
        for seed in range(8):
            x, _, ck = sampled_solve_with_check(sampler, b, 4, rows, np.random.default_rng(seed))
            true.append(_true_distance(a, b, x, x_exact))
            est.append(ck.spread)
        mean_true[rows], mean_spread[rows] = np.mean(true), np.mean(est)
    for rows in (200, 3200):  
        assert 0.3 < mean_spread[rows] / mean_true[rows] < 3.0
    assert mean_spread[3200] < 0.2 * mean_spread[200] 

def test_spread_is_never_negative_and_check_is_finite():
    a, b, _ = low_rank_problem(50_000, 16, 3, noise=0.05, seed=4)
    for seed in range(5):
        _, sk, ck = sampled_solve_with_check(NormSampler(a), b, 3, 400, np.random.default_rng(seed))
        assert ck.spread >= 0 and np.isfinite(ck.spread_se) and 0 < ck.rel_residual < 1
        assert sk.k == 3 and sk.rows_read == 400

def test_flat_spectrum_is_rejected_by_most_seeds():
    a, b, _ = low_rank_problem(200_000, 128, 64, noise=0.05, balanced=True, seed=5)
    sampler = NormSampler(a)
    ok = [sampled_solve_with_check(sampler, b, 8, 800, np.random.default_rng(s))[2].trusted() for s in range(8)]
    assert sum(ok) <= 2

def test_block_sampled_check_runs_and_groups_validation_draws(tmp_path):
    a, b, _ = low_rank_problem(60_000, 16, 4, noise=0.05, seed=6)
    a = a.astype(np.float32)
    mm = np.memmap(tmp_path / "a.dat", dtype=np.float32, mode="w+", shape=a.shape)
    mm[:] = a
    mm.flush()
    ro = np.memmap(tmp_path / "a.dat", dtype=np.float32, mode="r", shape=a.shape)
    sampler = NormSampler(ro, block_rows=256)
    _, _, ck = sampled_solve_with_check(sampler, b, 4, 4096, np.random.default_rng(0))
    assert sampler.effective_block_rows(4096) > 1
    assert ck.val_draws < 4096
    assert np.isfinite(ck.spread) and np.isfinite(ck.spread_se)

def test_trusted_uses_an_upper_bound_and_rows_needed_scales_with_it():
    ck = ConvergenceCheck(spread=0.005, spread_se=0.001, rel_residual=0.1, shrink=4, splits=4, val_draws=100)
    assert ck.trusted(0.01) and not ck.trusted(0.006)
    assert not ConvergenceCheck(0.005, 0.003, 0.1, 4, 4, 100).trusted(0.01)  
    assert not ConvergenceCheck(float("inf"), float("inf"), 0.0, 4, 4, 1).trusted(1e9)
    bad = ConvergenceCheck(0.018, 0.001, 0.1, 4, 4, 100)  
    assert bad.rows_needed(1000, 0.01, margin=1.0) == 2000
    assert bad.rows_needed(1000, 0.01) == 2500  

def test_bad_arguments_are_refused():
    a, b, _ = low_rank_problem(10_000, 8, 2, seed=7)
    s = NormSampler(a)
    with pytest.raises(ValueError):
        sampled_solve_with_check(s, b, 2, 100, np.random.default_rng(0), shrink=1)
    with pytest.raises(ValueError):
        sampled_solve_with_check(s, b, 2, 100, np.random.default_rng(0), shrink=4, splits=5)
    with pytest.raises(ValueError):
        sampled_solve_with_check(s, b, 0, 100, np.random.default_rng(0))