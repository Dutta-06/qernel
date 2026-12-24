import inspect
import numpy as np
import pytest

from qernel import NormSampler, solve
from qernel.cost_model import Hardware
from qernel.quality import ConvergenceCheck, sampled_solve_with_check
from qernel.solvers import gram_and_atb, truncated_solve_gram
from qernel.synthetic import low_rank_problem
K = 6

@pytest.fixture(scope="module")
def hard():
    a, b, _ = low_rank_problem(60_000, 48, 32, decay=0.93, noise=0.05, balanced=False, seed=0)
    g, c = gram_and_atb(a, b)
    bb = float(b @ b)
    x_exact = truncated_solve_gram(a, b, K)

    def rho(x):
        return float((x @ g @ x - 2 * c @ x + bb) / bb)
    return a, b, x_exact, rho, rho(x_exact)

def _check(spread=0.02, spread_se=0.001, loss_sd=0.06):
    return ConvergenceCheck(spread, spread_se, 0.5, 4, 4, 100, loss_sd=loss_sd)

def test_loss_sd_tracks_the_spread_of_the_true_loss_excess(hard):
    a, b, _, rho, rho_star = hard
    sampler = NormSampler(a)
    excess, est = [], []
    for seed in range(30):
        x, _, ck = sampled_solve_with_check(sampler, b, K, 2400, np.random.default_rng(seed))
        excess.append(rho(x) / rho_star - 1.0)
        est.append(ck.loss_sd)
    excess, est = np.array(excess), np.array(est)
    assert np.all(est >= 0) and np.all(np.isfinite(est))
    assert 0.5 < np.median(est) / excess.std(ddof=1) < 2.0
    assert excess.min() < 0 < excess.max()

def test_loss_noise_falls_like_sqrt_rows_while_the_distance_falls_like_rows(hard):
    a, b, x_exact, rho, rho_star = hard
    g, _ = gram_and_atb(a, b)
    bb = float(b @ b)
    sampler = NormSampler(a)
    dist, sd = {}, {}
    for rows in (600, 4800):
        d_, e_ = [], []
        for seed in range(30):
            x, _, _ = sampled_solve_with_check(sampler, b, K, rows, np.random.default_rng(seed))
            d = x - x_exact
            d_.append(float(d @ g @ d / (rho_star * bb)))
            e_.append(rho(x) / rho_star - 1.0)
        dist[rows], sd[rows] = np.mean(d_), np.std(e_, ddof=1)
    fall_dist, fall_loss = dist[600] / dist[4800], sd[600] / sd[4800]
    assert 4.0 < fall_dist  
    assert 1.5 < fall_loss < 5.0  
    assert fall_dist > 1.8 * fall_loss

def test_loss_sd_needs_three_shares(hard):
    a, b, *_ = hard
    sampler = NormSampler(a)
    _, _, two = sampled_solve_with_check(sampler, b, K, 1200, np.random.default_rng(0), splits=2)
    _, _, three = sampled_solve_with_check(sampler, b, K, 1200, np.random.default_rng(0), splits=3)
    assert np.isnan(two.loss_sd) and np.isfinite(three.loss_sd)
    assert not two.trusted(loss_tol=0.5)  
    assert two.loss_upper() == float("inf")

def test_trusted_applies_the_loss_bound_only_when_asked():
    ck = _check(spread=0.02, loss_sd=0.06)  
    assert ck.trusted(0.05)
    assert ck.loss_upper() == pytest.approx(0.02 + 2 * 0.06)
    assert not ck.trusted(0.05, loss_tol=0.03)
    assert ck.trusted(0.05, loss_tol=0.2)
    assert not _check(spread=0.2).trusted(0.05, loss_tol=1.0)  

def test_rows_needed_for_the_loss_solves_the_scaling_equation():
    ck = _check(spread=0.02, spread_se=0.001, loss_sd=0.06)
    base = ck.rows_needed(3200, tol=0.01)  
    with_loss = ck.rows_needed(3200, tol=0.01, loss_tol=0.05, margin=1.0)
    assert with_loss > base  
    t = with_loss / 3200
    assert 0.02 / t + 2 * 0.06 / np.sqrt(t) == pytest.approx(0.05, rel=1e-3)  
    assert ck.rows_needed(3200, tol=0.01, loss_tol=0.5) == base  
    assert ck.rows_needed(3200, tol=0.01, loss_tol=0.0) == 6400  
    nan = ConvergenceCheck(0.02, 0.001, 0.5, 4, 2, 100)  
    assert nan.rows_needed(3200, tol=0.01, loss_tol=0.05) == 6400

def test_default_loss_tol_is_a_few_percent_and_can_be_switched_off():
    assert inspect.signature(solve).parameters["loss_tol"].default == 0.03

def test_loss_gate_falls_back_where_the_distance_is_fine_but_the_loss_is_not(hard):
    a, b, x_exact, rho, rho_star = hard
    sampler = NormSampler(a)
    runs = {}
    for lt in (None, 0.03):
        runs[lt] = [solve(a, b, K, sampler=sampler, eps=0.07, seed=s, policy="auto", min_speedup=0.0, loss_tol=lt) for s in range(8)]
    sampled = {lt: sum(rep.path == "sampling" for _, rep in r) for lt, r in runs.items()}
    assert sampled[None] > sampled[0.03]
    assert all("loss" not in rep.reason or rep.path == "sampling" for _, rep in runs[None])
    loss_falls = [rep for _, rep in runs[0.03] if rep.path != "sampling" and "loss_tol" in rep.reason]
    assert loss_falls, "expected at least one fallback caused by the loss bound"
    for rep in loss_falls:
        assert rep.trusted is False and rep.loss_sd is not None and rep.loss_upper > 0.03
    x, rep = next((x, rep) for x, rep in runs[0.03] if rep.path != "sampling")
    assert rho(x) / rho_star - 1.0 == pytest.approx(0.0, abs=1e-6) or rep.path == "randomized"

def test_report_carries_the_loss_numbers_on_the_sampling_path():
    a, b, _ = low_rank_problem(30_000, 16, 3, noise=0.05, seed=4)
    _, rep = solve(a, b, 3, policy="sampling", seed=0)
    assert rep.path == "sampling" and rep.loss_sd is not None and np.isfinite(rep.loss_sd)
    assert rep.loss_upper == pytest.approx(rep.spread + 2 * rep.loss_sd)

def test_retry_is_skipped_when_it_could_not_pay_and_the_report_says_why():
    a, b, _ = low_rank_problem(200_000, 64, 4, noise=0.05, seed=3)
    slow_disk = Hardware(gflops=100.0, gbs=0.05)  
    sampler = NormSampler(a)  
    _, rep = solve(a, b, 4, sampler=sampler, policy="auto", eps=0.2, seed=0, hardware=slow_disk, quality_tol=1e-9, loss_tol=None,
                   max_rows_fraction=1.0, min_speedup=2.0)
    assert rep.path in {"gram", "randomized"} and "would no longer beat" in rep.reason
    assert rep.entries_read < 2 * 200_000 * 64 * 5 + 1_000_000
    _, rep2 = solve(a, b, 4, sampler=sampler, policy="auto", eps=0.2, seed=0, hardware=slow_disk, quality_tol=1e-9, loss_tol=None,
                    max_rows_fraction=1.0, min_speedup=0.0) 
    assert "would no longer beat" not in rep2.reason

def test_retry_that_exceeds_the_row_budget_is_not_attempted(hard):
    a, b, *_ = hard
    _, rep = solve(a, b, K, sampler=NormSampler(a), eps=0.2, seed=0, policy="auto", min_speedup=0.0, loss_tol=0.001)
    assert rep.path in {"gram", "randomized"} and "a retry would need about" in rep.reason