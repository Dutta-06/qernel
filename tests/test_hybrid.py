import numpy as np
import pytest

torch = pytest.importorskip("torch")

from qernel import NormSampler
from qernel.hybrid import STAGES, HybridSolver
from qernel.quality import sampled_solve_with_check
from qernel.subspace import choose_method
from qernel.synthetic import low_rank_problem

FIELDS = ("spread", "spread_se", "rel_residual", "excess", "excess_se", "loss_sd")


def _problem(m=20_000, n=24, rank=4, dtype=np.float32, seed=5):
    a, b, _ = low_rank_problem(m, n, rank, decay=0.7, noise=0.05, seed=seed, dtype=dtype)
    return a, b


def _same_check(got, want, rel=1e-6):
    for name in FIELDS:
        g, w = getattr(got, name), getattr(want, name)
        assert g == pytest.approx(w, rel=rel, abs=1e-12, nan_ok=True), name
    assert (got.shrink, got.splits, got.val_draws, got.method) == (want.shrink, want.splits, want.val_draws, want.method)


@pytest.mark.parametrize("eigh_on", ["cpu", "device"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_same_answer_and_check_as_the_cpu_version(eigh_on, dtype):
    a, b = _problem(dtype=dtype)
    sampler = NormSampler(a)
    hybrid = HybridSolver(sampler, device="cpu", eigh_on=eigh_on)
    for seed in range(3):
        x_ref, _, ck_ref = sampled_solve_with_check(sampler, b, 4, 2000, np.random.default_rng(seed), fused=False)
        x, ck = hybrid.solve(b, 4, 2000, np.random.default_rng(seed))
        assert hybrid.route == "hybrid"
        np.testing.assert_allclose(x, x_ref, rtol=1e-6, atol=1e-9)
        _same_check(ck, ck_ref)


def test_consumes_the_random_numbers_of_the_cpu_version():
    a, b = _problem()
    sampler = NormSampler(a)
    ra, rb = np.random.default_rng(11), np.random.default_rng(11)
    sampled_solve_with_check(sampler, b, 4, 2000, ra, fused=False)
    HybridSolver(sampler, device="cpu").solve(b, 4, 2000, rb)
    assert ra.random() == rb.random()


def test_reused_buffers_do_not_leak_between_calls():
    a, b = _problem()
    sampler = NormSampler(a)
    hybrid = HybridSolver(sampler, device="cpu")
    for seed, rows in ((1, 1500), (2, 4000), (3, 900)):
        x_ref, _, ck_ref = sampled_solve_with_check(sampler, b, 4, rows, np.random.default_rng(seed), fused=False)
        x, ck = hybrid.solve(b, 4, rows, np.random.default_rng(seed))
        np.testing.assert_allclose(x, x_ref, rtol=1e-6, atol=1e-9)
        _same_check(ck, ck_ref)


def test_ridge_and_a_wider_rank_than_the_data_has():
    a, b = _problem(rank=3)
    sampler = NormSampler(a)
    for ridge, k in ((0.5, 3), (0.0, 8)):
        x_ref, _, ck_ref = sampled_solve_with_check(sampler, b, k, 3000, np.random.default_rng(4), ridge=ridge, fused=False)
        x, ck = HybridSolver(sampler, device="cpu").solve(b, k, 3000, np.random.default_rng(4), ridge=ridge)
        np.testing.assert_allclose(x, x_ref, rtol=1e-5, atol=1e-8)
        _same_check(ck, ck_ref, rel=1e-5)


def test_solve_and_validation_rows_of_other_sizes_than_the_sketch():
    a, b = _problem()
    sampler = NormSampler(a)
    x_ref, _, ck_ref = sampled_solve_with_check(sampler, b, 4, 2001, np.random.default_rng(9), solve_rows=1503,
                                                val_rows=777, fused=False)
    x, ck = HybridSolver(sampler, device="cpu").solve(b, 4, 2001, np.random.default_rng(9), solve_rows=1503, val_rows=777)
    np.testing.assert_allclose(x, x_ref, rtol=1e-6, atol=1e-9)
    _same_check(ck, ck_ref)
    assert ck.val_draws == 777


def test_block_sampling_gives_the_same_answer():
    a, b = _problem()
    sampler = NormSampler(a, block_rows=8)
    assert sampler.effective_block_rows(4000) > 1
    x_ref, _, ck_ref = sampled_solve_with_check(sampler, b, 4, 4000, np.random.default_rng(2), fused=False)
    hybrid = HybridSolver(sampler, device="cpu")
    x, ck = hybrid.solve(b, 4, 4000, np.random.default_rng(2))
    assert hybrid.route == "hybrid"
    np.testing.assert_allclose(x, x_ref, rtol=1e-6, atol=1e-9)
    _same_check(ck, ck_ref)


def test_float32_arithmetic_is_close_not_identical():
    a, b = _problem()
    sampler = NormSampler(a)
    x_ref, _, ck_ref = sampled_solve_with_check(sampler, b, 4, 3000, np.random.default_rng(6), fused=False)
    hybrid = HybridSolver(sampler, device="cpu", precision="float32")
    x, ck = hybrid.solve(b, 4, 3000, np.random.default_rng(6))
    np.testing.assert_allclose(x, x_ref, rtol=1e-3, atol=1e-5)
    assert ck.spread == pytest.approx(ck_ref.spread, rel=0.05, abs=1e-6)


def test_falls_back_to_the_cpu_version_with_the_same_draws():
    a, b = _problem(m=5000)
    sampler = NormSampler(a)
    hybrid = HybridSolver(sampler, device="cpu")
    x_ref, _, ck_ref = sampled_solve_with_check(sampler, b, 4, 60, np.random.default_rng(8), fused=False)
    ra = np.random.default_rng(8)
    x, ck = hybrid.solve(b, 4, 60, ra)
    assert hybrid.route == "cpu-fallback"
    np.testing.assert_array_equal(x, x_ref)
    _same_check(ck, ck_ref, rel=0.0)
    rb = np.random.default_rng(8)
    sampled_solve_with_check(sampler, b, 4, 60, rb, fused=False)
    assert ra.random() == rb.random()


def test_the_iterative_route_is_the_cpu_versions():
    a, b = _problem(m=6000, n=400, rank=3)
    assert choose_method(3000, 400, 2) == "iterative"
    sampler = NormSampler(a)
    hybrid = HybridSolver(sampler, device="cpu")
    x_ref, _, _ = sampled_solve_with_check(sampler, b, 2, 3000, np.random.default_rng(1))
    x, _ = hybrid.solve(b, 2, 3000, np.random.default_rng(1))
    assert hybrid.route == "cpu-fallback"
    np.testing.assert_array_equal(x, x_ref)


def test_profile_reports_every_stage():
    a, b = _problem()
    hybrid = HybridSolver(NormSampler(a), device="cpu")
    hybrid.solve(b, 4, 2000, np.random.default_rng(0), profile=True)
    assert set(hybrid.stages) == set(STAGES)
    assert all(v >= 0.0 for v in hybrid.stages.values())
    assert sum(hybrid.stages.values()) > 0.0
    hybrid.solve(b, 4, 2000, np.random.default_rng(0))
    assert all(v == 0.0 for v in hybrid.stages.values())


def test_bad_arguments():
    a, b = _problem(m=2000)
    sampler = NormSampler(a)
    with pytest.raises(ValueError):
        HybridSolver(sampler, device="cpu", eigh_on="gpu")
    with pytest.raises(ValueError):
        HybridSolver(sampler, device="cpu", precision="float16")
    hybrid = HybridSolver(sampler, device="cpu")
    with pytest.raises(ValueError):
        hybrid.solve(b, 0, 500, np.random.default_rng(0))
    with pytest.raises(ValueError):
        hybrid.solve(b, 2, 500, np.random.default_rng(0), shrink=4, splits=5)
