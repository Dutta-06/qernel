"""Exact and randomized top-k subspaces, the rule that picks between them, and the check at wide n."""

import numpy as np
import pytest

from qernel import NormSampler, solve
from qernel.cost_model import Hardware, estimate, subspace_seconds
from qernel.quality import sampled_solve_with_check
from qernel.solvers import gram_and_atb, truncated_solve_gram
from qernel.subspace import (
    choose_method,
    exact_top_subspace,
    randomized_top_subspace,
    top_subspace,
)
from qernel.synthetic import low_rank_problem


def _sketch(r, n, rank=8, gap=True, seed=0):
    rng = np.random.default_rng(seed)
    sv = np.r_[np.full(rank, 10.0), np.full(32, 0.5)] if gap else 10.0 * 0.9 ** np.arange(40)
    u, w = rng.standard_normal((r, len(sv))), rng.standard_normal((len(sv), n))
    return (u * sv) @ w / np.sqrt(n) + 0.01 * rng.standard_normal((r, n))


def _sin_theta(v1, v2):
    q1, _ = np.linalg.qr(v1)
    q2, _ = np.linalg.qr(v2)
    sv = np.linalg.svd(q1.T @ q2, compute_uv=False)
    return float(np.sqrt(max(0.0, 1.0 - sv.min() ** 2)))


def test_both_exact_routes_agree_with_an_svd():
    for r, n in [(600, 100), (100, 600)]:  # eigh of the n x n Gram, and of the r x r Gram
        s = _sketch(r, n)
        v, sig = exact_top_subspace(s, 6)
        _, sig_ref, vt = np.linalg.svd(s, full_matrices=False)
        assert v.shape == (n, 6)
        assert np.allclose(sig, sig_ref[:6], rtol=1e-8)
        assert _sin_theta(v, vt[:6].T) < 1e-6
        assert np.allclose(v.T @ v, np.eye(6), atol=1e-8)


def test_exact_route_survives_a_rank_deficient_wide_sketch():
    s = _sketch(50, 300, rank=3, gap=True)
    s[:, :] = (s[:, :1] @ np.ones((1, 300))) + 0.0  # rank one: fewer nonzero singular values than k
    v, sig = exact_top_subspace(s, 5)
    assert np.all(np.isfinite(v)) and np.all(np.isfinite(sig))
    assert v.shape == (300, 5)
    # Dividing by the ~1e-6 singular values of the r x r Gram route would give columns that are not
    # orthonormal (off by 1.0); the SVD fallback keeps them so (1e-14).
    assert np.allclose(v.T @ v, np.eye(5), atol=1e-8)


def test_randomized_route_matches_the_exact_one_on_a_gapped_sketch():
    s = _sketch(1600, 400)
    v_ex, sig_ex = exact_top_subspace(s, 8)
    v_rd, sig_rd = randomized_top_subspace(s, 8, np.random.default_rng(1))
    assert _sin_theta(v_ex, v_rd) < 1e-4
    assert np.allclose(sig_rd, sig_ex, rtol=1e-4)
    assert np.allclose(v_rd.T @ v_rd, np.eye(8), atol=1e-8)


def test_randomized_route_stays_close_when_there_is_no_gap():
    s = _sketch(1600, 400, gap=False)
    v_ex, _ = exact_top_subspace(s, 8)
    v_rd, _ = randomized_top_subspace(s, 8, np.random.default_rng(2))
    assert _sin_theta(v_ex, v_rd) < 0.05  # measured 3e-4 to 3e-3 on such spectra; the bound is loose on purpose


def test_randomized_route_is_reproducible_from_the_rng():
    s = _sketch(500, 300)
    a = randomized_top_subspace(s, 5, np.random.default_rng(7))
    b = randomized_top_subspace(s, 5, np.random.default_rng(7))
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])


def test_choose_method_keeps_the_problems_the_gate_was_evaluated_on_exact():
    # (n, k, rows) of the five evaluated problems at their real operating points
    for n, k, rows in [(28, 5, 800), (28, 20, 6400), (77, 20, 6400), (90, 5, 800), (90, 20, 12800), (128, 8, 3200), (128, 8, 800)]:
        assert choose_method(rows, n, k) == "exact", (n, k, rows)


def test_choose_method_goes_randomized_at_wide_n_and_grows_with_rank():
    assert choose_method(3200, 1024, 8) == "iterative"
    assert choose_method(800, 1024, 8) == "iterative"
    assert choose_method(3200, 2048, 20) == "iterative"
    # the switch point moves up with k and with the number of rows
    first = lambda r, k: next(n for n in range(16, 4097) if choose_method(r, n, k) == "iterative")
    assert first(3200, 8) < first(3200, 20) < first(3200, 50)
    assert first(800, 8) < first(3200, 8) < first(12800, 8)
    # nothing to save when the sketch is barely larger than the test matrix
    assert choose_method(15, 1024, 8) == "exact"


def test_top_subspace_dispatches_and_refuses_unknown_methods():
    s = _sketch(300, 80)
    v, _ = top_subspace(s, 4)  # auto: exact at this size, no rng needed
    assert np.array_equal(v, exact_top_subspace(s, 4)[0])
    v2, _ = top_subspace(s, 4, method="iterative")  # rng defaults to a fixed seed
    assert v2.shape == (80, 4)
    with pytest.raises(ValueError):
        top_subspace(s, 4, method="svd")


def test_check_uses_the_same_route_for_the_answer_and_every_share_and_reports_it():
    a, b, _ = low_rank_problem(20_000, 16, 3, noise=0.05, seed=4)
    _, _, ck = sampled_solve_with_check(NormSampler(a), b, 3, 400, np.random.default_rng(0))
    assert ck.method == "exact"
    _, _, ck = sampled_solve_with_check(NormSampler(a), b, 3, 400, np.random.default_rng(0), method="iterative")
    assert ck.method == "iterative"
    with pytest.raises(ValueError):
        sampled_solve_with_check(NormSampler(a), b, 3, 400, np.random.default_rng(0), method="fast")


def test_wide_check_picks_randomized_and_spread_still_tracks_the_true_distance():
    a, b, _ = low_rank_problem(40_000, 512, 4, decay=1.0, noise=0.05, seed=3, dtype=np.float32)
    sampler = NormSampler(a)
    g, _ = gram_and_atb(a, b)
    x_exact = truncated_solve_gram(a, b, 4)
    resid = np.asarray(a, np.float64) @ x_exact - b
    true = {"exact": [], "iterative": []}
    est = {"exact": [], "iterative": []}
    for method in true:
        for seed in range(6):
            x, _, ck = sampled_solve_with_check(sampler, b, 4, 1200, np.random.default_rng(seed), method=method)
            d = x - x_exact
            true[method].append(float(d @ g @ d / (resid @ resid)))
            est[method].append(ck.spread)
    _, _, auto = sampled_solve_with_check(sampler, b, 4, 1200, np.random.default_rng(0))
    assert auto.method == "iterative"
    for method in true:
        assert 0.3 < np.mean(est[method]) / np.mean(true[method]) < 3.0, method
    # the cheaper route does not change what the check says
    assert 0.6 < np.mean(est["iterative"]) / np.mean(est["exact"]) < 1.6
    assert 0.5 < np.mean(true["iterative"]) / np.mean(true["exact"]) < 2.0


def test_report_names_the_subspace_route():
    a, b, _ = low_rank_problem(20_000, 16, 3, noise=0.05, seed=4)
    _, rep = solve(a, b, 3, policy="sampling", seed=0)
    assert rep.subspace == "exact"
    a, b, _ = low_rank_problem(20_000, 600, 3, noise=0.05, seed=4, dtype=np.float32)
    _, rep = solve(a, b, 3, policy="sampling", seed=0)
    assert rep.subspace == "iterative"


def test_cost_model_charges_the_route_the_check_will_run():
    hw = Hardware(gflops=100.0, gbs=10.0)
    r, n, k = 3200, 1024, 8
    assert choose_method(r, n, k) == "iterative"
    cheap, dear = subspace_seconds(r, n, k, "iterative", hw), subspace_seconds(r, n, k, "exact", hw)
    assert 0 < cheap < dear / 5
    with_check = estimate(200_000, n, k, r, r, hw, check_splits=4).sampling
    without = estimate(200_000, n, k, r, r, hw, check_splits=0).sampling
    expected = 4 * subspace_seconds(r // 4, n, k, "iterative", hw)  # shares use the full sketch's route
    assert with_check - without == pytest.approx(expected, rel=1e-9)
    # a narrow problem keeps the exact route's price
    n2 = 64
    assert choose_method(r, n2, k) == "exact"
    delta = estimate(200_000, n2, k, r, r, hw, check_splits=4).sampling - estimate(200_000, n2, k, r, r, hw, check_splits=0).sampling
    assert delta == pytest.approx(4 * subspace_seconds(r // 4, n2, k, "exact", hw), rel=1e-9)
