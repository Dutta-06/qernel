from qernel import Hardware, NormSampler, solve
from qernel.solvers import relative_residual, truncated_solve_gram
from qernel.synthetic import low_rank_problem

HW = Hardware(gflops=50.0, gbs=10.0)


def test_sampling_matches_exact_truncated_solution_on_easy_problem():
    a, b, _ = low_rank_problem(400_000, 48, 4, noise=0.05, seed=10)
    sampler = NormSampler(a)
    x, rep = solve(a, b, 4, sampler=sampler, eps=0.15, seed=0, hardware=HW)
    assert rep.path == "sampling" and rep.trusted
    exact = relative_residual(a, b, truncated_solve_gram(a, b, 4))
    got = relative_residual(a, b, x)
    assert got < exact * 1.15
    assert abs(rep.est_rel_residual - got) < 0.1 * got + 0.01
    assert rep.entries_read < 0.05 * a.size


def test_small_problem_uses_dense_baseline():
    a, b, _ = low_rank_problem(2_000, 16, 3, seed=11)
    _, rep = solve(a, b, 3, hardware=HW)
    assert rep.path in {"gram", "randomized"}


def test_flat_spectrum_is_not_trusted_and_falls_back():
    a, b, _ = low_rank_problem(200_000, 128, 64, noise=0.05, balanced=True, seed=12)
    sampler = NormSampler(a)
    x, rep = solve(a, b, 8, sampler=sampler, eps=0.2, seed=0, hardware=HW, min_speedup=0.0)
    assert rep.path in {"gram", "randomized"}
    assert rep.trusted is False and rep.spread > 0.01
    assert relative_residual(a, b, x) < 1.05 * relative_residual(a, b, truncated_solve_gram(a, b, 8))


def test_target_unrelated_to_features_is_trusted_because_the_answers_agree():
    a, b, _ = low_rank_problem(200_000, 64, 1, noise=8.0, seed=12)
    _, rep = solve(a, b, 8, sampler=NormSampler(a), eps=0.5, seed=0, hardware=HW, min_speedup=0.0)
    assert rep.path == "sampling" and rep.trusted


def test_forced_policies_run_and_agree():
    a, b, _ = low_rank_problem(60_000, 24, 3, noise=0.05, seed=13)
    ref = relative_residual(a, b, truncated_solve_gram(a, b, 3))
    for pol in ("gram", "randomized", "sampling"):
        x, rep = solve(a, b, 3, policy=pol, eps=0.15, seed=1, hardware=HW)
        assert rep.path == pol
        assert relative_residual(a, b, x) < ref * 1.25
