import numpy as np
import pytest

from qernel import NormSampler, solve
from qernel.solvers import relative_residual, truncated_solve_gram
from qernel.synthetic import low_rank_problem


def _matrix(m=1003, n=6, seed=0):
    rng = np.random.default_rng(seed)
    return rng.standard_normal((m, n)) * rng.uniform(0.2, 3.0, size=(m, 1))


def test_block_norms_form_a_distribution():
    s = NormSampler(_matrix(), block_rows=16, min_draws=1)
    assert s.n_blocks() == 63
    norms, cdf = s._table(16)
    assert norms.sum() == pytest.approx(s.fro_sq)
    assert cdf[-1] == pytest.approx(s.fro_sq)


def test_sample_is_whole_blocks_and_in_range():
    a = _matrix()
    s = NormSampler(a, block_rows=16, min_draws=1)
    smp = s.sample_rows(160, np.random.default_rng(1))
    assert smp.draws == 10 and len(smp.indices) == 160 and len(smp.probs) == len(smp.indices)
    assert smp.indices.min() >= 0 and smp.indices.max() < a.shape[0]
    assert np.all(np.diff(smp.indices) >= -15)


def test_last_short_block_can_be_drawn():
    a = _matrix()
    s = NormSampler(a, block_rows=16, min_draws=1)
    seen_last = False
    for seed in range(200):
        smp = s.sample_rows(160, np.random.default_rng(seed))
        seen_last |= smp.indices.max() == a.shape[0] - 1
    assert seen_last


def test_block_sketch_gram_is_unbiased():
    a = _matrix()
    s = NormSampler(a, block_rows=16, min_draws=1)
    rng = np.random.default_rng(2)
    acc, reps = np.zeros((a.shape[1],) * 2), 3000
    for _ in range(reps):
        smp = s.sample_rows(64, rng)
        sk = a[smp.indices] * smp.weights[:, None]
        acc += sk.T @ sk
    rel = np.linalg.norm(acc / reps - a.T @ a) / np.linalg.norm(a.T @ a)
    assert rel < 0.03


def test_gather_matches_fancy_indexing():
    a = _matrix().astype(np.float32)
    s = NormSampler(a, block_rows=16, min_draws=1)
    idx = s.sample_rows(200, np.random.default_rng(3)).indices
    assert np.array_equal(s.gather(idx), a[idx].astype(np.float64))
    scattered = np.array([5, 900, 17, 3])
    assert np.array_equal(s.gather(scattered), a[scattered].astype(np.float64))


def test_uniform_rows_are_blocks_and_sorted():
    s = NormSampler(_matrix(), block_rows=16, min_draws=1)
    idx = s.uniform_rows(100, np.random.default_rng(4))
    assert len(idx) >= 100 and np.all(np.diff(idx) >= -15)
    assert len(NormSampler(_matrix()).uniform_rows(100, np.random.default_rng(4))) == 100


def test_block_rows_must_be_positive():
    with pytest.raises(ValueError):
        NormSampler(_matrix(), block_rows=0)


def test_solve_with_block_sampler_close_to_exact_on_shuffled_rows():
    a, b, _ = low_rank_problem(60_000, 24, 6, decay=1.0, noise=0.05, seed=0)
    exact = relative_residual(a, b, truncated_solve_gram(a, b, 6))
    sampler = NormSampler(a, block_rows=32, min_draws=1)
    x, rep = solve(a, b, 6, sampler=sampler, eps=0.1, seed=0, policy="sampling")
    assert rep.path == "sampling" and rep.trusted
    assert relative_residual(a, b, x) < 1.05 * exact


def test_memmap_block_sampler(tmp_path):
    a, b, _ = low_rank_problem(40_000, 16, 4, decay=1.0, noise=0.05, seed=1)
    mm = np.memmap(tmp_path / "a.dat", dtype=a.dtype, mode="w+", shape=a.shape)
    mm[:] = a
    mm.flush()
    ro = np.memmap(tmp_path / "a.dat", dtype=a.dtype, mode="r", shape=a.shape)
    x, rep = solve(ro, b, 4, sampler=NormSampler(ro, block_rows=64, min_draws=1), eps=0.1, seed=0, policy="sampling")
    assert rep.path == "sampling"
    assert relative_residual(a, b, x) < 1.05 * relative_residual(a, b, truncated_solve_gram(a, b, 4))


def test_block_size_shrinks_so_a_query_keeps_enough_draws():
    s = NormSampler(_matrix(m=20_000), block_rows=256, min_draws=64)
    assert s.effective_block_rows(100_000) == 256
    assert s.effective_block_rows(2_000) == 16
    assert s.effective_block_rows(10) == 1
    smp = s.sample_rows(2_000, np.random.default_rng(0))
    assert smp.n_draws >= 64


def test_auto_block_rows_follows_storage(tmp_path):
    a = _matrix(m=5_000, n=32).astype(np.float32)
    assert NormSampler(a, block_rows="auto").block_rows == 1
    mm = np.memmap(tmp_path / "a.dat", dtype=np.float32, mode="w+", shape=a.shape)
    mm[:] = a
    mm.flush()
    ro = np.memmap(tmp_path / "a.dat", dtype=np.float32, mode="r", shape=a.shape)
    assert NormSampler(ro, block_rows="auto").block_rows == (64 << 10) // 128


def test_block_held_out_se_is_honest_about_ordered_data():
    rng = np.random.default_rng(0)
    m, n = 20_000, 12
    dirs = np.linalg.qr(rng.standard_normal((n, 4)))[0].T
    which = np.sort(rng.integers(0, 4, size=m))
    a = rng.standard_normal((m, 1)) * 3 * dirs[which] + 0.1 * rng.standard_normal((m, n))
    perm = rng.permutation(m)
    v = dirs[:1].T
    from qernel.lowrank import held_out_estimate

    se_ord = held_out_estimate(NormSampler(a, block_rows=256, min_draws=1), v, 2560, np.random.default_rng(1))[1]
    se_shuf = held_out_estimate(NormSampler(a[perm], block_rows=256, min_draws=1), v, 2560, np.random.default_rng(1))[1]
    assert se_ord > 3 * se_shuf


def test_trusted_needs_a_small_standard_error():
    from qernel.lowrank import LowRankSketch

    base = dict(v=np.eye(3)[:, :1], sigma=np.array([1.0]), fro_sq=1.0, rows_read=10, held_out_energy=0.99)
    assert LowRankSketch(**base, held_out_se=0.001).trusted(0.02)
    assert not LowRankSketch(**base, held_out_se=0.02).trusted(0.02)
    assert not LowRankSketch(**{**base, "held_out_energy": None}).trusted(0.02)


def test_storage_term_raises_exact_cost_and_charges_reads():
    from qernel.cost_model import Hardware, estimate
    from qernel.storage import Storage

    hw = Hardware(gflops=100.0, gbs=10.0)
    cold = Storage(seq_gbs=2.0, read_s=100e-6)
    warm_est = estimate(10_000_000, 28, 5, 2000, 2000, hw, itemsize=4)
    cold_est = estimate(10_000_000, 28, 5, 2000, 2000, hw, itemsize=4, storage=cold, block_rows=1)
    pass_s = 10_000_000 * 28 * 4 / 2e9
    assert cold_est.gram == pytest.approx(warm_est.gram + pass_s)
    assert cold_est.sampling_build == pytest.approx(warm_est.sampling_build + pass_s)
    reads = 6000
    assert cold_est.sampling == pytest.approx(warm_est.sampling + reads * 100e-6)
    blocked = estimate(10_000_000, 28, 5, 2000, 2000, hw, itemsize=4, storage=cold, block_rows=16)
    assert blocked.sampling < cold_est.sampling


def test_solve_on_memmap_uses_blocks_and_reports_them(tmp_path):
    a, b, _ = low_rank_problem(60_000, 16, 4, decay=1.0, noise=0.05, seed=2)
    a = a.astype(np.float32)
    mm = np.memmap(tmp_path / "a.dat", dtype=np.float32, mode="w+", shape=a.shape)
    mm[:] = a
    mm.flush()
    ro = np.memmap(tmp_path / "a.dat", dtype=np.float32, mode="r", shape=a.shape)
    x, rep = solve(ro, b, 4, eps=0.1, seed=0, policy="sampling")
    assert rep.path == "sampling" and rep.block_rows is not None and rep.block_rows > 1
    assert rep.spread_se is not None
    _, rep_ram = solve(a, b, 4, eps=0.1, seed=0, policy="sampling")
    assert rep_ram.block_rows == 1


def test_calibrate_storage_runs_on_a_memmap(tmp_path):
    from qernel import calibrate_storage

    a = np.random.default_rng(0).standard_normal((50_000, 16)).astype(np.float32)
    mm = np.memmap(tmp_path / "a.dat", dtype=np.float32, mode="w+", shape=a.shape)
    mm[:] = a
    mm.flush()
    del mm
    ro = np.memmap(tmp_path / "a.dat", dtype=np.float32, mode="r", shape=a.shape)
    st = calibrate_storage(ro, seq_mb=1, reads=200)
    assert st.seq_gbs > 0 and 0 < st.read_s < 1.0
    with pytest.raises(ValueError):
        calibrate_storage(a)
