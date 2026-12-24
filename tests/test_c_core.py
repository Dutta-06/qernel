from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "c" / "python"))
if not (Path(__file__).resolve().parents[1] / "c" / "build" / "libqernel.so").exists():
    pytest.skip("libqernel.so is not built (make -C c)", allow_module_level=True)

from c import qernel_c

from qernel import NormSampler
from qernel.quality import sampled_solve_with_check
from qernel.sampling import auto_block_rows, effective_block
from qernel.solvers import truncated_solve_gram


def _problem(m: int, n: int, dtype, seed: int = 0):
    rng = np.random.default_rng(seed)
    u = rng.standard_normal((m, 6))
    v = np.linalg.qr(rng.standard_normal((n, 6)))[0]
    a = ((u * np.array([14, 11, 8, 6, 4.5, 3])) @ v.T + 0.05 * rng.standard_normal((m, n))).astype(dtype)
    b = a.astype(np.float64) @ rng.standard_normal(n) / 20 + 0.4 * rng.standard_normal(m)
    return a, b


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("n", [12, 40, 300])
@pytest.mark.parametrize("ridge", [0.0, 1e3])
def test_exact_solve_matches_python(dtype, n, ridge):
    a, b = _problem(6000, n, dtype)
    k = 6
    xc = qernel_c.solve_exact(a, b, k, ridge)
    xp = truncated_solve_gram(a, b, k, ridge)
    assert np.allclose(xc, xp, rtol=2e-4 if dtype == np.float32 else 1e-8, atol=1e-6)


def test_row_stride_larger_than_width_is_read_correctly():
    a, b = _problem(5000, 20, np.float32)
    wide = np.zeros((5000, 27), dtype=np.float32)
    wide[:, :20] = a
    view = wide[:, :20]
    assert view.strides[0] == 27 * 4
    assert np.allclose(qernel_c.solve_exact(view, b, 5), qernel_c.solve_exact(a, b, 5), rtol=1e-5, atol=1e-8)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("n", [30, 300])
def test_sampled_answers_agree_in_quality(dtype, n):
    a, b = _problem(60000, n, dtype, seed=3)
    k, rows = 6, 4000
    xe = truncated_solve_gram(a, b, k)
    af = a.astype(np.float64)
    rho = float(np.sum((af @ xe - b) ** 2))

    def dist(x):
        return float(np.sum((af @ (x - xe)) ** 2)) / rho

    csamp, psamp = qernel_c.Sampler(a), NormSampler(a)
    dc, dp, sc, sp = [], [], [], []
    for seed in range(7):
        x, ck, _ = csamp.query(b, k, rows, seed)
        dc.append(dist(x))
        sc.append(ck.spread)
        x, _, ckp = sampled_solve_with_check(psamp, b, k, rows, np.random.default_rng(seed))
        dp.append(dist(x))
        sp.append(ckp.spread)
    assert np.median(dc) < 0.02 and np.median(dp) < 0.02
    assert 0.2 < np.median(dc) / np.median(dp) < 5.0, (np.median(dc), np.median(dp))
    assert 0.2 < np.median(sc) / np.median(sp) < 5.0, (np.median(sc), np.median(sp))
    assert 0.2 < np.median(sc) / np.median(dc) < 5.0


def test_fused_and_plain_c_paths_agree():
    a, b = _problem(20000, 24, np.float32, seed=5)
    s = qernel_c.Sampler(a)
    xf, ckf, _ = s.query(b, 5, 1600, 11, method="exact", fused=True, ridge=1e5, solve_rows=3200)
    xp, ckp, _ = s.query(b, 5, 1600, 11, method="exact", fused=False, ridge=1e5, solve_rows=3200)
    assert np.allclose(xf, xp, rtol=1e-6, atol=1e-9)
    assert ckf.spread == pytest.approx(ckp.spread, rel=1e-5)


def test_profile_reports_every_stage_of_the_fused_path():
    a, b = _problem(20000, 24, np.float32, seed=6)
    _, _, stages = qernel_c.Sampler(a).query(b, 5, 1600, 1, profile=True)
    assert stages is not None
    assert all(stages[name] > 0 for name in ("draw", "gram", "eigh", "project", "solve", "validate", "check"))
    assert stages["plain"] == 0


def test_bad_arguments_are_errors_not_crashes():
    a, b = _problem(2000, 10, np.float64)
    s = qernel_c.Sampler(a)
    with pytest.raises(RuntimeError):
        s.query(b, 0, 100, 1)
    with pytest.raises(RuntimeError):
        s.query(b, 3, 100, 1, shrink=17)


def test_block_size_rules_match_python(tmp_path):
    for br in (1, 2, 3, 64, 585, 1000):
        for count in (1, 64, 100, 2000, 100000):
            for md in (0, 1, 8, 64):
                assert qernel_c.effective_block(br, count, md) == effective_block(br, count, 64 if md == 0 else md), (br, count, md)
    for n, dtype in ((28, np.float32), (90, np.float32), (28, np.float64), (1000, np.float64), (20000, np.float64)):
        mm = np.memmap(tmp_path / f"m{n}_{np.dtype(dtype).itemsize}", dtype=dtype, mode="w+", shape=(2, n))
        assert qernel_c.io_block_rows(mm) == auto_block_rows(mm), (n, dtype)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_block_draws_have_the_structure_of_the_python_sampler(dtype):
    a, _ = _problem(5003, 12, dtype, seed=2)
    br, count = 8, 4096
    idx, prob, starts = qernel_c.Sampler(a).sample_blocks(count, 3, block_rows=br)
    py = NormSampler(a, block_rows=br).sample_rows(count, np.random.default_rng(3))
    assert len(starts) - 1 == py.n_draws == count // br
    assert abs(len(idx) - len(py.indices)) <= count
    norms = (a.astype(np.float64) ** 2).sum(axis=1)
    bn = np.add.reduceat(norms, np.arange(0, len(norms), br))
    assert np.allclose(prob, bn[idx // br] / norms.sum(), rtol=1e-4 if dtype == np.float32 else 1e-10)
    lens, blocks = np.diff(starts), idx[starts[:-1]] // br
    assert np.all(np.diff(blocks) >= 0) and np.all(idx[starts[:-1]] % br == 0)
    assert np.all(lens[blocks < len(bn) - 1] == br) and np.all(lens[blocks == len(bn) - 1] == 3)
    for d in range(0, len(lens), 29):
        assert np.array_equal(idx[starts[d] : starts[d + 1]], np.arange(blocks[d] * br, blocks[d] * br + lens[d]))
    w2 = 1.0 / (py.n_draws * prob)
    assert np.isclose((w2 * norms[idx]).sum(), norms.sum(), rtol=1e-4 if dtype == np.float32 else 1e-9)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_blocked_c_queries_agree_with_blocked_python_queries(dtype):
    a, b = _problem(60000, 30, dtype, seed=4)
    k, rows = 6, 4000
    xe = truncated_solve_gram(a, b, k)
    af = a.astype(np.float64)
    rho = float(np.sum((af @ xe - b) ** 2))

    def dist(x):
        return float(np.sum((af @ (x - xe)) ** 2)) / rho

    csamp, psamp = qernel_c.Sampler(a), NormSampler(a, block_rows=64)
    dc, dp, sc, sp, vc, vp = [], [], [], [], [], []
    for seed in range(7):
        x, ck, _ = csamp.query(b, k, rows, seed, block_rows=64)
        dc.append(dist(x)), sc.append(ck.spread), vc.append(ck.val_draws)
        x, _, ckp = sampled_solve_with_check(psamp, b, k, rows, np.random.default_rng(seed))
        dp.append(dist(x)), sp.append(ckp.spread), vp.append(ckp.val_draws)
    assert np.median(dc) < 0.03 and np.median(dp) < 0.03
    assert 0.2 < np.median(dc) / np.median(dp) < 5.0, (np.median(dc), np.median(dp))
    assert 0.2 < np.median(sc) / np.median(sp) < 5.0, (np.median(sc), np.median(sp))
    assert 0.2 < np.median(sc) / np.median(dc) < 5.0
    assert np.all(np.abs(np.array(vc) - np.array(vp)) <= 0.1 * np.array(vp)) and max(vc) < rows // 8


def test_auto_blocks_only_for_memory_mapped_matrices(tmp_path):
    a, b = _problem(20000, 16, np.float32, seed=7)
    assert qernel_c.Sampler(a).block_size("auto") == 1
    mm = np.memmap(tmp_path / "a.f32", dtype=np.float32, mode="w+", shape=a.shape)
    mm[:] = a
    mm.flush()
    s = qernel_c.Sampler(mm)
    assert s.block_size("auto") == qernel_c.io_block_rows(mm) == 1024
    xm, ckm, _ = s.query(b, 5, 3000, 9, block_rows="auto")
    xr, ckr, _ = qernel_c.Sampler(a).query(b, 5, 3000, 9, block_rows=1024)
    assert np.array_equal(xm, xr) and ckm.spread == ckr.spread
    xa, _, _ = qernel_c.Sampler(a).query(b, 5, 3000, 9, block_rows="auto")
    xp, _, _ = qernel_c.Sampler(a).query(b, 5, 3000, 9)
    assert np.array_equal(xa, xp)


def test_block_arguments_are_errors_not_crashes():
    a, b = _problem(2000, 10, np.float64)
    s = qernel_c.Sampler(a)
    with pytest.raises(RuntimeError):
        s.sample_blocks(0, 1)
    x, ck, _ = s.query(b, 3, 400, 1, block_rows=10**12)
    assert np.all(np.isfinite(x)) and ck.val_draws >= 4
