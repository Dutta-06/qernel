from __future__ import annotations

import math
import time

import numpy as np
import pytest

from qernel import Hardware, NormSampler, calibrate, core, native
from qernel import cost_model as cm
from qernel.quality import sampled_solve_with_check
from qernel.sampling import weighted_draw
from qernel.storage import Storage

needs_core = pytest.mark.skipif(not core.available(), reason="the C core is unavailable")
needs_native = pytest.mark.skipif(not native.status()["available"], reason=f"native kernels unavailable: {native.status()['reason']}")

COEFS = (1.0e-3, 1.0e-7, 1.0e-9, 1.0e-10, 1.0e-7)
CURVE = ((1e5, 2.0e-8), (4e5, 4.0e-8), (1.6e6, 8.0e-8), (6.4e6, 1.2e-7))
HW_PLAIN = Hardware(gflops=100.0, gbs=10.0, sample_s32=50e-9, sample_s=60e-9)
HW = Hardware(gflops=100.0, gbs=10.0, sample_s32=50e-9, sample_s=60e-9, fused_coefs=COEFS, draw_curve=CURVE)
CORE_COEFS = (3.0e-4, 2.0e-8, 0.0, 3.0e-11, 2.0e-8, 1.0e-10, 2.0e-12)
CORE_CURVE = ((1e5, 2.0e-8), (4e5, 3.0e-8), (1.6e6, 5.0e-8), (6.4e6, 8.0e-8))
HW_CORE = Hardware(gflops=100.0, gbs=10.0, sample_s32=50e-9, sample_s=60e-9, fused_coefs=COEFS, draw_curve=CURVE,
                   core_coefs=CORE_COEFS, core_draw_curve=CORE_CURVE, core_sample_s32=9e-9, core_sample_s=11e-9)


@pytest.fixture(autouse=True)
def _restore_native_switch():
    before = native._enabled
    yield
    native.set_enabled(before)


@pytest.fixture
def native_on(monkeypatch):
    monkeypatch.setattr(native, "enabled", lambda: True)


@pytest.fixture
def core_on(monkeypatch):
    monkeypatch.setattr(core, "enabled", lambda: True)


def _kkt_gap(a, b, x, tol):
    grad = a.T @ (b - a @ x)
    assert (x >= 0).all()
    positive = x > 0
    return max(np.abs(grad[positive]).max(initial=0.0), grad[~positive].max(initial=0.0)) - tol


@pytest.mark.parametrize("seed", range(6))
def test_nnls_satisfies_the_optimality_conditions(seed):
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((40, 7))
    b = a @ rng.standard_normal(7) + 0.1 * rng.standard_normal(40)
    x = cm._nnls(a, b)
    assert (x == 0).any() or seed != 0
    assert _kkt_gap(a, b, x, 1e-8) <= 0


def _brute_force_nnls(a, b):
    n = a.shape[1]
    best, best_res = np.zeros(n), float(b @ b)
    for mask in range(1, 1 << n):
        cols = [j for j in range(n) if mask >> j & 1]
        z = np.linalg.lstsq(a[:, cols], b, rcond=None)[0]
        if (z < 0).any():
            continue
        res = float(np.sum((b - a[:, cols] @ z) ** 2))
        if res < best_res:
            best, best_res = np.zeros(n), res
            best[cols] = z
    return best


@pytest.mark.parametrize("seed", range(40))
def test_nnls_matches_a_brute_force_search(seed):
    rng = np.random.default_rng(100 + seed)
    base = rng.standard_normal((12, 3))
    a = np.column_stack([base, base @ rng.standard_normal((3, 3)) + 0.3 * rng.standard_normal((12, 3))])
    b = rng.standard_normal(12)
    x, ref = cm._nnls(a, b), _brute_force_nnls(a, b)
    assert np.sum((b - a @ x) ** 2) == pytest.approx(np.sum((b - a @ ref) ** 2), rel=1e-9, abs=1e-12)
    assert (x >= 0).all()


def test_nnls_recovers_a_nonnegative_truth_exactly():
    rng = np.random.default_rng(0)
    a = rng.random((30, 6))
    truth = np.array([0.0, 2.0, 0.0, 0.5, 3.0, 0.0])
    assert np.allclose(cm._nnls(a, a @ truth), truth, atol=1e-9)


def test_nnls_scaled_is_blind_to_the_scale_of_the_columns():
    rng = np.random.default_rng(1)
    a = rng.random((25, 5)) + 0.1
    b = a @ np.array([1.0, 0.0, 2.0, 0.3, 0.0]) + 0.01 * rng.standard_normal(25)
    plain = cm._nnls_scaled(a, b)
    scale = np.array([1e-9, 1.0, 1e8, 1e3, 1e-4])
    scaled = cm._nnls_scaled(a * scale, b)
    assert np.allclose(scaled * scale, plain, rtol=1e-6, atol=1e-9)
    assert np.allclose((a * scale) @ scaled, a @ plain, rtol=1e-6, atol=1e-9)
    assert np.all(cm._nnls_scaled(np.column_stack([a, np.zeros(25)]), b)[-1:] == 0)


def test_fused_features_values():
    f = cm.fused_features(r=4000, s=3000, v=512, n=64, k=10, splits=4)
    rows = 4000 + 3000 + 512
    assert f.tolist() == [1.0, rows, rows * 64, 3000 * 64 * 16, 5 * 64 * 64]


@pytest.mark.parametrize("k,kp", [(1, 8), (8, 8), (9, 16), (16, 16), (20, 24)])
def test_fused_features_pad_the_rank_to_groups_of_eight(k, kp):
    assert cm.fused_features(1000, 1000, 1000, 10, k, 4)[3] == 1000 * 10 * kp


@pytest.mark.parametrize("kernel", [True, False])
def test_weighted_draw_matches_a_searchsorted(kernel):
    native.set_enabled(kernel)
    rng = np.random.default_rng(0)
    norms = rng.random(5000)
    norms[::7] = 0.0
    cdf = np.cumsum(norms)
    fro = float(cdf[-1])
    u = np.sort(rng.random(2000)) * fro
    u[-1] = fro
    idx, p = weighted_draw(cdf, norms, u, fro)
    ref = np.minimum(np.searchsorted(cdf, u, side="right"), len(cdf) - 1)
    assert idx.dtype == np.int64 and np.array_equal(idx, ref)
    assert np.array_equal(p, norms[ref] / fro)
    assert (norms[idx[:-1]] > 0).all()


def test_the_sampler_uses_the_shared_draw():
    rng = np.random.default_rng(1)
    a = rng.standard_normal((3000, 6)).astype(np.float32)
    s = NormSampler(a)
    got = s.sample_rows(500, np.random.default_rng(2))
    u = np.sort(np.random.default_rng(2).random(500)) * s.fro_sq
    idx, p = weighted_draw(s._cdf, s.row_norms_sq, u, s.fro_sq)
    assert np.array_equal(got.indices, idx) and np.array_equal(got.probs, p)


def test_draw_seconds_interpolates_in_log_entries():
    for entries, t in CURVE:
        assert HW.draw_seconds(entries) == pytest.approx(t)
    mid = math.sqrt(1e5 * 4e5)
    assert HW.draw_seconds(mid) == pytest.approx(3.0e-8)
    assert HW.draw_seconds(10) == pytest.approx(2.0e-8) and HW.draw_seconds(1e9) == pytest.approx(1.2e-7)


def test_draw_extra_is_the_slowdown_past_the_probe_size():
    assert HW_PLAIN.draw_extra(1000, 1e7) == 0.0
    assert HW.draw_extra(0, 1e7) == 0.0
    assert HW.draw_extra(1000, 1e5) == 0.0 and HW.draw_extra(1000, 1e4) == 0.0
    assert HW.draw_extra(1000, 6.4e6) == pytest.approx(1000 * 1.0e-7)
    sizes = [2e5, 1e6, 3e6, 6.4e6]
    extras = [HW.draw_extra(1000, e) for e in sizes]
    assert extras == sorted(extras) and extras[0] > 0
    assert HW.draw_extra(1000, 6.4e6) == HW.draw_extra(1000, 1e9)


def _applies(**kw):
    args = dict(hw=HW, n=64, itemsize=4, method="exact", r=4000, check_splits=4, check_shrink=4)
    args.update(kw)
    return cm._fused_applies(**args)


def test_the_fused_model_applies_where_the_fused_query_runs(native_on):
    assert _applies() and _applies(itemsize=8)
    assert _applies(n=native.FUSED_MAX_N, r=4 * native.FUSED_MAX_N)


def test_the_fused_model_does_not_apply_elsewhere(native_on):
    assert not _applies(hw=HW_PLAIN)
    assert not _applies(itemsize=2)
    assert not _applies(n=native.FUSED_MAX_N + 1, r=10_000)
    assert not _applies(method="iterative")
    assert not _applies(r=4 * 64 - 4)
    assert not _applies(check_splits=0)


def test_the_fused_model_does_not_apply_without_the_kernels(monkeypatch):
    monkeypatch.setattr(native, "enabled", lambda: False)
    assert not _applies()


def test_estimate_prices_the_fused_query_with_the_fitted_model(native_on):
    m, n, k, r = 400_000, 64, 8, 4000
    est = cm.estimate(m, n, k, r, r, HW, itemsize=4, extra_rows=0)
    want = float(np.dot(COEFS, cm.fused_features(r, r, r, n, k, 4))) + HW.draw_extra(2 * r, m)
    assert est.sampling == pytest.approx(want)
    plain = cm.estimate(m, n, k, r, r, HW_PLAIN, itemsize=4).sampling
    assert plain != pytest.approx(est.sampling, rel=0.01)


def test_estimate_uses_the_plain_model_where_the_fused_one_does_not_apply(native_on):
    m, n, k, r = 400_000, 64, 8, 4000
    for kw in (dict(check_splits=0), dict(itemsize=2)):
        a = cm.estimate(m, n, k, r, r, HW, **kw).sampling
        b = cm.estimate(m, n, k, r, r, HW_PLAIN, **kw).sampling
        assert a == pytest.approx(b + HW.draw_extra(2 * r, m))
    wide = cm.estimate(m, 300, k, 4000, 4000, HW, itemsize=4).sampling
    assert wide == pytest.approx(cm.estimate(m, 300, k, 4000, 4000, HW_PLAIN, itemsize=4).sampling + HW.draw_extra(8000, m))


def test_the_fused_estimate_grows_with_every_size(native_on):
    base = dict(m=400_000, n=64, k=8, rows_sketch=4000, rows_solve=4000, hw=HW, itemsize=4)

    def cost(**kw):
        return cm.estimate(**{**base, **kw}).sampling

    assert cost(rows_sketch=8000, rows_solve=8000) > cost()
    assert cost(rows_solve=8000) > cost()
    assert cost(n=96) > cost() and cost(k=20) > cost()
    assert cost(extra_rows=2000) > cost()
    assert cost(check_splits=2) < cost()


def test_the_draw_term_makes_long_matrices_dearer_and_saturates(native_on):
    def cost(m):
        return cm.estimate(m, 64, 8, 4000, 4000, HW, itemsize=4).sampling

    assert cost(100_000) < cost(400_000) < cost(1_600_000) < cost(6_400_000)
    assert cost(10_500_000) == pytest.approx(cost(6_400_000))
    assert cost(100_000) == pytest.approx(cost(10_000))
    assert cost(6_400_000) - cost(100_000) == pytest.approx(HW.draw_extra(8000, 6_400_000))


def test_block_sampling_searches_a_shorter_cdf_with_fewer_draws(native_on):
    m, kw = 6_400_000, dict(itemsize=4)
    rows = cm.estimate(m, 64, 8, 4096, 4096, HW, block_rows=1, **kw).sampling
    blocks = cm.estimate(m, 64, 8, 4096, 4096, HW, block_rows=64, **kw).sampling
    assert blocks < rows
    assert rows - blocks == pytest.approx(HW.draw_extra(8192, m) - HW.draw_extra(128, m / 64))


def test_a_cold_matrix_still_pays_for_its_random_reads(native_on):
    storage = Storage(seq_gbs=1.0, read_s=1e-4)
    hot = cm.estimate(400_000, 64, 8, 4000, 4000, HW, itemsize=4).sampling
    cold = cm.estimate(400_000, 64, 8, 4000, 4000, HW, itemsize=4, storage=storage).sampling
    assert cold > hot


def test_core_features_are_the_fused_ones_and_the_gram_work_capped_and_not():
    f = cm.core_features(r=4000, s=3000, v=512, n=64, k=10, splits=4)
    rows = 4000 + 3000 + 512
    assert len(f) == cm._CORE_NCOEF == 7
    assert f[:5].tolist() == cm.fused_features(4000, 3000, 512, 64, 10, 4).tolist()
    assert f[5] == min(rows * 64 * 64, cm._CORE_MACS_CAP) and f[6] == rows * 64 * 64


def test_the_capped_gram_work_stops_growing_and_the_uncapped_does_not():
    small = cm.core_features(100, 100, 100, 16, 3, 4)
    assert small[5] == small[6] == 300 * 16 * 16
    big_a, big_b = cm.core_features(40_000, 40_000, 40_000, 128, 8, 4), cm.core_features(80_000, 80_000, 80_000, 128, 8, 4)
    assert big_a[5] == big_b[5] == cm._CORE_MACS_CAP and big_b[6] == 2 * big_a[6]


def _applies_core(**kw):
    args = {"hw": HW_CORE, "n": 64, "itemsize": 4, "method": "exact", "r": 4000, "check_splits": 4, "check_shrink": 4, "engine": "core"}
    args.update(kw)
    return cm._fused_applies(**args)


def test_the_core_model_applies_where_the_fused_query_runs(core_on):
    assert _applies_core() and _applies_core(itemsize=8)
    assert _applies_core(n=native.FUSED_MAX_N, r=4 * native.FUSED_MAX_N)


def test_the_core_model_does_not_apply_elsewhere(core_on):
    assert not _applies_core(hw=HW)
    assert not _applies_core(hw=Hardware(gflops=1.0, gbs=1.0, core_coefs=CORE_COEFS[:5]))
    assert not _applies_core(n=native.FUSED_MAX_N + 1, r=10_000)
    assert not _applies_core(itemsize=2) and not _applies_core(method="iterative")
    assert not _applies_core(r=4 * 64 - 4) and not _applies_core(check_splits=0)


def test_the_core_model_does_not_apply_without_the_core(monkeypatch):
    monkeypatch.setattr(core, "enabled", lambda: False)
    assert not _applies_core()
    monkeypatch.setattr(native, "enabled", lambda: True)
    assert _applies(hw=HW_CORE)


def test_estimate_prices_a_core_query_with_the_cores_coefficients_and_draw_curve(core_on, native_on):
    m, n, k, r = 400_000, 64, 8, 4000
    est = cm.estimate(m, n, k, r, r, HW_CORE, itemsize=4, extra_rows=0, engine="core")
    want = float(np.dot(CORE_COEFS, cm.core_features(r, r, r, n, k, 4))) + HW_CORE.draw_extra(2 * r, m, "core")
    assert est.sampling == pytest.approx(want)
    python = cm.estimate(m, n, k, r, r, HW_CORE, itemsize=4, extra_rows=0)
    assert python.sampling == pytest.approx(float(np.dot(COEFS, cm.fused_features(r, r, r, n, k, 4))) + HW_CORE.draw_extra(2 * r, m))
    assert est.sampling < python.sampling
    assert (est.gram, est.randomized, est.sampling_build) == (python.gram, python.randomized, python.sampling_build)


def test_the_core_fields_do_not_change_what_the_python_path_is_priced_at(native_on):
    for kw in ({}, {"itemsize": 8}, {"n": 300}, {"check_splits": 0}):
        args = {"m": 400_000, "n": 64, "k": 8, "rows_sketch": 4000, "rows_solve": 4000, "itemsize": 4} | kw
        assert cm.estimate(**args, hw=HW_CORE).sampling == cm.estimate(**args, hw=HW).sampling


def test_a_core_query_without_core_numbers_is_priced_with_the_python_paths(core_on, native_on):
    for kw in ({}, {"n": 300}, {"check_splits": 0}):
        args = {"m": 400_000, "n": 64, "k": 8, "rows_sketch": 4000, "rows_solve": 4000, "itemsize": 4} | kw
        assert cm.estimate(**args, hw=HW, engine="core").sampling == cm.estimate(**args, hw=HW).sampling


def test_the_core_has_its_own_plain_cost_and_draw_curve(core_on, native_on):
    m, r = 400_000, 4000
    plain_core = cm.estimate(m, 300, 8, r, r, HW_CORE, itemsize=4, engine="core").sampling
    plain_python = cm.estimate(m, 300, 8, r, r, HW_CORE, itemsize=4).sampling
    per_element = (2 * r + r) * 300
    want = per_element * (50e-9 - 9e-9) + HW_CORE.draw_extra(2 * r, m) - HW_CORE.draw_extra(2 * r, m, "core")
    assert plain_python - plain_core == pytest.approx(want)
    assert HW_CORE.sample_cost(4, "core") == 9e-9 and HW_CORE.sample_cost(8, "core") == 11e-9
    assert HW_CORE.sample_cost(4) == 50e-9 and HW.sample_cost(4, "core") == 50e-9
    assert HW_CORE.draw_extra(1000, 6.4e6, "core") == pytest.approx(1000 * (8.0e-8 - 2.0e-8))
    assert HW_CORE.draw_extra(1000, 6.4e6) == pytest.approx(1000 * (1.2e-7 - 2.0e-8))
    assert HW.draw_extra(1000, 6.4e6, "core") == HW.draw_extra(1000, 6.4e6)


def test_the_core_estimate_grows_with_every_size(core_on, native_on):
    base = {"m": 400_000, "n": 64, "k": 8, "rows_sketch": 4000, "rows_solve": 4000, "hw": HW_CORE, "itemsize": 4, "engine": "core"}

    def cost(**kw):
        return cm.estimate(**{**base, **kw}).sampling

    assert cost(rows_sketch=8000, rows_solve=8000) > cost() and cost(rows_solve=8000) > cost()
    assert cost(n=96) > cost() and cost(k=20) > cost() and cost(extra_rows=2000) > cost()
    assert cost(check_splits=2) < cost()


def test_fit_probes_recovers_coefficients_and_refuses_a_bad_fit():
    rng = np.random.default_rng(3)
    true = np.array([3e-4, 2e-8, 0.0, 3e-11, 2e-8, 1e-10, 2e-12])
    feats = [cm.core_features(r, r, max(512, r), n, k, 4) for n, k, r in cm._CORE_PROBES]
    secs = [float(np.dot(true, f)) * (1 + 0.02 * rng.standard_normal()) for f in feats]
    fit = cm._fit_probes(feats, secs)
    assert len(fit) == 7 and all(c >= 0 for c in fit)
    assert all(0.9 < float(np.dot(fit, f)) / t < 1.1 for f, t in zip(feats, secs, strict=True))
    bad = list(secs)
    bad[3] *= 40
    assert cm._fit_probes(feats, bad) == ()


def test_the_core_probes_cover_the_fused_probes_and_the_threaded_regime():
    assert set(cm._FUSED_PROBES) <= set(cm._CORE_PROBES) and len(cm._CORE_PROBES) == len(set(cm._CORE_PROBES))
    assert all(n <= native.FUSED_MAX_N for n, _, _ in cm._CORE_PROBES)
    big = [cm.core_features(r, r, max(512, r), n, k, 4)[6] for n, k, r in cm._CORE_PROBES]
    assert max(big) > 10 * cm._CORE_MACS_CAP


def test_without_the_core_the_core_calibration_is_empty(monkeypatch):
    monkeypatch.setattr(core, "enabled", lambda: False)
    assert cm._calibrate_core_fused() == () and cm._calibrate_core_draws() == () and cm._calibrate_core_plain() == (0.0, 0.0)


@pytest.fixture(scope="module")
def calibration():
    from qernel import quality

    flags, real, before = [], quality.sampled_solve_with_check, native._enabled

    def spy(*args, **kw):
        flags.append(kw.get("fused"))
        return real(*args, **kw)

    quality.sampled_solve_with_check = spy
    native.set_enabled(True)
    try:
        return calibrate(), flags
    finally:
        quality.sampled_solve_with_check = real
        native.set_enabled(before)


@pytest.fixture(scope="module")
def measured(calibration):
    return calibration[0]


@needs_native
def test_calibrate_times_the_plain_steps_for_the_plain_model_and_the_fused_ones_for_the_fused_model(calibration):
    flags = calibration[1]
    assert flags.count(False) == 2 * (1 + 4)
    assert flags.count(True) == len(cm._FUSED_PROBES) * cm._PROBE_REPS


@needs_native
def test_calibrate_fits_the_fused_model(measured):
    c = np.array(measured.fused_coefs)
    assert c.shape == (5,) and np.isfinite(c).all() and (c >= 0).all() and c.any()


@needs_core
def test_calibrate_fits_the_core_model(measured):
    c = np.array(measured.core_coefs)
    assert c.shape == (cm._CORE_NCOEF,) and np.isfinite(c).all() and (c >= 0).all() and c.any()
    assert [e for e, _ in measured.core_draw_curve] == list(cm._DRAW_SIZES)
    assert all(t > 0 for _, t in measured.core_draw_curve)
    assert measured.core_sample_s > 0 and measured.core_sample_s32 > 0


@needs_core
def test_the_core_query_is_priced_below_the_python_one_on_this_machine(measured):
    for n, k, r in ((28, 20, 32_000), (90, 8, 8000), (64, 5, 2000)):
        core_est = cm.estimate(400_000, n, k, r, r, measured, itemsize=4, extra_rows=max(0, 512 - r), engine="core").sampling
        python_est = cm.estimate(400_000, n, k, r, r, measured, itemsize=4, extra_rows=max(0, 512 - r)).sampling
        assert core_est * 1.2 < python_est


def test_calibrate_measures_a_draw_curve(measured):
    sizes = [e for e, _ in measured.draw_curve]
    times = [t for _, t in measured.draw_curve]
    assert sizes == sorted(sizes) and len(set(sizes)) == len(sizes) and sizes[0] == cm._PROBE_ROWS
    assert all(t > 0 and math.isfinite(t) for t in times)
    assert times[-1] > times[0]


def test_calibrate_without_the_kernels_has_no_fused_model():
    native.set_enabled(False)
    hw = calibrate()
    assert hw.fused_coefs == () and hw.sample_s32 > 0 and hw.draw_curve


def test_the_sampler_build_is_charged_per_row_for_its_running_sum():
    import dataclasses

    base = cm.estimate(1_000_000, 64, 8, 2000, 2000, HW, itemsize=4)
    more = cm.estimate(1_000_000, 64, 8, 2000, 2000, dataclasses.replace(HW, cdf_row_s=HW.cdf_row_s + 3e-9), itemsize=4)
    assert more.sampling_build - base.sampling_build == pytest.approx(3e-9 * 1_000_000)
    assert more.sampling == base.sampling and more.gram == base.gram
    assert Hardware(gflops=1.0, gbs=1.0).cdf_row_s == 6e-9


def test_the_running_sum_costs_more_rows_more_time():
    short = cm.estimate(100_000, 28, 8, 2000, 2000, HW, itemsize=4).sampling_build
    long = cm.estimate(10_000_000, 28, 8, 2000, 2000, HW, itemsize=4).sampling_build
    assert long > 50 * short


def test_calibrate_measures_the_cost_of_the_running_sum(measured):
    assert math.isfinite(measured.cdf_row_s) and measured.cdf_row_s >= 16.0 / (measured.gbs * 1e9) - 1e-15
    assert measured.cdf_row_s < 20e-9


@needs_native
def test_the_calibrated_model_is_in_the_right_range_for_a_real_query(measured):
    rng = np.random.default_rng(0)
    m, n, k, rows = 150_000, 48, 8, 3000
    a = (rng.standard_normal((m, 10), dtype=np.float32) @ rng.standard_normal((10, n), dtype=np.float32)
         + 0.3 * rng.standard_normal((m, n), dtype=np.float32))
    b = rng.standard_normal(m)
    sampler = NormSampler(a)
    sampled_solve_with_check(sampler, b, k, rows, np.random.default_rng(0))
    best = float("inf")
    for i in range(7):
        t0 = time.perf_counter()
        sampled_solve_with_check(sampler, b, k, rows, np.random.default_rng(1 + i))
        best = min(best, time.perf_counter() - t0)
    predicted = cm.estimate(m, n, k, rows, rows, measured, itemsize=4, extra_rows=0).sampling
    assert 1 / 3 < predicted / best < 3, (predicted, best)


def test_the_c_threading_threshold_is_mirrored_in_python():
    import re
    from pathlib import Path

    src = (Path(native.__file__).parent / "_native" / "qk.c").read_text()
    found = re.search(r"#define\s+PAR_MIN_NORM_ELEMS\s+\(\(int64_t\)\s*(\d+)\s*<<\s*(\d+)\)", src)
    assert found, "the #define changed shape: update this test and native.NORM_PAR_MIN_ELEMS"
    assert int(found.group(1)) << int(found.group(2)) == native.NORM_PAR_MIN_ELEMS


def test_norm_seconds_is_a_per_row_cost_plus_the_bytes_at_the_wide_row_rate():
    hw = Hardware(gflops=100.0, gbs=10.0, norm_gbs=40.0, norm_gbs32=20.0, norm_row_s=2e-9, norm_row_s32=5e-9)
    m, n = 4_000_000, 64
    assert hw.norm_seconds(m, n, 8) == pytest.approx(2e-9 * m + m * n * 8 / 40e9)
    assert hw.norm_seconds(m, n, 4) == pytest.approx(5e-9 * m + m * n * 4 / 20e9)


def test_norm_seconds_without_the_per_row_term_is_the_bytes_at_the_rate():
    hw = Hardware(gflops=100.0, gbs=10.0, norm_gbs32=25.0)
    assert hw.norm_seconds(1_000_000, 64, 4) == pytest.approx(1_000_000 * 64 * 4 / 25e9)
    assert Hardware(gflops=100.0, gbs=10.0).norm_seconds(1_000_000, 64, 8) == pytest.approx(1_000_000 * 64 * 8 / 10e9)


def test_the_serial_slowdown_applies_only_below_the_threshold_and_per_dtype():
    hw = Hardware(gflops=100.0, gbs=10.0, norm_gbs=40.0, norm_gbs32=20.0, norm_row_s=1e-9, norm_row_s32=1e-9,
                  norm_serial=3.0, norm_serial32=4.0)
    below, above = native.NORM_PAR_MIN_ELEMS - 64, native.NORM_PAR_MIN_ELEMS
    for itemsize, factor in ((8, 3.0), (4, 4.0)):
        threaded = hw.norm_seconds(above // 64, 64, itemsize)
        assert hw.norm_seconds(below // 64, 63 + 1, itemsize) == pytest.approx(
            factor * (1e-9 * (below // 64) + (below // 64) * 64 * itemsize / (40e9 if itemsize == 8 else 20e9)))
        assert threaded == pytest.approx(1e-9 * (above // 64) + (above // 64) * 64 * itemsize / (40e9 if itemsize == 8 else 20e9))


def test_the_threshold_is_exclusive_at_exactly_the_threshold_elements():
    hw = Hardware(gflops=100.0, gbs=10.0, norm_gbs=40.0, norm_serial=5.0)
    rows = native.NORM_PAR_MIN_ELEMS // 64
    assert hw.norm_seconds(rows, 64, 8) == pytest.approx(rows * 64 * 8 / 40e9)
    assert hw.norm_seconds(rows - 1, 64, 8) == pytest.approx(5.0 * (rows - 1) * 64 * 8 / 40e9)


def test_the_serial_slowdown_defaults_to_one():
    hw = Hardware(gflops=100.0, gbs=10.0)
    assert hw.norm_serial == 1.0 and hw.norm_serial32 == 1.0 and hw.norm_row_s == 0.0 and hw.norm_row_s32 == 0.0


def test_estimate_charges_the_build_through_norm_seconds():
    import dataclasses

    base = cm.estimate(1_000_000, 64, 8, 2000, 2000, HW, itemsize=4)
    more = cm.estimate(1_000_000, 64, 8, 2000, 2000, dataclasses.replace(HW, norm_row_s32=7e-9), itemsize=4)
    assert more.sampling_build - base.sampling_build == pytest.approx(7e-9 * 1_000_000)
    assert more.sampling == base.sampling and more.gram == base.gram and more.randomized == base.randomized
    f64 = cm.estimate(1_000_000, 64, 8, 2000, 2000, dataclasses.replace(HW, norm_row_s32=7e-9), itemsize=8)
    assert f64.sampling_build == cm.estimate(1_000_000, 64, 8, 2000, 2000, HW, itemsize=8).sampling_build


def test_a_small_matrix_pays_the_serial_slowdown_in_the_estimate():
    import dataclasses

    hw = dataclasses.replace(HW, norm_gbs32=30.0, norm_serial32=3.5)
    small = cm.estimate(50_000, 64, 8, 2000, 2000, hw, itemsize=4)
    plain = cm.estimate(50_000, 64, 8, 2000, 2000, dataclasses.replace(hw, norm_serial32=1.0), itemsize=4)
    norm = 50_000 * 64 * 4 / 30e9
    assert small.sampling_build - plain.sampling_build == pytest.approx(2.5 * norm)
    big = cm.estimate(500_000, 64, 8, 2000, 2000, hw, itemsize=4)
    assert big.sampling_build == cm.estimate(500_000, 64, 8, 2000, 2000, dataclasses.replace(hw, norm_serial32=1.0), itemsize=4).sampling_build


def test_norm_terms_recover_a_known_pair_from_the_two_timings():
    row_s, byte_s, nbytes = 3e-9, 1 / 35e9, 256 << 20
    m_narrow, m_wide = nbytes // (32 * 4), nbytes // (512 * 4)
    got_row, got_byte = cm._norm_terms(row_s * m_narrow + byte_s * nbytes, m_narrow, row_s * m_wide + byte_s * nbytes, m_wide, nbytes)
    assert got_row == pytest.approx(row_s, rel=1e-9) and got_byte == pytest.approx(byte_s, rel=1e-9)


def test_norm_terms_has_no_per_row_part_when_the_narrow_read_is_not_slower():
    row_s, byte_s = cm._norm_terms(0.0090, 2_000_000, 0.0100, 100_000, 1 << 28)
    assert row_s == 0.0 and byte_s == pytest.approx(0.0100 / (1 << 28))


def test_norm_terms_never_lets_the_per_row_part_take_the_whole_wide_timing():
    row_s, byte_s = cm._norm_terms(1.0, 1_000_000, 0.0100, 1_000_000 - 1, 1 << 28)
    assert row_s > 0 and byte_s == pytest.approx(0.1 * 0.0100 / (1 << 28))


@pytest.mark.parametrize("narrow_first", [True, False])
def test_norm_terms_is_symmetric_in_which_probe_is_which(narrow_first):
    row_s, byte_s, nbytes = 2e-9, 1 / 30e9, 1 << 28
    a, b = nbytes // 128, nbytes // 2048
    ta, tb = row_s * a + byte_s * nbytes, row_s * b + byte_s * nbytes
    args = (ta, a, tb, b) if narrow_first else (tb, b, ta, a)
    got = cm._norm_terms(*args, nbytes)
    assert got[0] == pytest.approx(row_s, rel=1e-9) and got[1] == pytest.approx(byte_s, rel=1e-9)


def test_calibrate_measures_the_norm_pass_terms(measured):
    for gbs, row_s, serial in ((measured.norm_gbs, measured.norm_row_s, measured.norm_serial),
                               (measured.norm_gbs32, measured.norm_row_s32, measured.norm_serial32)):
        assert math.isfinite(gbs) and gbs > 0
        assert math.isfinite(row_s) and 0 <= row_s < 1e-6
        assert math.isfinite(serial) and serial >= 1.0


@needs_native
def test_calibrate_times_the_serial_regime_only_with_the_kernels(measured):
    assert measured.norm_serial > 1.0 and measured.norm_serial32 > 1.0
    assert measured.norm_serial < 64 and measured.norm_serial32 < 64


def test_calibrate_without_the_kernels_has_no_serial_slowdown():
    native.set_enabled(False)
    hw = calibrate()
    assert hw.norm_serial == 1.0 and hw.norm_serial32 == 1.0
    assert hw.norm_gbs > 0 and hw.norm_gbs32 > 0


def test_calibrate_norm_pass_returns_float64_then_float32_probes():
    big = np.ones(1 << 22)
    f64, f32 = cm._calibrate_norm_pass(big)
    for probe in (f64, f32):
        assert isinstance(probe, cm._NormProbe) and probe.gbs > 0 and probe.row_s >= 0 and probe.serial >= 1.0 and probe.cdf_row_s >= 0


def test_calibrate_puts_each_probe_in_its_own_dtype_fields(monkeypatch):
    f64 = cm._NormProbe(gbs=41.0, row_s=1.5e-9, serial=3.2, cdf_row_s=2e-9)
    f32 = cm._NormProbe(gbs=29.0, row_s=4.5e-9, serial=3.9, cdf_row_s=4e-9)
    monkeypatch.setattr(cm, "_calibrate_norm_pass", lambda big: (f64, f32))
    hw = calibrate()
    assert (hw.norm_gbs, hw.norm_row_s, hw.norm_serial) == (41.0, 1.5e-9, 3.2)
    assert (hw.norm_gbs32, hw.norm_row_s32, hw.norm_serial32) == (29.0, 4.5e-9, 3.9)
    assert hw.cdf_row_s == pytest.approx(max(3e-9, 16.0 / (hw.gbs * 1e9)))


def test_calibrate_norm_pass_keeps_float64_first(monkeypatch):
    from qernel import sampling

    real = sampling.row_norms_sq

    def slow_for_float32(a):
        if a.dtype == np.float32:
            time.sleep(0.02)
        return real(a)

    monkeypatch.setattr(sampling, "row_norms_sq", slow_for_float32)
    f64, f32 = cm._calibrate_norm_pass(np.ones(1 << 22))
    assert f64.gbs > 5 * f32.gbs


def test_the_serial_probe_is_timed_with_the_caches_flushed(monkeypatch):
    seen = []
    real = cm._best_of

    def spy(fns, reps, before=None):
        seen.append((len(fns), reps, before))
        return real(fns, reps, before)

    big = np.ones(1 << 22)
    monkeypatch.setattr(cm, "_best_of", spy)
    monkeypatch.setattr(native, "enabled", lambda: True)
    cm._calibrate_norm_pass(big)
    serial = [call for call in seen if call[0] == 1]
    assert len(serial) == 2
    assert all(callable(before) and before.__self__ is big for _, _, before in serial)
    assert all(before is None for n, _, before in seen if n == 3)
