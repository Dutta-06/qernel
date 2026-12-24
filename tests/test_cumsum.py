from __future__ import annotations

import numpy as np
import pytest

from qernel import NormSampler, native
from qernel.sampling import row_norms_sq

needs_native = pytest.mark.skipif(not native.status()["available"], reason=f"native kernels unavailable: {native.status()['reason']}")


@pytest.fixture(autouse=True)
def _restore_native_state():
    enabled, threads = native._enabled, native.status()["threads"]
    yield
    native._set_cum_test(0)
    native.set_enabled(enabled)
    if threads:
        native.set_threads(threads)


def _same(a: np.ndarray, b: np.ndarray) -> bool:
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


KINDS = ["positive", "mixed", "huge", "subnormal", "negative_zero", "zeros", "one_infinity", "one_nan", "cancelling"]


def _values(kind: str, m: int, rng) -> np.ndarray:
    if kind == "positive":
        return rng.random(m)
    if kind == "mixed":
        return rng.standard_normal(m) * 10.0 ** rng.integers(-8, 8, m)
    if kind == "huge":
        return rng.random(m) * 1e300
    if kind == "subnormal":
        return rng.random(m) * 1e-310
    if kind == "negative_zero":
        return np.full(m, -0.0)
    if kind == "zeros":
        return np.zeros(m)
    if kind == "one_infinity":
        x = rng.random(m)
        x[m // 2] = np.inf
        return x
    if kind == "one_nan":
        x = rng.random(m)
        x[m // 3] = np.nan
        return x
    if kind == "cancelling":
        x = rng.random(m) * 1e-3
        x[::7] = 1e16
        x[3::7] = -1e16
        return x
    raise AssertionError(kind)


@needs_native
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("m", [1, 2, 3, 7, 100, 4097, 100_003])
def test_cumsum_has_the_bits_of_np_cumsum(m, kind):
    x = _values(kind, m, np.random.default_rng(m))
    got = native.cumsum(x)
    assert got is not None and _same(got, np.cumsum(x))


@needs_native
def test_cumsum_starts_from_its_first_element_not_from_plus_zero():
    x = np.array([-0.0, -0.0, -0.0])
    got = native.cumsum(x)
    assert got is not None and np.signbit(got).all() and _same(got, np.cumsum(x))


@needs_native
def test_cumsum_does_not_touch_its_input():
    x = np.random.default_rng(0).random(1000)
    before = x.copy()
    native.cumsum(x)
    assert _same(x, before)


@needs_native
def test_cumsum_refuses_what_it_cannot_do():
    x = np.random.default_rng(0).random(100)
    assert native.cumsum(x) is not None
    assert native.cumsum(x.astype(np.float32)) is None
    assert native.cumsum(x[::2]) is None
    assert native.cumsum(x[:0]) is None
    assert native.cumsum(x.reshape(10, 10)) is None
    assert native.cumsum(list(x)) is None
    native.set_enabled(False)
    assert native.cumsum(x) is None


def _matrix(m, n, dtype, rng):
    scale = 10.0 ** rng.integers(-3, 3)
    return (rng.standard_normal((m, n)) * scale).astype(dtype)


def _check_fused(a):
    got = native.row_norms_cumsum(a)
    assert got is not None
    norms, cdf = got
    ref = row_norms_sq(a)
    assert _same(norms, native.row_norms_sq(a)), "the fused pass must give the norms of the plain pass"
    assert _same(cdf, np.cumsum(norms))
    assert norms.shape == cdf.shape == (a.shape[0],) and ref.shape == norms.shape


@needs_native
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("n", [1, 2, 3, 28, 29, 100, 257, 1024])
@pytest.mark.parametrize("m", [1, 2, 255, 256, 257, 20_000])
def test_fused_pass_has_the_norms_and_the_bits_of_the_separate_passes(m, n, dtype):
    _check_fused(_matrix(m, n, dtype, np.random.default_rng(m * 31 + n)))


@needs_native
@pytest.mark.parametrize(
    "n, rows_per_chunk, dtype",
    [(2048, 256, np.float32), (2048, 256, np.float64), (100, 5242, np.float32), (1, 65536, np.float64), (3, 65536, np.float32)],
)
def test_fused_pass_at_every_chunk_boundary(n, rows_per_chunk, dtype):
    rng = np.random.default_rng(n)
    for m in (rows_per_chunk - 1, rows_per_chunk, rows_per_chunk + 1, 2 * rows_per_chunk, 2 * rows_per_chunk + 1, 3 * rows_per_chunk - 1):
        _check_fused(_matrix(m, n, dtype, rng))


@needs_native
@pytest.mark.parametrize("n, rows_per_chunk", [(2048, 256), (100, 5242), (1, 65536)])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_plain_norm_pass_is_right_at_every_chunk_boundary(n, rows_per_chunk, dtype):
    rng = np.random.default_rng(n + 1)
    for m in (rows_per_chunk - 1, rows_per_chunk, rows_per_chunk + 1, 2 * rows_per_chunk + 1):
        a = _matrix(m, n, dtype, rng)
        want = np.einsum("ij,ij->i", a.astype(np.float64), a.astype(np.float64))
        got = native.row_norms_sq(a)
        assert got is not None and got.shape == (m,)
        np.testing.assert_allclose(got, want, rtol=3e-5 if dtype == np.float32 else 1e-12, atol=0)


@needs_native
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_plain_norm_pass_threaded_matches_numpy(dtype):
    a = _matrix(700_000, 28, dtype, np.random.default_rng(8))
    want = np.einsum("ij,ij->i", a.astype(np.float64), a.astype(np.float64))
    np.testing.assert_allclose(native.row_norms_sq(a), want, rtol=3e-5 if dtype == np.float32 else 1e-12, atol=0)


@needs_native
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("threads", [1, 2, 3, 4, 8])
def test_fused_pass_is_exact_at_every_thread_count(threads, dtype):
    a = _matrix(700_000, 28, dtype, np.random.default_rng(1))
    ref_norms = native.row_norms_sq(a)
    ref = np.cumsum(ref_norms)
    native.set_threads(threads)
    for _ in range(4):
        got = native.row_norms_cumsum(a)
        assert got is not None and _same(got[0], ref_norms) and _same(got[1], ref)


@needs_native
@pytest.mark.parametrize("flags", [1, 2, 3], ids=["all_left_to_the_final_sweep", "sum_slowed_so_threads_pile_up", "both"])
def test_fused_pass_is_exact_when_its_races_are_widened(flags):
    a = np.random.default_rng(6).random((8 * (1 << 20) + 5, 1), dtype=np.float32)
    ref_norms = native.row_norms_sq(a)
    ref = np.cumsum(ref_norms)
    native._set_cum_test(flags)
    native.set_threads(4)
    for _ in range(3):
        got = native.row_norms_cumsum(a)
        assert got is not None and _same(got[0], ref_norms) and _same(got[1], ref)


@needs_native
def test_fused_pass_threaded_with_a_ragged_last_chunk():
    n_rows = 8 * (1 << 20) + 1
    a = np.random.default_rng(2).random((n_rows, 1), dtype=np.float32)
    _check_fused(a)


@needs_native
def test_fused_pass_on_strided_views():
    rng = np.random.default_rng(3)
    for dtype in (np.float32, np.float64):
        wide = rng.standard_normal((6000, 40)).astype(dtype)
        _check_fused(wide[:, 3:31])
        _check_fused(wide[::2])
        _check_fused(wide[100:5000, 5:6])


@needs_native
def test_fused_pass_on_a_memmap(tmp_path):
    a = np.random.default_rng(4).standard_normal((50_000, 28)).astype(np.float32)
    path = tmp_path / "a.f32"
    a.tofile(path)
    mm = np.memmap(path, dtype=np.float32, mode="r", shape=a.shape)
    got = native.row_norms_cumsum(mm)
    ref = native.row_norms_cumsum(a)
    assert got is not None and ref is not None and _same(got[0], ref[0]) and _same(got[1], ref[1])


@needs_native
def test_fused_pass_carries_nan_and_infinity_like_np_cumsum():
    a = np.random.default_rng(5).random((5000, 8), dtype=np.float32)
    a[1234, 3] = np.inf
    a[3000, 0] = np.nan
    norms, cdf = native.row_norms_cumsum(a)
    assert np.isinf(norms[1234]) and np.isnan(norms[3000])
    assert _same(cdf, np.cumsum(norms))


@needs_native
def test_fused_pass_on_zeros():
    norms, cdf = native.row_norms_cumsum(np.zeros((1000, 5), dtype=np.float32))
    assert not norms.any() and not cdf.any()


@needs_native
def test_fused_pass_refuses_what_it_cannot_do():
    rng = np.random.default_rng(0)
    a = rng.random((100, 5), dtype=np.float32)
    assert native.row_norms_cumsum(a) is not None
    assert native.row_norms_cumsum(np.asfortranarray(a)) is None
    assert native.row_norms_cumsum(a.astype(np.float16)) is None
    assert native.row_norms_cumsum(a.astype(np.int32)) is None
    assert native.row_norms_cumsum(a.astype(a.dtype.newbyteorder(">"))) is None
    assert native.row_norms_cumsum(a[0]) is None
    assert native.row_norms_cumsum(a[:0]) is None
    assert native.row_norms_cumsum(a[:, :0]) is None
    assert native.row_norms_cumsum(a.tolist()) is None
    native.set_enabled(False)
    assert native.row_norms_cumsum(a) is None


_GUARD_SCRIPT = r"""
import ctypes, mmap, sys
import numpy as np
from qernel import native

PAGE = mmap.PAGESIZE
libc = ctypes.CDLL(None, use_errno=True)
libc.mprotect.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
keep = []

def guarded(values):
    # a copy of ``values`` whose last byte is the last byte before an inaccessible page: a read or write past its end kills the process
    values = np.ascontiguousarray(values)
    assert values.nbytes <= 2 * PAGE
    mm = mmap.mmap(-1, 3 * PAGE)
    base = ctypes.addressof(ctypes.c_char.from_buffer(mm))
    assert libc.mprotect(base + 2 * PAGE, PAGE, 0) == 0
    keep.append(mm)
    arr = np.ndarray(values.shape, values.dtype, buffer=mm, offset=2 * PAGE - values.nbytes)
    arr[...] = values
    return arr

lib = native._load()
rng = np.random.default_rng(int(sys.argv[1]))
bad = 0
for m in (1, 2, 5, 17, 63, 255, 256, 257, 700):
    x = rng.random(m)
    out = guarded(np.zeros(m))
    lib.qk_cumsum_f64(guarded(x).ctypes.data, m, out.ctypes.data)
    bad += int(out.tobytes() != np.cumsum(x).tobytes())
    for dtype, fn in ((np.float32, lib.qk_row_norms_cumsum_f32), (np.float64, lib.qk_row_norms_cumsum_f64)):
        for n in (1, 3, 8):
            a = (rng.standard_normal((m, n)) * 4).astype(dtype)
            if a.nbytes > 2 * PAGE:
                continue
            ga, norms, cdf = guarded(a), guarded(np.zeros(m)), guarded(np.zeros(m))
            rc = fn(ga.ctypes.data, m, n, n, norms.ctypes.data, cdf.ctypes.data)
            ref = native.row_norms_sq(a)
            bad += int(rc != 0 or norms.tobytes() != ref.tobytes() or cdf.tobytes() != np.cumsum(ref).tobytes())
print("BAD", bad)
"""


@needs_native
@pytest.mark.parametrize("seed", [0, 1])
def test_the_running_sum_never_reads_or_writes_outside_its_arrays(seed):
    import subprocess
    import sys

    r = subprocess.run([sys.executable, "-c", _GUARD_SCRIPT, str(seed)], capture_output=True, text=True, timeout=120, check=False)
    assert r.returncode == 0, (r.returncode, r.stderr[-800:])
    assert r.stdout.strip() == "BAD 0", r.stdout


def _spy(monkeypatch, name):
    results = []
    real = getattr(native, name)

    def spy(*args, **kw):
        out = real(*args, **kw)
        results.append(out)
        return out

    monkeypatch.setattr(native, name, spy)
    return results


@needs_native
def test_the_sampler_builds_its_norms_and_cdf_in_one_pass(monkeypatch):
    a = np.random.default_rng(0).standard_normal((30_000, 12)).astype(np.float32)
    fused, plain = _spy(monkeypatch, "row_norms_cumsum"), _spy(monkeypatch, "cumsum")
    s = NormSampler(a)
    assert len(fused) == 1 and fused[0] is not None and plain == []
    assert s.row_norms_sq is fused[0][0] and s._cdf is fused[0][1]
    assert _same(s.row_norms_sq, row_norms_sq(a))
    assert _same(s._cdf, np.cumsum(s.row_norms_sq))
    assert s.fro_sq == float(s._cdf[-1])


@needs_native
def test_the_sampler_sums_given_norms_with_the_c_kernel(monkeypatch):
    a = np.random.default_rng(1).standard_normal((30_000, 12)).astype(np.float32)
    norms = row_norms_sq(a)
    fused, plain = _spy(monkeypatch, "row_norms_cumsum"), _spy(monkeypatch, "cumsum")
    s = NormSampler(a, row_norms_sq_=norms)
    assert fused == [] and len(plain) == 1 and plain[0] is not None and s._cdf is plain[0]
    assert _same(s._cdf, np.cumsum(norms))
    s32 = NormSampler(a, row_norms_sq_=norms.astype(np.float32))
    assert _same(s32._cdf, np.cumsum(norms.astype(np.float32).astype(np.float64)))


@needs_native
def test_the_sampler_falls_back_where_the_fused_pass_does_not_apply(monkeypatch):
    rng = np.random.default_rng(2)
    base = rng.standard_normal((5000, 6)).astype(np.float32)
    for a in (np.asfortranarray(base), base.astype(np.float16), (base * 100).astype(np.int32)):
        s = NormSampler(a)
        assert s.fro_sq > 0 and _same(s._cdf, np.cumsum(s.row_norms_sq))
    native.set_enabled(False)
    a = base
    s = NormSampler(a)
    assert _same(s._cdf, np.cumsum(s.row_norms_sq)) and _same(s.row_norms_sq, row_norms_sq(a))


@needs_native
def test_sampling_draws_the_same_rows_whichever_way_the_cdf_was_built():
    a = np.random.default_rng(3).standard_normal((60_000, 10)).astype(np.float32)
    fused = NormSampler(a, bucket_after_draws=None)
    norms = fused.row_norms_sq.copy()
    native.set_enabled(False)
    plain = NormSampler(a, row_norms_sq_=norms, bucket_after_draws=None)
    native.set_enabled(True)
    assert _same(fused._cdf, plain._cdf)
    for seed in range(3):
        x = fused.sample_rows(500, np.random.default_rng(seed))
        native.set_enabled(False)
        y = plain.sample_rows(500, np.random.default_rng(seed))
        native.set_enabled(True)
        assert np.array_equal(x.indices, y.indices) and np.array_equal(x.probs, y.probs)


@needs_native
def test_an_all_zero_matrix_is_still_refused():
    with pytest.raises(ValueError, match="all zeros"):
        NormSampler(np.zeros((1000, 4), dtype=np.float32))
