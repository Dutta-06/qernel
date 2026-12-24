from __future__ import annotations

import numpy as np
import pytest

from qernel import NormSampler, native
from qernel.sampling import BUCKET_AFTER_DRAWS, weighted_draw

needs_native = pytest.mark.skipif(not native.status()["available"], reason=f"native kernels unavailable: {native.status()['reason']}")


@pytest.fixture(autouse=True)
def _restore_native_switch():
    before = native._enabled
    yield
    native.set_enabled(before)


def _weights(kind: str, m: int, rng) -> np.ndarray:
    if kind == "uniform":
        return rng.random(m) + 0.01
    if kind == "exponential":
        return rng.exponential(size=m)
    if kind == "zeros":
        w = rng.random(m)
        w[rng.random(m) < 0.7] = 0.0
        return w
    if kind == "leading_trailing_zeros":
        w = rng.random(m) + 0.1
        w[: m // 3] = 0.0
        w[-(m // 4) :] = 0.0
        return w
    if kind == "one_heavy_row":
        w = rng.random(m) * 1e-6
        w[m // 2] = 1.0
        return w
    if kind == "geometric":
        return 0.5 ** np.minimum(np.arange(m), 1000) + 1e-300
    if kind == "equal":
        return np.ones(m)
    raise AssertionError(kind)


KINDS = ["uniform", "exponential", "zeros", "leading_trailing_zeros", "one_heavy_row", "geometric", "equal"]


def _reference(cdf, norms, u, fro):
    idx = np.minimum(np.searchsorted(cdf, u, side="right"), len(cdf) - 1)
    return idx, norms[idx] / fro


def _lookup_values(cdf, scale, nb, rng) -> np.ndarray:
    fro = float(cdf[-1])
    edges = np.arange(0, nb + 1) / scale if nb < 5000 else np.arange(0, nb + 1, max(1, nb // 5000)) / scale
    pick = cdf[rng.integers(0, len(cdf), 300)]
    return np.concatenate([
        rng.random(400) * fro,
        pick, np.nextafter(pick, 0), np.nextafter(pick, np.inf),
        edges, np.nextafter(edges, 0), np.nextafter(edges, np.inf),
        [0.0, -0.0, fro, np.nextafter(fro, 0), np.nextafter(fro, np.inf), 2 * fro, -1.0, 1e300, np.inf, -np.inf, np.nan],
    ])


@needs_native
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("m", [1, 2, 3, 7, 8, 9, 16, 17, 100, 1000, 12_345])
@pytest.mark.parametrize("per_bucket", [1, 8, 64])
def test_bucketed_draw_is_exactly_searchsorted(kind, m, per_bucket):
    rng = np.random.default_rng(m * 7 + per_bucket)
    norms = _weights(kind, m, rng)
    if not norms.sum() > 0:
        pytest.skip("all-zero weights cannot be sampled")
    cdf = np.cumsum(norms)
    fro = float(cdf[-1])
    bk = native.build_buckets(cdf, per_bucket)
    assert bk is not None
    u = _lookup_values(cdf, bk.scale, len(bk.table) - 1, rng)
    got = native.sample_rows(cdf, norms, u, fro, bk)
    assert got is not None
    idx, prob = _reference(cdf, norms, u, fro)
    assert np.array_equal(got[0], idx), np.flatnonzero(got[0] != idx)[:5]
    assert np.array_equal(got[1], prob)


@needs_native
@pytest.mark.parametrize("count", [0, 1, 15, 16, 17, 31, 32, 33, 1000])
def test_bucketed_draw_handles_every_group_size(count):
    rng = np.random.default_rng(count)
    norms = rng.random(5000) + 0.01
    cdf = np.cumsum(norms)
    bk = native.build_buckets(cdf)
    u = rng.random(count) * float(cdf[-1])
    got = native.sample_rows(cdf, norms, u, float(cdf[-1]), bk)
    ref = _reference(cdf, norms, u, float(cdf[-1]))
    assert np.array_equal(got[0], ref[0]) and np.array_equal(got[1], ref[1])


@needs_native
def test_bucketed_draw_agrees_with_the_unbucketed_kernel_on_a_long_cdf():
    rng = np.random.default_rng(1)
    norms = rng.exponential(size=1_500_000)
    cdf = np.cumsum(norms)
    fro = float(cdf[-1])
    bk = native.build_buckets(cdf)
    u = np.sort(rng.random(20_000)) * fro
    a = native.sample_rows(cdf, norms, u, fro, bk)
    b = native.sample_rows(cdf, norms, u, fro)
    ref = _reference(cdf, norms, u, fro)
    for x in (a, b):
        assert np.array_equal(x[0], ref[0]) and np.array_equal(x[1], ref[1])


def _brute_force_table(cdf, nb, scale):
    d = cdf * scale
    bucket = np.where(d >= nb, nb - 1, np.where(d > 0, np.floor(d), 0)).astype(np.int64)
    assert (np.diff(bucket) >= 0).all()
    return np.searchsorted(bucket, np.arange(nb + 1), side="left").astype(np.uint32)


@needs_native
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("m", [1, 5, 1000, 54_321])
def test_the_table_counts_the_entries_below_each_bucket(kind, m):
    rng = np.random.default_rng(m)
    norms = _weights(kind, m, rng)
    if not norms.sum() > 0:
        pytest.skip("all-zero weights cannot be sampled")
    cdf = np.cumsum(norms)
    bk = native.build_buckets(cdf)
    t = bk.table
    assert t.dtype == np.uint32 and t.flags.c_contiguous and t[0] == 0 and t[-1] == m and (np.diff(t.astype(np.int64)) >= 0).all()
    assert len(t) - 1 == max(1, m // native.BUCKET_ROWS)
    assert np.array_equal(t, _brute_force_table(cdf, len(t) - 1, bk.scale))


@needs_native
def test_the_threaded_build_matches_the_brute_force_table():
    rng = np.random.default_rng(3)
    norms = _weights("zeros", 1_300_000, rng) + 1e-9
    cdf = np.cumsum(norms)
    for per_bucket in (1, 8, 4096):
        bk = native.build_buckets(cdf, per_bucket)
        assert np.array_equal(bk.table, _brute_force_table(cdf, len(bk.table) - 1, bk.scale))


@needs_native
@pytest.mark.parametrize("kind", ["uniform", "exponential", "zeros", "leading_trailing_zeros", "one_heavy_row", "equal"])
def test_the_threaded_build_is_exact_at_every_thread_count_when_buckets_span_the_parts(kind):
    m = 1_100_000
    norms = _weights(kind, m, np.random.default_rng(11)) + (1e-9 if kind == "zeros" else 0.0)
    cdf = np.cumsum(norms)
    try:
        for threads in (1, 2, 3, 4, 8):
            native.set_threads(threads)
            for per_bucket in (1, 8, 100_000, 5_000_000):
                bk = native.build_buckets(cdf, per_bucket)
                assert bk is not None
                assert np.array_equal(bk.table, _brute_force_table(cdf, len(bk.table) - 1, bk.scale)), (threads, per_bucket)
    finally:
        native.set_threads(native.status()["threads"])


@needs_native
def test_the_table_is_the_same_whatever_the_thread_count():
    cdf = np.cumsum(_weights("exponential", 1_500_000, np.random.default_rng(12)))
    tables = []
    try:
        for threads in (1, 2, 3, 4, 8):
            native.set_threads(threads)
            tables.append(native.build_buckets(cdf).table)
    finally:
        native.set_threads(native.status()["threads"])
    assert all(np.array_equal(tables[0], t) for t in tables[1:])


@needs_native
def test_one_bucket_per_many_rows_still_works():
    norms = np.random.default_rng(0).random(100) + 0.1
    cdf = np.cumsum(norms)
    bk = native.build_buckets(cdf, rows_per_bucket=10_000)
    assert len(bk.table) == 2
    u = np.random.default_rng(1).random(50) * float(cdf[-1])
    got = native.sample_rows(cdf, norms, u, float(cdf[-1]), bk)
    assert np.array_equal(got[0], _reference(cdf, norms, u, float(cdf[-1]))[0])


@needs_native
def test_a_garbage_cdf_cannot_make_the_lookup_leave_the_array():
    rng = np.random.default_rng(5)
    for trial in range(20):
        m = int(rng.integers(1, 3000))
        cdf = np.cumsum(rng.random(m) + 0.01)
        cdf[rng.integers(0, m, 5)] = rng.choice([np.nan, np.inf, -1.0, 1e300], 5)
        cdf[-1] = max(float(np.nanmax(cdf[np.isfinite(cdf)])) if np.isfinite(cdf).any() else 1.0, 1.0)
        bk = native.build_buckets(cdf)
        if bk is None:
            continue
        norms = rng.random(m)
        u = np.concatenate([rng.random(100) * float(cdf[-1]), [np.nan, np.inf, -np.inf, 0.0]])
        got = native.sample_rows(cdf, norms, u, float(cdf[-1]), bk)
        assert got is not None and got[0].min() >= 0 and got[0].max() <= m - 1


_GUARD_SCRIPT = r"""
import ctypes, mmap, sys
import numpy as np
from qernel import native

PAGE = mmap.PAGESIZE
libc = ctypes.CDLL(None, use_errno=True)
libc.mprotect.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
keep = []

def guarded(values):
    # a copy of ``values`` whose last byte is the last byte before an inaccessible page: a read past its end kills the process
    values = np.ascontiguousarray(values)
    assert values.nbytes <= 2 * PAGE
    mm = mmap.mmap(-1, 3 * PAGE)
    base = ctypes.addressof(ctypes.c_char.from_buffer(mm))
    assert libc.mprotect(base + 2 * PAGE, PAGE, 0) == 0
    keep.append(mm)
    arr = np.ndarray(values.shape, values.dtype, buffer=mm, offset=2 * PAGE - values.nbytes)
    arr[...] = values
    return arr

rng = np.random.default_rng(int(sys.argv[1]))
bad = 0
for m in (1, 2, 5, 17, 63, 200, 777):
    for kind in ("uniform", "zeros", "heavy"):
        w = rng.random(m) + 0.01
        if kind == "zeros":
            w[rng.random(m) < 0.8] = 0.0
            w[-1] = max(w[-1], 0.5)
        if kind == "heavy":
            w[m // 2] = 1e6
        cdf_h = np.cumsum(w)
        fro = float(cdf_h[-1])
        bk = native.build_buckets(cdf_h)
        table = guarded(bk.table)
        cdf, norms = guarded(cdf_h), guarded(w)
        # the build itself, writing into a table that ends right before an inaccessible page, reading a CDF that does too
        built = guarded(np.zeros(len(bk.table), dtype=np.uint32))
        rc = native._load().qk_build_buckets(cdf.ctypes.data, m, len(bk.table) - 1, bk.scale, built.ctypes.data)
        bad += int(rc != 0 or not np.array_equal(built, bk.table))
        for count in (1, 3, 16, 17, 40):
            u = guarded(np.concatenate([rng.random(count - 1) * fro, [fro * 1.5]]))
            got = native.sample_rows(cdf, norms, u, fro, native.Buckets(table, bk.scale))
            ref = np.minimum(np.searchsorted(cdf_h, np.asarray(u), side="right"), m - 1)
            bad += int(got is None or not np.array_equal(got[0], ref))
print("BAD", bad)
"""


@needs_native
@pytest.mark.parametrize("seed", [0, 1])
def test_the_bucketed_lookup_never_reads_outside_its_arrays(seed):
    import subprocess
    import sys

    r = subprocess.run([sys.executable, "-c", _GUARD_SCRIPT, str(seed)], capture_output=True, text=True, timeout=120, check=False)
    assert r.returncode == 0, (r.returncode, r.stderr[-800:])
    assert r.stdout.strip() == "BAD 0", r.stdout


@needs_native
def test_build_buckets_refuses_what_it_cannot_do():
    cdf = np.cumsum(np.random.default_rng(0).random(1000) + 0.1)
    assert native.build_buckets(cdf) is not None
    assert native.build_buckets(cdf.astype(np.float32)) is None
    assert native.build_buckets(cdf[::2]) is None
    assert native.build_buckets(cdf[:0]) is None
    assert native.build_buckets(cdf, rows_per_bucket=0) is None
    assert native.build_buckets(np.zeros(10)) is None
    for bad_total in (np.nan, np.inf, -1.0):
        bad = cdf.copy()
        bad[-1] = bad_total
        assert native.build_buckets(bad) is None
    native.set_enabled(False)
    assert native.build_buckets(cdf) is None


@needs_native
def test_sample_rows_refuses_a_table_that_does_not_fit():
    rng = np.random.default_rng(0)
    norms = rng.random(1000) + 0.1
    cdf = np.cumsum(norms)
    fro = float(cdf[-1])
    u = rng.random(10) * fro
    good = native.build_buckets(cdf)
    assert native.sample_rows(cdf, norms, u, fro, good) is not None
    table = good.table
    for bad in (
        native.Buckets(table.astype(np.int64), good.scale),
        native.Buckets(table[:1], good.scale),
        native.Buckets(table[::2], good.scale),
        native.Buckets(np.concatenate([[1], table[1:]]).astype(np.uint32), good.scale),
        native.Buckets(table[:-1].copy(), good.scale),
        native.Buckets(table, 0.0), native.Buckets(table, float("nan")), native.Buckets(table, -1.0),
    ):
        assert native.sample_rows(cdf, norms, u, fro, bad) is None


def _long_matrix(m=200_000, n=4, seed=0):
    return np.random.default_rng(seed).random((m, n), dtype=np.float32)


@needs_native
def test_the_table_is_built_after_the_threshold_and_not_before():
    s = NormSampler(_long_matrix())
    assert s.bucket_after_draws == BUCKET_AFTER_DRAWS == 1 << 15
    assert s._buckets is None
    r = np.random.default_rng(1)
    s.sample_rows(20_000, r)
    s.sample_rows(12_000, r)
    assert s._buckets is None
    s.sample_rows(700, r)
    assert s._buckets is None
    s.sample_rows(100, r)
    assert s._buckets is None
    s.sample_rows(10, r)
    assert s._buckets is not None and s._buckets.table[-1] == 200_000


@needs_native
def test_the_table_is_built_exactly_when_the_draws_served_reach_the_threshold():
    s = NormSampler(_long_matrix(), bucket_after_draws=100)
    r = np.random.default_rng(0)
    s.sample_rows(99, r)
    s.sample_rows(1, r)
    assert s._buckets is None
    s.sample_rows(1, r)
    assert s._buckets is not None


@needs_native
def test_a_refused_table_is_attempted_once(monkeypatch):
    calls = []
    monkeypatch.setattr(native, "build_buckets", lambda cdf, *a: calls.append(1))
    s = NormSampler(_long_matrix(), bucket_after_draws=0)
    for _ in range(4):
        s.sample_rows(100, np.random.default_rng(0))
    assert len(calls) == 1 and s._buckets is None


@needs_native
def test_the_table_changes_which_rows_are_drawn_by_nothing():
    a = _long_matrix(seed=2)
    plain = NormSampler(a, bucket_after_draws=None)
    eager = NormSampler(a, bucket_after_draws=0)
    lazy = NormSampler(a, bucket_after_draws=50_000)
    assert plain._buckets is None
    rngs = [np.random.default_rng(9) for _ in range(3)]
    for count in (20_000, 40_000, 1, 33, 70_000, 5_000):
        d = [s.sample_rows(count, r) for s, r in zip((plain, eager, lazy), rngs)]
        for other in d[1:]:
            assert np.array_equal(d[0].indices, other.indices) and np.array_equal(d[0].probs, other.probs)
    assert plain._buckets is None and eager._buckets is not None and lazy._buckets is not None


@needs_native
def test_no_table_for_a_short_matrix_or_a_disabled_sampler_or_block_sampling():
    short = NormSampler(_long_matrix(m=native.BUCKET_MIN_ROWS - 1), bucket_after_draws=0)
    short.sample_rows(100, np.random.default_rng(0))
    assert short._buckets is None
    never = NormSampler(_long_matrix(), bucket_after_draws=None)
    never.sample_rows(500_000, np.random.default_rng(0))
    assert never._buckets is None
    blocks = NormSampler(_long_matrix(), block_rows=64, bucket_after_draws=0)
    blocks.sample_rows(20_000, np.random.default_rng(0))
    assert blocks._buckets is None


@needs_native
def test_without_the_kernels_the_sampler_runs_and_builds_no_table():
    a = _long_matrix(seed=4)
    s = NormSampler(a, bucket_after_draws=0)
    ref_sampler = NormSampler(a, bucket_after_draws=None)
    native.set_enabled(False)
    d = s.sample_rows(30_000, np.random.default_rng(3))
    assert s._buckets is None
    native.set_enabled(True)
    ref = ref_sampler.sample_rows(30_000, np.random.default_rng(3))
    assert np.array_equal(d.indices, ref.indices) and np.array_equal(d.probs, ref.probs)


@needs_native
@needs_native
def test_the_sampler_hands_its_table_to_the_kernel(monkeypatch):
    seen = []
    real = native.sample_rows
    monkeypatch.setattr(native, "sample_rows", lambda cdf, norms, u, fro, buckets=None: (seen.append(buckets), real(cdf, norms, u, fro, buckets))[1])
    s = NormSampler(_long_matrix(), bucket_after_draws=1000)
    r = np.random.default_rng(0)
    s.sample_rows(1000, r)
    s.sample_rows(1000, r)
    assert seen[0] is None and seen[1] is s._buckets and seen[1] is not None


@needs_native
def test_weighted_draw_passes_the_table_on(monkeypatch):
    seen = []
    real = native.sample_rows
    monkeypatch.setattr(native, "sample_rows", lambda cdf, norms, u, fro, buckets=None: (seen.append(buckets), real(cdf, norms, u, fro, buckets))[1])
    norms = np.random.default_rng(0).random(5000) + 0.1
    cdf = np.cumsum(norms)
    bk = native.build_buckets(cdf)
    weighted_draw(cdf, norms, np.array([1.0, 2.0]), float(cdf[-1]), bk)
    weighted_draw(cdf, norms, np.array([1.0, 2.0]), float(cdf[-1]))
    assert seen[0] is bk and seen[1] is None


def test_weighted_draw_with_a_table_equals_without():
    rng = np.random.default_rng(6)
    norms = rng.exponential(size=70_000)
    cdf = np.cumsum(norms)
    fro = float(cdf[-1])
    u = np.sort(rng.random(5000)) * fro
    a = weighted_draw(cdf, norms, u, fro)
    b = weighted_draw(cdf, norms, u, fro, native.build_buckets(cdf))
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])


def test_the_sampler_runs_with_the_default_everywhere():
    s = NormSampler(_long_matrix(m=4000))
    d = s.sample_rows(100, np.random.default_rng(0))
    assert len(d.indices) == 100 and s._buckets is None
