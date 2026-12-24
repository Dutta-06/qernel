from __future__ import annotations

import contextlib
import os
import random
import re
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from qernel import core, runtime
from qernel.runtime import Runtime, ServerError

ROOT = Path(__file__).resolve().parents[1]
HEADER = ROOT / "src" / "qernel" / "_native" / "core" / "include" / "qernel_rt.h"

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="the runtime needs Linux")
needs_core = pytest.mark.skipif(not core.available(), reason="the C core is not available")


def _same_build() -> bool:
    if os.environ.get("QERNEL_TEST_SAME_BUILD") == "1":
        return True
    return core.status()["flags"] not in ("use_library", "QERNEL_C_LIB") and not os.environ.get("QERNEL_RUNTIME_BIN")


def _agree(a, b) -> bool:
    a, b = np.asarray(a), np.asarray(b)
    if a.shape == b.shape and a.dtype == b.dtype and np.array_equal(a, b, equal_nan=a.dtype.kind == "f"):
        return True
    if _same_build() or a.shape != b.shape or a.dtype.kind != "f" or b.dtype.kind != "f":
        return False
    if np.isnan(a).any() or np.isnan(b).any():
        return bool(np.array_equal(np.isnan(a), np.isnan(b)))
    return bool(np.linalg.norm(a - b) <= 1e-2 * max(np.linalg.norm(b), 1e-300))


def _server_exe():
    try:
        return runtime.server_binary()
    except runtime.RuntimeUnavailable as e:
        pytest.skip(f"cannot build qernel-runtime: {e}")


def _data(m, n, dtype, seed, rank=4, noise=0.02):
    rng = np.random.default_rng(seed)
    a = (rng.standard_normal((m, rank)) @ rng.standard_normal((rank, n)) + noise * rng.standard_normal((m, n))).astype(dtype)
    return a, rng.standard_normal(m)


def _files(tmp_path, a, b, tag="d"):
    pa, pb = tmp_path / f"{tag}.a", tmp_path / f"{tag}.b"
    a.tofile(pa)
    np.asarray(b, dtype=np.float64).tofile(pb)
    return pa, pb


def _wait_gone(path, seconds=10.0):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if not os.path.exists(path):
            return True
        time.sleep(0.02)
    return False


def _fds(pid):
    return len(os.listdir(f"/proc/{pid}/fd"))


def _quiet_fds(rt, timeout=5.0):
    deadline = time.monotonic() + timeout
    while rt.status()["clients_now"] > 1 and time.monotonic() < deadline:
        time.sleep(0.01)
    return _fds(rt.info["pid"])


@pytest.fixture(scope="module")
def srv(tmp_path_factory):
    _server_exe()
    d = tmp_path_factory.mktemp("rt")
    path = str(d / "s.sock")
    rt = Runtime.start(path, threads=2)
    yield rt
    with contextlib.suppress(Exception):
        rt.shutdown()


def _spawn(tmp_path, *opts, name="x.sock"):
    path = str(tmp_path / name)
    p = subprocess.Popen([str(_server_exe()), "--socket", path, "--quiet", *opts], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    line = p.stdout.readline()
    assert line.startswith("listening"), f"server did not start: {line!r} {p.poll()}"
    return p, path


def _stop(p):
    if p.poll() is None:
        p.terminate()
        try:
            p.wait(timeout=10)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()
    for f in (p.stdout, p.stderr):
        if f:
            f.close()


def test_struct_sizes_match_the_header():
    names = {"qr_req_hdr": runtime._REQ_HDR, "qr_rep_hdr": runtime._REP_HDR, "qr_hello_req": runtime._HELLO_REQ, "qr_hello_rep": runtime._HELLO_REP,
             "qr_map_req": runtime._MAP_REQ, "qr_map_rep": runtime._MAP_REP, "qr_sampler_req": runtime._SAMPLER_REQ,
             "qr_sampler_rep": runtime._SAMPLER_REP, "qr_lookup_req": runtime._LOOKUP_REQ, "qr_lookup_rep": runtime._LOOKUP_REP,
             "qr_free_req": runtime._FREE_REQ, "qr_query_req": runtime._QUERY_REQ, "qr_query_rep": runtime._QUERY_REP,
             "qr_exact_req": runtime._EXACT_REQ, "qr_exact_rep": runtime._EXACT_REP, "qr_check_req": runtime._CHECK_REQ,
             "qr_check_rep": runtime._CHECK_REP, "qr_obj_info": runtime._OBJ_INFO, "qr_status_req": runtime._STATUS_REQ,
             "qr_status_rep": runtime._STATUS_REP, "qr_stream_req": runtime._STREAM_REQ, "qr_stream_rep": runtime._STREAM_REP,
             "qr_stream_free_req": runtime._STREAM_FREE_REQ, "qr_cancel_req": runtime._CANCEL_REQ, "qr_cancel_rep": runtime._CANCEL_REP}
    asserted = {m.group(1): int(m.group(2)) for m in re.finditer(r"sizeof\((qr_\w+)\)\s*==\s*(\d+)", HEADER.read_text())}
    assert set(asserted) == set(names), set(asserted) ^ set(names)
    for name, size in asserted.items():
        assert names[name].size == size, name


def test_constants_match_the_header():
    text = HEADER.read_text()
    consts = {k: int(v, 0) for k, v in re.findall(r"\b(QR_[A-Z_0-9]+)\s*=\s*(-?\d+)", text)}
    assert int(re.search(r"#define QR_PROTO_VERSION\s+(\d+)", text).group(1)) == runtime.PROTO_VERSION
    assert int(re.search(r"#define QR_MAGIC\s+(0x[0-9a-fA-F]+)u", text).group(1), 16) == runtime.MAGIC
    assert runtime.MAX_PAYLOAD == 64 << 10 and "(64u << 10)" in text
    ops = {k: v for k, v in consts.items() if k.startswith("QR_OP_")}
    py_ops = {"HELLO": runtime.OP_HELLO, "PING": runtime.OP_PING, "STATUS": runtime.OP_STATUS, "MAP": runtime.OP_MAP, "SAMPLER_NEW": runtime.OP_SAMPLER_NEW,
              "LOOKUP": runtime.OP_LOOKUP, "FREE": runtime.OP_FREE, "QUERY": runtime.OP_QUERY, "EXACT": runtime.OP_EXACT,
              "CHECK_EVAL": runtime.OP_CHECK_EVAL, "SHUTDOWN": runtime.OP_SHUTDOWN, "STREAM_NEW": runtime.OP_STREAM_NEW,
              "STREAM_FREE": runtime.OP_STREAM_FREE, "CANCEL": runtime.OP_CANCEL}
    assert {k[len("QR_OP_"):]: v for k, v in ops.items()} == py_ops
    errs = {v for k, v in consts.items() if k.startswith("QR_E_")}
    assert errs == set(runtime._STATUS_NAMES)
    assert (consts["QR_OBJ_MATRIX"], consts["QR_OBJ_BUFFER"], consts["QR_OBJ_SAMPLER"]) == (runtime.OBJ_MATRIX, runtime.OBJ_BUFFER, runtime.OBJ_SAMPLER)
    assert (consts["QR_Q_FUSED"], consts["QR_Q_PROFILE"], consts["QR_Q_STREAM"]) == (runtime.Q_FUSED, runtime.Q_PROFILE, runtime.Q_STREAM)
    assert consts["QR_F_FD"] == runtime.F_FD
    for macro, value in (("QR_MAX_STREAMS", runtime.MAX_STREAMS), ("QR_MAX_WEIGHT", runtime.MAX_WEIGHT), ("QR_MAX_OUTSTANDING", runtime.MAX_OUTSTANDING),
                         ("QR_CONTROL_RESERVE", runtime.CONTROL_RESERVE)):
        assert int(re.search(rf"#define {macro}\s+(\d+)", text).group(1)) == value, macro
    assert (consts["QR_E_BUSY"], consts["QR_E_CANCELLED"], consts["QR_E_DEADLINE"], consts["QR_E_STREAM"]) == (runtime.E_BUSY, runtime.E_CANCELLED,
                                                                                                                runtime.E_DEADLINE, runtime.E_STREAM)
    assert int(re.search(r"#define QR_STAGES\s+(\d+)", text).group(1)) == len(runtime.STAGES) == 8


def test_the_packaged_runtime_sources_are_the_c_directory_s(tmp_path):
    if not (ROOT / "c" / "src" / "qrt_server.c").exists():
        pytest.skip("the c/ directory is not part of this checkout")
    pkg = ROOT / "src" / "qernel" / "_native" / "core"
    for rel, copy in (("src/qrt_server.c", "src/qrt_server.c"), ("src/qrt_client.c", "src/qrt_client.c"), ("include/qernel_rt.h", "include/qernel_rt.h")):
        assert (ROOT / "c" / rel).read_bytes() == (pkg / copy).read_bytes(), f"{copy} differs: run `make -C c sync`"


@needs_core
@pytest.mark.parametrize(("dtype", "block"), [(np.float32, "auto"), (np.float32, 1), (np.float32, 64), (np.float64, "auto"), (np.float64, 1)])
def test_a_remote_query_is_bit_identical_to_the_in_process_core(srv, tmp_path, dtype, block):
    a, b = _data(30000, 18, dtype, 1)
    pa, pb = _files(tmp_path, a, b)
    am = np.memmap(pa, dtype=dtype, mode="r", shape=a.shape)
    bm = np.memmap(pb, dtype=np.float64, mode="r", shape=b.shape)
    local = core.CoreSampler(am, block_rows=block)
    with srv.map_matrix(am) as ma, srv.sampler(ma, block_rows=block) as s:
        assert s.info.block_rows == local.block_rows and _agree(s.fro_sq, local.fro_sq) and s.shape == a.shape
        for seed in (1, 2, 3):
            x, ck = s.query(bm, k=4, rows=1500, seed=seed)
            x0, ck0 = local.solve(np.asarray(bm), 4, 1500, core.make_rng(seed))
            assert _agree(x, x0), (dtype, block, seed)
            for f in ("spread", "spread_se", "rel_residual", "excess", "excess_se", "shrink", "splits", "val_draws", "method"):
                assert _agree(getattr(ck, f), getattr(ck0, f)), f
            assert _agree(ck.loss_sd, ck0.loss_sd)
            assert ck.trusted == ck0.trusted(0.01, 2.0, 0.03)
            assert _agree(ck.loss_upper, ck0.loss_upper(2.0))
            assert ck.rows_needed == ck0.rows_needed(1500, 0.01, 2.0, 1.25, 0.03)


@needs_core
def test_options_are_passed_through(srv, tmp_path):
    a, b = _data(20000, 14, np.float32, 2)
    pa, pb = _files(tmp_path, a, b)
    am = np.memmap(pa, dtype=np.float32, mode="r", shape=a.shape)
    local = core.Sampler(am)
    with srv.map_matrix(am) as ma, srv.sampler(ma, block_rows=1) as s:
        for kw in ({"ridge": 0.5}, {"solve_rows": 800}, {"val_rows": 3000}, {"method": "exact"}, {"method": "iterative"}, {"shrink": 6, "splits": 3},
                   {"fused": False}):
            x, ck = s.query(pb, k=4, rows=1000, seed=9, **kw)
            x0, c0, _ = local.query(b, 4, 1000, seed=9, block_rows=1, **kw)
            assert _agree(x, x0), kw
            assert _agree(ck.spread, c0.spread) and ck.val_draws == c0.val_draws, kw
        _, ck = s.query(pb, k=4, rows=1000, seed=9, profile=True)
        assert ck.stages is not None and set(ck.stages) == set(core.STAGES) and ck.stages["draw"] > 0 and ck.stages["gram"] > 0
        assert ck.exec_s > 0 and ck.queue_s >= 0


@needs_core
def test_the_exact_solve_matches_the_core(srv, tmp_path):
    a, b = _data(12000, 12, np.float64, 3)
    pa, pb = _files(tmp_path, a, b)
    with srv.map_matrix(pa, shape=a.shape, dtype=np.float64) as ma:
        for k, ridge in ((3, 0.0), (6, 0.1)):
            assert _agree(ma.exact(pb, k, ridge), core.solve_exact(a, b, k, ridge))


@needs_core
def test_a_matrix_view_with_an_offset_and_a_wider_stride(srv, tmp_path):
    a, b = _data(16000, 20, np.float32, 4)
    pa, _pb = _files(tmp_path, a, b)
    full = np.memmap(pa, dtype=np.float32, mode="r", shape=a.shape)
    for tag, view in {"rows": full[3000:], "cols": full[:, 2:14], "both": full[1234:15000, 5:17]}.items():
        bf = np.ascontiguousarray(b[: view.shape[0]])
        local = core.CoreSampler(view, block_rows=1)
        with srv.map_matrix(view) as ma, srv.sampler(ma, block_rows=1) as s:
            assert ma.shape == view.shape and ma.lda == 20
            x, _ = s.query(bf, 4, 900, seed=5)
            assert _agree(x, local.solve(bf, 4, 900, core.make_rng(5))[0]), tag
    part = np.memmap(pa, dtype=np.float32, mode="r", offset=4 * 20 * 7, shape=(5000, 20))
    local = core.CoreSampler(part, block_rows=1)
    with srv.map_matrix(part) as ma, srv.sampler(ma, block_rows=1) as s:
        bb = np.ascontiguousarray(b[:5000])
        assert _agree(s.query(bb, 4, 700, seed=6)[0], local.solve(bb, 4, 700, core.make_rng(6))[0])


@needs_core
def test_a_matrix_from_memory_is_the_same_as_one_from_a_file(srv, tmp_path):
    a, b = _data(9000, 10, np.float32, 5)
    pa, pb = _files(tmp_path, a, b)
    with srv.map_matrix(a) as m1, srv.map_matrix(pa, shape=a.shape, dtype=np.float32) as m2:
        info = {o["id"]: o for o in srv.status(1024)["list"]}
        assert not info[m1.id]["from_file"] and info[m2.id]["from_file"]
        with srv.sampler(m1) as s1, srv.sampler(m2, block_rows=1) as s2:
            assert s1.info.block_rows == 1 and s1.fro_sq == s2.fro_sq
            x1, _ = s1.query(pb, 3, 800, seed=2)
            x2, _ = s2.query(pb, 3, 800, seed=2)
            assert np.array_equal(x1, x2)


@needs_core
def test_every_kind_of_target_gives_the_same_answer(srv, tmp_path):
    a, b = _data(10000, 8, np.float32, 6)
    pa, pb = _files(tmp_path, a, b)
    bm = np.memmap(pb, dtype=np.float64, mode="r", shape=b.shape)
    with srv.map_matrix(pa, shape=a.shape, dtype=np.float32) as ma, srv.sampler(ma) as s:
        before = len(srv.status(1024)["list"])
        ref, _ = s.query(pb, 3, 600, seed=4)
        extra = srv.put(b)
        for target in (str(pb), pb, bm, b, extra, list(b)):
            x, _ = s.query(target, 3, 600, seed=4)
            assert np.array_equal(x, ref)
        assert len(srv.status(1024)["list"]) - before == 2
        extra.free()
        with pytest.raises(ValueError, match="entries"):
            s.query(b[:-1], 3, 600, seed=4)
        with srv.put(b[:-1]) as short, pytest.raises(ValueError, match="entries"):
            s.query(short, 3, 600, seed=4)


@needs_core
def test_stream_queries_draw_new_rows_and_a_seed_repeats(srv, tmp_path):
    a, b = _data(20000, 12, np.float32, 7)
    pa, pb = _files(tmp_path, a, b)
    with srv.map_matrix(pa, shape=a.shape, dtype=np.float32) as ma, srv.sampler(ma, block_rows=1) as s:
        xs = [s.query(pb, 3, 700)[0].copy() for _ in range(4)]
        assert all(not np.array_equal(xs[i], xs[j]) for i in range(4) for j in range(i))
        assert np.array_equal(s.query(pb, 3, 700, seed=1)[0], s.query(pb, 3, 700, seed=1)[0])
    with srv.map_matrix(pa, shape=a.shape, dtype=np.float32, name="stream-m") as ma, srv.sampler(ma, name="stream-s", block_rows=1) as s:
        with Runtime(srv.path) as other:
            s2 = other.lookup("stream-s")
            seen = [s.query(pb, 3, 700)[0].copy(), s2.query(pb, 3, 700)[0].copy(), s.query(pb, 3, 700)[0].copy(), s2.query(pb, 3, 700)[0].copy()]
        assert all(not np.array_equal(seen[i], seen[j]) for i in range(4) for j in range(i))


@needs_core
def test_names_lookup_and_ownership(srv, tmp_path):
    a, b = _data(5000, 8, np.float32, 8)
    pa, pb = _files(tmp_path, a, b)
    base = srv.status()
    with Runtime(srv.path) as c1:
        m = c1.map_matrix(pa, shape=a.shape, dtype=np.float32)
        s = c1.sampler(m, name="owned-sampler")
        c1.map_buffer(pb, length=len(b), name="owned-target")
        with pytest.raises(ServerError) as e:
            c1.sampler(m, name="owned-sampler")
        assert e.value.status == -5
        with pytest.raises(ServerError) as e:
            c1.map_buffer(pb, length=len(b), name="owned-target")
        assert e.value.status == -5
        with pytest.raises(ValueError, match="name"):
            c1.sampler(m, name="has space")
        with pytest.raises(ValueError, match="name"):
            c1.sampler(m, name="x" * 64)
        assert s.name == "owned-sampler"
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline and srv.status()["clients_now"] != base["clients_now"]:
        time.sleep(0.01)
    st = srv.status()
    names = {o["name"]: o for o in st["list"]}
    assert "owned-sampler" in names and "owned-target" in names
    assert st["bytes_mapped"] >= base["bytes_mapped"] + a.nbytes
    s2 = srv.lookup("owned-sampler")
    assert isinstance(s2, runtime.RemoteSampler) and s2.shape == a.shape
    assert isinstance(srv.lookup("owned-target"), runtime.RemoteBuffer)
    tb = srv.lookup("owned-target")
    x, ck = s2.query(tb, 3, 600, seed=3)
    assert x.shape == (8,) and ck.trusted in (True, False)
    s2.free()
    tb.free()
    st = srv.status()
    assert st["bytes_mapped"] == base["bytes_mapped"] and st["bytes_owned"] == base["bytes_owned"] and st["objects"] == base["objects"]
    with pytest.raises(ServerError) as e:
        srv.lookup("owned-sampler")
    assert e.value.status == -4


@needs_core
def test_a_matrix_stays_mapped_while_a_sampler_uses_it(srv, tmp_path):
    a, b = _data(5000, 8, np.float32, 9)
    pa, pb = _files(tmp_path, a, b)
    m = srv.map_matrix(pa, shape=a.shape, dtype=np.float32)
    s = srv.sampler(m, block_rows=1)
    ref, _ = s.query(pb, 3, 500, seed=1)
    m.free()
    with pytest.raises(ServerError) as e:
        srv.sampler(m)
    assert e.value.status == -4
    assert np.array_equal(s.query(pb, 3, 500, seed=1)[0], ref)
    before = srv.status()["bytes_mapped"]
    s.free()
    assert srv.status()["bytes_mapped"] == before - a.nbytes


@needs_core
def test_errors_are_replies_and_the_connection_goes_on(srv, tmp_path):
    a, b = _data(6000, 8, np.float32, 10)
    pa, pb = _files(tmp_path, a, b)
    with srv.map_matrix(pa, shape=a.shape, dtype=np.float32) as ma, srv.sampler(ma, block_rows=1) as s:
        def status_of(fn):
            with pytest.raises(ServerError) as e:
                fn()
            return e.value.status

        assert status_of(lambda: s.query(pb, k=0, rows=100)) == -3
        assert status_of(lambda: s.query(pb, k=9, rows=100)) == -3
        assert status_of(lambda: s.query(pb, k=3, rows=0)) == -3
        assert status_of(lambda: s.query(pb, k=3, rows=100, ridge=-1.0)) == -3
        assert status_of(lambda: s.query(pb, k=3, rows=100, ridge=float("nan"))) == -3
        assert status_of(lambda: srv._call(runtime.OP_QUERY, runtime._QUERY_REQ.pack(999, 998, 3, 100, 0, 0, 0, 0, 0.0, 0, 1, 0, 0.01, 2.0, 0.03, 1.25))) == -4
        assert status_of(lambda: srv._call(runtime.OP_FREE, runtime._FREE_REQ.pack(10**9))) == -4
        assert status_of(lambda: srv.map_matrix("/nonexistent", shape=(3, 3), dtype=np.float32)) == -8
        assert status_of(lambda: srv.map_matrix(str(tmp_path), shape=(3, 3), dtype=np.float32)) == -8
        assert status_of(lambda: srv.map_matrix(pa, shape=(10**6, 8), dtype=np.float32)) == -8
        assert status_of(lambda: srv._call(99, b"")) == -11
        assert status_of(lambda: srv._call(runtime.OP_HELLO, runtime._HELLO_REQ.pack(7, 0))) == -12
        zeros = np.zeros((10, 4), dtype=np.float64)
        with srv.map_matrix(zeros) as mz:
            e = pytest.raises(ServerError, srv.sampler, mz).value
            assert e.status == -9 and e.qn_status == -5
        assert srv.ping() > 0
        x, _ = s.query(pb, 3, 500, seed=1)
        assert x.shape == (8,)


@needs_core
def test_a_file_that_shrinks_is_an_error_not_a_crash(srv, tmp_path):
    a, b = _data(8000, 8, np.float32, 11)
    pa, pb = _files(tmp_path, a, b, "shrink")
    with srv.map_matrix(pa, shape=a.shape, dtype=np.float32) as ma, srv.sampler(ma, block_rows=1) as s:
        s.query(pb, 3, 500, seed=1)
        pid = srv.info["pid"]
        os.truncate(pa, a.nbytes // 2)
        with pytest.raises(ServerError) as e:
            s.query(pb, 3, 500, seed=1)
        assert e.value.status == -8 and "shorter" in str(e.value)
        with pytest.raises(ServerError) as e:
            ma.exact(pb, 3)
        assert e.value.status == -8
        with pytest.raises(ServerError) as e:
            srv.sampler(ma)
        assert e.value.status == -8
        os.truncate(pb, 16)
        with pytest.raises(ServerError) as e:
            s.query(pb, 3, 500, seed=1)
        assert e.value.status == -8
        assert srv.ping() > 0 and os.path.exists(f"/proc/{pid}")


@needs_core
def test_the_memfd_route_demands_a_seal_against_shrinking(srv):
    fd = os.memfd_create("t", os.MFD_CLOEXEC | os.MFD_ALLOW_SEALING)
    try:
        os.write(fd, np.arange(8, dtype=np.float64).tobytes())
        with pytest.raises(ServerError) as e:
            srv._map(runtime.OBJ_BUFFER, 1, 8, 1, 1, 0, None, None, fd)
        assert e.value.status == -8 and "SEAL_SHRINK" in str(e.value)
    finally:
        os.close(fd)
    buf = srv.map_buffer(np.arange(8, dtype=np.float64))
    assert buf.length == 8
    buf.free()


@needs_core
def test_status_counts_what_happened(srv, tmp_path):
    a, b = _data(4000, 6, np.float32, 12)
    pa, pb = _files(tmp_path, a, b)
    before = srv.status()
    with srv.map_matrix(pa, shape=a.shape, dtype=np.float32) as ma, srv.sampler(ma) as s:
        s.query(pb, 3, 400, seed=1)
        s.query(pb, 3, 400)
        ma.exact(pb, 3)
        after = srv.status()
    assert (after["queries"] - before["queries"], after["builds"] - before["builds"], after["exacts"] - before["exacts"]) == (2, 1, 1)
    assert after["busy_s"] > before["busy_s"] and after["uptime_s"] > before["uptime_s"] and after["threads"] == 2 and after["proto"] == runtime.PROTO_VERSION == 2
    assert len(srv.status(max_list=1)["list"]) <= 1


def test_the_command_line_status_and_binary(srv, capsys):
    assert runtime.main(["status", "--socket", srv.path]) == 0
    out = capsys.readouterr().out
    assert "queries" in out and "threads" in out
    assert runtime.main(["binary"]) == 0 and Path(capsys.readouterr().out.strip()).exists()
    assert runtime.main(["status", "--socket", srv.path + ".nope"]) == 1


@needs_core
def test_many_clients_get_the_answers_a_single_client_would(srv, tmp_path):
    a, b = _data(25000, 16, np.float32, 13)
    pa, pb = _files(tmp_path, a, b)
    with srv.map_matrix(pa, shape=a.shape, dtype=np.float32, name="mc-m") as ma, srv.sampler(ma, name="mc-s") as s:
        want = {seed: s.query(pb, 4, 1200, seed=seed)[0].copy() for seed in range(12)}
        errors, waits = [], []

        def worker(offset):
            try:
                with Runtime(srv.path) as c:
                    smp = c.lookup("mc-s")
                    for i in range(12):
                        seed = (i + offset) % 12
                        x, ck = smp.query(pb, 4, 1200, seed=seed)
                        waits.append(ck.queue_s)
                        if not np.array_equal(x, want[seed]):
                            errors.append((offset, seed))
            except Exception as e:
                errors.append(repr(e))

        threads = [threading.Thread(target=worker, args=(t,)) for t in range(6)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(60)
        assert not errors, errors[:3]
        assert len(waits) == 72 and max(waits) > 0


@needs_core
def test_threads_may_share_one_connection(srv, tmp_path):
    a, b = _data(10000, 10, np.float32, 14)
    pa, pb = _files(tmp_path, a, b)
    with srv.map_matrix(pa, shape=a.shape, dtype=np.float32) as ma, srv.sampler(ma) as s:
        want = {seed: s.query(pb, 3, 600, seed=seed)[0].copy() for seed in range(5)}
        bad = []

        def go(seed):
            for _ in range(10):
                if not np.array_equal(s.query(pb, 3, 600, seed=seed)[0], want[seed]):
                    bad.append(seed)

        ts = [threading.Thread(target=go, args=(i,)) for i in range(5)]
        for t in ts:
            t.start()
        for t in ts:
            t.join(60)
        assert not bad


def _raw(srv):
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.settimeout(10)
    s.connect(srv.path)
    return s


def _hdr(op, ln=0, flags=0, seq=1, magic=runtime.MAGIC, stream=0, deadline_ms=0):
    return struct.pack("<IHHIIII", magic, op, flags, ln, seq, stream, deadline_ms)


def _read_reply(s):
    h = b""
    while len(h) < 24:
        c = s.recv(24 - len(h))
        if not c:
            return None
        h += c
    _magic, op, _f, ln, seq, status, qn = struct.unpack("<IHHIIii", h)
    body = b""
    while len(body) < ln:
        c = s.recv(ln - len(body))
        if not c:
            return None
        body += c
    return op, seq, status, qn, body


def _closed(s):
    s.settimeout(5)
    try:
        return s.recv(1) == b""
    except ConnectionResetError:
        return True


def test_bad_magic_oversize_and_truncation_close_only_that_connection(srv):
    pid = srv.info["pid"]
    for frame in (_hdr(runtime.OP_PING, magic=0xDEADBEEF), _hdr(runtime.OP_PING, ln=runtime.MAX_PAYLOAD + 1), _hdr(runtime.OP_PING, ln=0xFFFFFFFF)):
        s = _raw(srv)
        s.sendall(frame)
        assert _closed(s)
        s.close()
        assert srv.ping() > 0
    s = _raw(srv)
    s.sendall(_hdr(runtime.OP_LOOKUP, ln=100) + b"abc")
    s.close()
    s = _raw(srv)
    s.sendall(_hdr(runtime.OP_PING)[:7])
    s.close()
    assert srv.ping() > 0 and os.path.exists(f"/proc/{pid}")


def test_unknown_operations_and_inconsistent_lengths_are_replies(srv):
    s = _raw(srv)
    for op, payload, want in ((0, b"", -11), (200, b"xx", -11), (runtime.OP_QUERY, b"short", -2), (runtime.OP_MAP, b"\0" * 10, -2),
                              (runtime.OP_LOOKUP, struct.pack("<II", 500, 0), -3), (runtime.OP_SAMPLER_NEW, b"", -2), (runtime.OP_FREE, b"", -2),
                              (runtime.OP_STATUS, b"", -2), (runtime.OP_EXACT, b"1", -2), (runtime.OP_CHECK_EVAL, b"1", -2), (runtime.OP_HELLO, b"", -2)):
        s.sendall(_hdr(op, len(payload), seq=op + 1) + payload)
        r = _read_reply(s)
        assert r is not None and r[2] == want, (op, r)
    s.sendall(_hdr(runtime.OP_PING, seq=77))
    assert _read_reply(s)[:3] == (runtime.OP_PING, 77, 0)
    s.close()


def test_descriptors_are_handled_and_never_leaked(srv):
    base = _quiet_fds(srv)
    r_fd, w_fd = os.pipe()
    try:
        s = _raw(srv)
        for i in range(60):
            socket.send_fds(s, [_hdr(runtime.OP_PING, seq=i + 1)], [r_fd])
            assert _read_reply(s)[2] == 0
        socket.send_fds(s, [_hdr(runtime.OP_PING, flags=runtime.F_FD, seq=100)], [r_fd])
        assert _read_reply(s)[2] == -2
        m = runtime._MAP_REQ.pack(runtime.OBJ_BUFFER, 1, 4, 1, 1, 0, 0, 0)
        s.sendall(_hdr(runtime.OP_MAP, len(m), flags=runtime.F_FD, seq=101) + m)
        assert _read_reply(s)[2] == -2
        socket.send_fds(s, [_hdr(runtime.OP_MAP, len(m), flags=runtime.F_FD, seq=102) + m], [r_fd])
        assert _read_reply(s)[2] == -8
        s.close()
        s = _raw(srv)
        socket.send_fds(s, [_hdr(runtime.OP_PING)], [r_fd] * 6)
        assert _closed(s)
        s.close()
        assert srv.ping() > 0
    finally:
        os.close(r_fd)
        os.close(w_fd)
    assert _quiet_fds(srv) == base


def test_a_flood_of_pipelined_requests_is_answered_in_order(srv):
    s = _raw(srv)
    n = 3000
    s.sendall(b"".join(_hdr(runtime.OP_PING, seq=i + 1) for i in range(n)))
    for i in range(n):
        r = _read_reply(s)
        assert r is not None and r[1] == i + 1 and r[2] == 0
    s.close()


def test_random_garbage_never_takes_the_server_down(srv):
    pid = srv.info["pid"]
    base = _quiet_fds(srv)
    rng = random.Random(1234)
    for i in range(150):
        s = _raw(srv)
        s.settimeout(0.3)
        if i % 3 == 0:
            s.sendall(bytes(rng.randrange(256) for _ in range(rng.randrange(1, 200))))
        else:
            payload = bytes(rng.randrange(256) for _ in range(rng.randrange(0, 300)))
            op = rng.choice([*(o for o in range(16) if o != runtime.OP_SHUTDOWN), 200, 65535])
            s.sendall(_hdr(op, len(payload), flags=rng.choice([0, 0, 1]), seq=i) + payload)
            with contextlib.suppress(OSError):
                s.recv(4096)
        s.close()
    assert srv.ping() > 0 and os.path.exists(f"/proc/{pid}")
    assert _quiet_fds(srv) <= base + 1


@needs_core
def test_map_and_free_in_a_loop_does_not_leak(srv, tmp_path):
    a, b = _data(500, 4, np.float32, 15)
    pa, _pb = _files(tmp_path, a, b)
    before, fds = srv.status(), _quiet_fds(srv)
    for _ in range(300):
        m = srv.map_matrix(pa, shape=a.shape, dtype=np.float32)
        s = srv.sampler(m)
        s.query(b, 2, 100, seed=1)
        s.free()
        m.free()
    for _ in range(100):
        srv.map_buffer(b).free()
    after = srv.status()
    assert after["objects"] == before["objects"] and after["bytes_mapped"] == before["bytes_mapped"] and after["bytes_owned"] == before["bytes_owned"]
    assert _quiet_fds(srv) == fds


def test_start_uses_a_server_that_is_already_there(srv):
    with Runtime.start(srv.path) as again:
        assert again.server_pid is None and again.info["pid"] == srv.info["pid"]


def test_a_second_server_on_the_same_socket_refuses_to_start(tmp_path):
    p, path = _spawn(tmp_path)
    try:
        q = subprocess.run([str(_server_exe()), "--socket", path, "--quiet"], capture_output=True, text=True, timeout=30, check=False)
        assert q.returncode == 1 and "another server" in q.stderr
        with Runtime(path) as rt:
            assert rt.ping() > 0
    finally:
        _stop(p)


def test_a_dead_servers_socket_is_taken_over(tmp_path):
    p, path = _spawn(tmp_path)
    p.kill()
    p.wait()
    assert os.path.exists(path)
    for f in (p.stdout, p.stderr):
        f.close()
    with Runtime.start(path) as rt:
        assert rt.server_pid is not None and rt.ping() > 0
        rt.shutdown()
    assert _wait_gone(path)


def test_sigterm_stops_cleanly_and_removes_the_socket(tmp_path):
    p, path = _spawn(tmp_path)
    with Runtime(path) as rt:
        assert rt.ping() > 0
        os.kill(p.pid, signal.SIGTERM)
        assert p.wait(timeout=10) == 0
    assert _wait_gone(path)
    p.stdout.close()
    p.stderr.close()


def test_shutdown_op_answers_then_exits(tmp_path):
    p, path = _spawn(tmp_path)
    with Runtime(path) as rt:
        rt.shutdown()
    assert p.wait(timeout=10) == 0 and _wait_gone(path)
    p.stdout.close()
    p.stderr.close()


def test_idle_exit_waits_for_the_last_client(tmp_path):
    p, path = _spawn(tmp_path, "--idle-exit", "0.6")
    try:
        with Runtime(path) as rt:
            time.sleep(1.5)
            assert p.poll() is None and rt.ping() > 0
        assert p.wait(timeout=10) == 0
        assert _wait_gone(path)
    finally:
        _stop(p)


def test_max_clients_is_enforced(tmp_path):
    p, path = _spawn(tmp_path, "--max-clients", "2")
    try:
        with Runtime(path) as a, Runtime(path) as b:
            assert a.ping() > 0 and b.ping() > 0
            with pytest.raises((ConnectionError, runtime.RuntimeUnavailable, OSError)):
                Runtime(path)
            b.close()
            time.sleep(0.2)
            with Runtime(path) as c:
                assert c.ping() > 0
    finally:
        _stop(p)


@needs_core
def test_the_byte_limit_refuses_a_sampler_and_frees_its_room(tmp_path):
    a, b = _data(20000, 6, np.float32, 16)
    pa, _pb = _files(tmp_path, a, b)
    p, path = _spawn(tmp_path, "--max-bytes", "700000")
    try:
        with Runtime(path) as rt:
            assert rt.info["max_bytes"] == 700000
            m = rt.map_matrix(pa, shape=a.shape, dtype=np.float32)
            s1 = rt.sampler(m, block_rows=1)
            s2 = rt.sampler(m, block_rows=1)
            with pytest.raises(ServerError) as e:
                rt.sampler(m, block_rows=1)
            assert e.value.status == -7 and "limit" in str(e.value)
            with pytest.raises(ServerError) as e:
                rt.sampler(m)
            assert e.value.status == -7
            s1.free()
            s3 = rt.sampler(m, block_rows=1)
            assert rt.status()["bytes_owned"] == 640000
            s2.free()
            s3.free()
            assert rt.status()["bytes_owned"] == 0
    finally:
        _stop(p)


@needs_core
def test_the_query_size_limit_refuses_what_would_not_fit(tmp_path):
    a, b = _data(20000, 16, np.float32, 17)
    pa, pb = _files(tmp_path, a, b)
    p, path = _spawn(tmp_path, "--max-query-bytes", "1M")
    try:
        with Runtime(path) as rt, rt.map_matrix(pa, shape=a.shape, dtype=np.float32) as m, rt.sampler(m, block_rows=1) as s:
            s.query(pb, 3, 500, seed=1)
            with pytest.raises(ServerError) as e:
                s.query(pb, 3, 5000, seed=1)
            assert e.value.status == -7 and "limit" in str(e.value)
            assert rt.ping() > 0
    finally:
        _stop(p)


def test_a_server_of_another_user_is_not_talked_to(tmp_path, monkeypatch):
    p, path = _spawn(tmp_path)
    try:
        monkeypatch.setattr(os, "geteuid", lambda: os.getuid() + 1)
        with pytest.raises(runtime.RuntimeUnavailable, match="another user"):
            Runtime(path)
    finally:
        monkeypatch.undo()
        _stop(p)


def test_a_missing_server_is_reported_as_unavailable(tmp_path):
    with pytest.raises(runtime.RuntimeUnavailable, match="no qernel-runtime"):
        Runtime(str(tmp_path / "nothing.sock"))
