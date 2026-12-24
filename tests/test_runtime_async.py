from __future__ import annotations

import asyncio
import concurrent.futures as cf
import contextlib
import itertools
import os
import signal
import socket
import struct
import sys
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from qernel import runtime
from qernel.runtime import DeadlineExceeded, Runtime, ServerError

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="the runtime needs Linux")

M, N = 400_000, 24
BLOCKER_ROWS = (400_000, 800_000, 1_600_000)


@pytest.fixture(scope="module")
def fx(tmp_path_factory):
    try:
        runtime.server_binary()
    except runtime.RuntimeUnavailable as e:
        pytest.skip(f"cannot build qernel-runtime: {e}")
    d = tmp_path_factory.mktemp("rta")
    rng = np.random.default_rng(5)
    a = (rng.standard_normal((M, 4)) @ rng.standard_normal((4, N)) + 0.02 * rng.standard_normal((M, N))).astype(np.float32)
    b = rng.standard_normal(M)
    a.tofile(d / "a.f32")
    b.tofile(d / "b.f64")
    rt = Runtime.start(str(d / "s.sock"), threads=2)
    m = rt.map_matrix(d / "a.f32", shape=(M, N), dtype=np.float32)
    rt.sampler(m, name="afx")
    rt.map_buffer(d / "b.f64", length=M, name="afx-b")
    yield SimpleNamespace(rt=rt, path=rt.path, b=b)
    with contextlib.suppress(Exception):
        rt.shutdown()


@contextlib.contextmanager
def client(fx):
    with Runtime(fx.path) as c:
        yield c, c.lookup("afx"), c.lookup("afx-b")


def _blocker(s, b, attempt, stream=None):
    f = s.query_async(b, 8, BLOCKER_ROWS[attempt], seed=7, stream=stream)
    time.sleep(0.01)
    return f


def _q(s, b, i, **kw):
    return s.query_async(b, 5, kw.pop("rows", 600), seed=i, **kw)


def _lag(events, n0, n1, w0=1.0, w1=1.0):
    v, w, cnt, maxj, worst = [0.0, 0.0], (w0, w1), [0, 0], 0.0, 0.0
    for _start, exec_s, who in sorted(events):
        if cnt[0] >= n0 or cnt[1] >= n1:
            break
        d = exec_s / w[who]
        v[who] += d
        cnt[who] += 1
        maxj = max(maxj, d)
        worst = max(worst, abs(v[0] - v[1]))
    return worst, maxj * 1.02 + 2e-6


def test_async_answers_are_the_synchronous_answers(fx):
    with client(fx) as (c, s, b):
        st = c.stream()
        futs = [_q(s, b, 100 + i, stream=st) for i in range(70)]
        got = [f.result(60) for f in futs]
        for i, (x, ck) in enumerate(got):
            x2, ck2 = s.query(b, 5, 600, seed=100 + i)
            assert np.array_equal(x, x2) and ck.trusted == ck2.trusted
        starts = [ck.start_s for _x, ck in got]
        assert all(a < b_ for a, b_ in itertools.pairwise(starts)), "a stream's requests run in the order they were sent"
        assert all(ck.exec_s > 0 and ck.queue_s >= 0 for _x, ck in got)
        st.free()


def test_streams_keep_their_order_and_replies_are_matched_by_sequence(fx):
    with client(fx) as (c, s, b), c.stream(1) as sa, c.stream(4) as sb:
        fa, fb = [], []
        for i in range(24):
            fa.append(_q(s, b, 200 + i, stream=sa, rows=300 + 40 * (i % 5)))
            fb.append(_q(s, b, 300 + i, stream=sb, rows=300 + 40 * (i % 3)))
        for name, futs, base, rows in (("a", fa, 200, lambda i: 300 + 40 * (i % 5)), ("b", fb, 300, lambda i: 300 + 40 * (i % 3))):
            got = [f.result(60) for f in futs]
            starts = [ck.start_s for _x, ck in got]
            assert starts == sorted(starts), f"stream {name} ran out of order"
            for i, (x, _ck) in enumerate(got):
                assert np.array_equal(x, s.query(b, 5, rows(i), seed=base + i)[0]), f"stream {name} #{i} got another request's answer"
        done = list(cf.as_completed(fa + fb, timeout=5))
        assert len(done) == 48


def test_the_outstanding_limit_makes_a_submit_wait(fx):
    with client(fx) as (c, s, b):
        blk = s.query_async(b, 8, BLOCKER_ROWS[2], seed=7)
        futs = [blk]
        sent = threading.Event()

        def submit_many():
            futs.extend(_q(s, b, i) for i in range(runtime.MAX_OUTSTANDING + 5))
            sent.set()

        t = threading.Thread(target=submit_many)
        t.start()
        time.sleep(0.04)
        in_flight = len(c._pending)
        waiting = t.is_alive() and not sent.is_set()
        t.join(60)
        for f in futs:
            assert f.result(60)
        assert sent.is_set() and len(futs) == runtime.MAX_OUTSTANDING + 6
        assert waiting and in_flight == runtime.MAX_OUTSTANDING, (waiting, in_flight)
        assert c._slots._value == runtime.MAX_OUTSTANDING, "every slot is given back"


def test_threads_may_launch_and_wait_on_one_connection(fx):
    with client(fx) as (_c, s, b):
        errors, out = [], {}

        def work(t):
            try:
                if t % 2:
                    futs = [(i, _q(s, b, 1000 + 20 * t + i)) for i in range(15)]
                    for i, f in futs:
                        out[(t, i)] = f.result(60)[0]
                else:
                    for i in range(15):
                        out[(t, i)] = s.query(b, 5, 600, seed=1000 + 20 * t + i)[0]
            except BaseException as e:
                errors.append(e)

        threads = [threading.Thread(target=work, args=(t,)) for t in range(6)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(120)
        assert not errors and len(out) == 90
        for (t, i), x in out.items():
            assert np.array_equal(x, s.query(b, 5, 600, seed=1000 + 20 * t + i)[0])


def test_blocking_calls_need_no_thread_until_the_first_async_request(fx):
    with client(fx) as (c, s, b):
        c.ping()
        s.query(b, 5, 600, seed=1)
        assert c._reader is None, "no reader thread for a program that only makes blocking calls"
        _q(s, b, 2).result(60)
        reader = c._reader
        assert reader is not None and reader.is_alive()
        assert c.ping() > 0 and c.status()["clients_now"] >= 1
        c.close()
        assert not reader.is_alive() and c._sock is None
        c.close()
        with pytest.raises(ConnectionError):
            c.ping()


def test_the_constructor_timeout_still_limits_a_blocking_call_after_the_reader_starts(fx):
    with Runtime(fx.path, timeout=0.02) as c:
        s, b = c.lookup("afx"), c.lookup("afx-b")
        _q(s, b, 1).result(60)
        blk = s.query_async(b, 8, BLOCKER_ROWS[2], seed=7)
        with pytest.raises(TimeoutError):
            c.ping()
        blk.result(60)
        assert c.ping() > 0


def test_a_waiting_request_can_be_cancelled(fx):
    with client(fx) as (c, s, b):
        st = c.stream()
        before = c.status()["jobs_cancelled"]
        for attempt in range(3):
            blk = _blocker(s, b, attempt)
            victim = _q(s, b, 2, stream=st)
            if victim.cancel():
                break
            blk.result(60)
            victim.result(60)
        else:
            pytest.fail("the request always began before it could be cancelled")
        assert victim.cancelled() and victim.done()
        with pytest.raises(cf.CancelledError):
            victim.result()
        done, _ = cf.wait([victim], timeout=1)
        assert done, "wait() sees a request the server cancelled"
        blk.result(60)
        assert c.status()["jobs_cancelled"] == before + 1
        ok = _q(s, b, 3)
        ok.result(60)
        assert ok.cancel() is False and not ok.cancelled(), "a request that has run cannot be cancelled"
        assert s.query(b, 5, 600, seed=4)[0].shape == (N,), "the connection goes on"
        st.free()


def test_a_whole_window_can_be_cancelled_at_once(fx):
    n = runtime.MAX_OUTSTANDING - 1
    with client(fx) as (c, s, b), c.stream() as st:
        for attempt in range(3):
            blk = _blocker(s, b, attempt)
            futs = [_q(s, b, i, stream=st) for i in range(n)]
            t0 = time.perf_counter()
            answers = [f.cancel_nowait() for f in futs]
            sent_s = time.perf_counter() - t0
            replied = [a.result(60) for a in answers]
            rblk = blk.result(60)[1]
            if sent_s + 0.01 >= rblk.exec_s:
                continue
            assert all(replied) and all(f.cancelled() for f in futs), f"{sum(replied)} of {n} were cancelled"
            break
        else:
            pytest.fail("the blocker never outlasted the cancels")


def test_cancel_nowait_returns_at_once_and_the_future_is_cancelled_when_the_server_answers(fx):
    with client(fx) as (_c, s, b):
        for attempt in range(3):
            blk = _blocker(s, b, attempt)
            victim = _q(s, b, 2)
            t0 = time.perf_counter()
            answer = victim.cancel_nowait()
            took = time.perf_counter() - t0
            assert answer is not None and took < 0.02, "cancel_nowait does not wait for the executor"
            if answer.result(60):
                break
            blk.result(60)
        else:
            pytest.fail("the request always began before it could be cancelled")
        assert victim.cancelled()
        blk.result(60)
        assert victim.cancel_nowait() is None, "nothing to cancel once it is done"


def test_a_late_request_is_dropped_by_its_deadline(fx):
    with client(fx) as (c, s, b), c.stream() as st:
        before = c.status()["jobs_expired"]
        for attempt in range(3):
            blk = _blocker(s, b, attempt)
            victim = _q(s, b, 2, stream=st, deadline=0.002)
            try:
                victim.result(60)
            except DeadlineExceeded as e:
                err = e
                break
            blk.result(60)
        else:
            pytest.fail("the request always ran inside its deadline")
        assert isinstance(err, ServerError) and isinstance(err, TimeoutError) and err.status == runtime.E_DEADLINE
        blk.result(60)
        assert c.status()["jobs_expired"] == before + 1
        x, _ck = s.query(b, 5, 600, seed=3, deadline=30)
        assert np.array_equal(x, s.query(b, 5, 600, seed=3)[0])
        assert c.ping() > 0


def test_deadlines_are_rounded_up_to_a_millisecond_and_checked():
    assert runtime._deadline_ms(None) == 0 and runtime._deadline_ms(0) == 0
    assert runtime._deadline_ms(0.0004) == 1 and runtime._deadline_ms(0.0011) == 2 and runtime._deadline_ms(1.5) == 1500
    assert runtime._deadline_ms(1e12) == 0xFFFFFFFF
    for bad in (-1, float("nan")):
        with pytest.raises(ValueError, match="deadline"):
            runtime._deadline_ms(bad)


@pytest.mark.parametrize(("wa", "wb"), [(3, 1), (1, 1), (2, 5)])
def test_stream_weights_split_the_executor_time(fx, wa, wb):
    n = 12
    with client(fx) as (c, s, b), c.stream(wa) as sa, c.stream(wb) as sb:
        for attempt in range(3):
            t0 = time.perf_counter()
            blk = _blocker(s, b, attempt)
            fa, fb = [], []
            for i in range(n):
                fa.append(_q(s, b, 10 + i, stream=sa, rows=1500))
                fb.append(_q(s, b, 50 + i, stream=sb, rows=1500))
            submit_s = time.perf_counter() - t0
            ra, rb, rblk = [f.result(60)[1] for f in fa], [f.result(60)[1] for f in fb], blk.result(60)[1]
            held = all(ck.start_s > rblk.start_s for ck in ra + rb) and submit_s + 0.002 < rblk.exec_s
            if not held:
                continue
            events = [(ck.start_s, ck.exec_s, 0) for ck in ra] + [(ck.start_s, ck.exec_s, 1) for ck in rb]
            worst, allowed = _lag(events, n, n, wa, wb)
            assert worst <= allowed, f"shares drifted by {worst * 1e6:.0f} us; one request is at most {allowed * 1e6:.0f} us"
            break
        else:
            pytest.fail("the blocker never held both streams back")


def test_connections_share_the_executor_evenly_whoever_asks_first(fx):
    n = 10
    with client(fx) as (_c0, s0, b0), client(fx) as (_c1, s1, b1), client(fx) as (_c2, s2, b2):
        for attempt in range(3):
            t0 = time.perf_counter()
            blk = _blocker(s0, b0, attempt)
            f1 = [_q(s1, b1, 10 + i, rows=1500) for i in range(n)]
            f2 = [_q(s2, b2, 60 + i, rows=1500) for i in range(n)]
            submit_s = time.perf_counter() - t0
            r1, r2, rblk = [f.result(60)[1] for f in f1], [f.result(60)[1] for f in f2], blk.result(60)[1]
            if not (all(ck.start_s > rblk.start_s for ck in r1 + r2) and submit_s + 0.002 < rblk.exec_s):
                continue
            events = [(ck.start_s, ck.exec_s, 0) for ck in r1] + [(ck.start_s, ck.exec_s, 1) for ck in r2]
            worst, allowed = _lag(events, n, n)
            assert worst <= allowed, f"the two clients' shares drifted by {worst * 1e6:.0f} us; one request is at most {allowed * 1e6:.0f} us"
            break
        else:
            pytest.fail("the blocker never held both connections back")


def test_a_newcomer_gets_no_credit_for_time_it_was_not_there(fx):
    n = 10
    with client(fx) as (_ca, sa, ba), client(fx) as (_c0, s0, b0), client(fx) as (_cb, sb, bb):
        for attempt in range(3):
            for i in range(40):
                sa.query(ba, 5, 1500, seed=i)
            t0 = time.perf_counter()
            blk = _blocker(s0, b0, attempt)
            fa = [_q(sa, ba, 10 + i, rows=1500) for i in range(n)]
            fb = [_q(sb, bb, 60 + i, rows=1500) for i in range(n)]
            submit_s = time.perf_counter() - t0
            ra, rb, rblk = [f.result(60)[1] for f in fa], [f.result(60)[1] for f in fb], blk.result(60)[1]
            if not (all(ck.start_s > rblk.start_s for ck in ra + rb) and submit_s + 0.002 < rblk.exec_s):
                continue
            events = [(ck.start_s, ck.exec_s, 0) for ck in ra] + [(ck.start_s, ck.exec_s, 1) for ck in rb]
            worst, allowed = _lag(events, n, n)
            assert worst <= 2.5 * allowed, f"the newcomer ran ahead by {worst * 1e3:.1f} ms (one request is at most {allowed * 1e3:.1f} ms)"
            break
        else:
            pytest.fail("the blocker never held both connections back")


def test_a_new_stream_gets_no_credit_for_time_it_was_not_there(fx):
    n = 10
    with client(fx) as (c, s, b), c.stream() as sa, c.stream() as sb:
        for attempt in range(3):
            for i in range(40):
                s.query(b, 5, 1500, seed=i, stream=sa)
            t0 = time.perf_counter()
            blk = _blocker(s, b, attempt)
            fa = [_q(s, b, 10 + i, stream=sa, rows=1500) for i in range(n)]
            fb = [_q(s, b, 60 + i, stream=sb, rows=1500) for i in range(n)]
            submit_s = time.perf_counter() - t0
            ra, rb, rblk = [f.result(60)[1] for f in fa], [f.result(60)[1] for f in fb], blk.result(60)[1]
            if not (all(ck.start_s > rblk.start_s for ck in ra + rb) and submit_s + 0.002 < rblk.exec_s):
                continue
            events = [(ck.start_s, ck.exec_s, 0) for ck in ra] + [(ck.start_s, ck.exec_s, 1) for ck in rb]
            worst, allowed = _lag(events, n, n)
            assert worst <= 2.5 * allowed, f"the new stream ran ahead by {worst * 1e3:.1f} ms (one request is at most {allowed * 1e3:.1f} ms)"
            break
        else:
            pytest.fail("the blocker never held both streams back")


def test_closing_a_connection_fails_what_is_in_flight_and_the_server_drops_what_has_not_started(fx):
    before = fx.rt.status()
    c = Runtime(fx.path)
    s, b = c.lookup("afx"), c.lookup("afx-b")
    blk = s.query_async(b, 8, BLOCKER_ROWS[1], seed=7)
    time.sleep(0.01)
    futs = [_q(s, b, i) for i in range(10)]
    c.close()
    outcomes = []
    for f in [blk, *futs]:
        try:
            f.result(10)
            outcomes.append("ran")
        except ConnectionError:
            outcomes.append("failed")
    assert "failed" in outcomes and all(f.done() for f in [blk, *futs])
    with pytest.raises(ConnectionError):
        s.query(b, 5, 600, seed=1)
    end = time.monotonic() + 10
    while time.monotonic() < end and fx.rt.status()["jobs_discarded"] < before["jobs_discarded"] + 1:
        time.sleep(0.02)
    assert fx.rt.status()["jobs_discarded"] >= before["jobs_discarded"] + 1, "queued work of a client that left is dropped, not run"
    assert fx.rt.ping() > 0


def test_requests_in_flight_fail_when_the_server_dies(tmp_path):
    rng = np.random.default_rng(3)
    a = rng.standard_normal((20_000, N)).astype(np.float32)
    a.tofile(tmp_path / "a.f32")
    rng.standard_normal(20_000).tofile(tmp_path / "b.f64")
    rt = Runtime.start(str(tmp_path / "d.sock"), threads=2)
    try:
        s = rt.sampler(rt.map_matrix(tmp_path / "a.f32", shape=a.shape, dtype=np.float32))
        b = rt.map_buffer(tmp_path / "b.f64", length=20_000)
        blk = s.query_async(b, 8, BLOCKER_ROWS[2], seed=7)
        futs = [_q(s, b, i) for i in range(5)]
        time.sleep(0.01)
        os.kill(rt.info["pid"], signal.SIGKILL)
        for f in [blk, *futs]:
            assert isinstance(f.exception(timeout=10), ConnectionError), "a request must fail, not wait for a server that is gone"
        with pytest.raises(ConnectionError):
            rt.ping()
    finally:
        with contextlib.suppress(Exception):
            rt.close()


def test_a_done_callback_cannot_wait_for_the_server(fx):
    with client(fx) as (c, s, b):
        for attempt in range(3):
            seen, where = [], []
            blk = _blocker(s, b, attempt)
            f = _q(s, b, 1)
            later = _q(s, b, 2)

            def callback(done, seen=seen, where=where, later=later):
                where.append(threading.current_thread() is c._reader)
                if not where[-1]:
                    return
                assert not later.done()
                for call in (c.ping, later.cancel, lambda: s.query(b, 5, 600, seed=1)):
                    try:
                        call()
                    except RuntimeError as e:
                        seen.append(str(e))
                seen.append("a finished request has nothing to cancel" if done.cancel_nowait() is None else "sent")

            f.add_done_callback(callback)
            f.result(60)
            blk.result(60)
            end = time.monotonic() + 5
            while time.monotonic() < end and not where:
                time.sleep(0.01)
            if where == [True]:
                break
            later.result(60)
        else:
            pytest.fail("the callback never ran on the reader thread")
        end = time.monotonic() + 5
        while time.monotonic() < end and len(seen) < 4:
            time.sleep(0.01)
        assert len(seen) == 4, seen
        assert all("done-callback" in m or "reader thread" in m for m in seen[:3]), seen
        assert seen[3] == "a finished request has nothing to cancel"
        assert later.result(60)[0].shape == (N,) and c.ping() > 0, "the reader thread survived the callbacks"
        assert later.cancel_nowait() is None


def test_an_array_target_is_freed_after_an_asynchronous_query(fx):
    with client(fx) as (c, s, _b):
        base = c.status()["objects"]
        futs = [s.query_async(fx.b, 5, 600, seed=i) for i in range(4)]
        for f in futs:
            f.result(60)
        c.ping()
        assert c.status()["objects"] == base


def test_a_stream_can_be_waited_on_and_released(fx):
    with client(fx) as (c, s, b):
        before = c.status()["streams_now"]
        with c.stream(2) as st:
            futs = [_q(s, b, i, stream=st) for i in range(10)]
            st.synchronize(timeout=60)
            assert all(f.done() for f in futs)
            assert c.status()["streams_now"] == before + 1
        assert c.status()["streams_now"] == before
        with c.stream() as st:
            futs = [_q(s, b, 1, stream=st)]
        assert futs[0].done(), "leaving the block waits for the stream"


def test_stream_limits_and_errors(fx):
    with client(fx) as (c, _s, _b), Runtime(fx.path) as other:
        before = c.status()["streams_now"]
        streams = [c.stream(weight=i % runtime.MAX_WEIGHT + 1) for i in range(runtime.MAX_STREAMS)]
        with pytest.raises(ServerError) as e:
            c.stream()
        assert e.value.status == -7
        ids = {st.id for st in streams}
        streams[3].free()
        extra = c.stream()
        assert extra.id not in ids, "a stream id is not used twice on a connection"
        for w in (0, runtime.MAX_WEIGHT + 1):
            with pytest.raises(ValueError, match="weight"):
                c.stream(weight=w)
        with pytest.raises(ServerError) as e:
            c.ping(stream=9999)
        assert e.value.status == runtime.E_STREAM
        with pytest.raises(ServerError) as e:
            other.ping(stream=streams[0].id)
        assert e.value.status == runtime.E_STREAM
        with pytest.raises(ValueError, match="another connection"):
            _q(other.lookup("afx"), other.lookup("afx-b"), 1, stream=streams[0])
        with pytest.raises(ServerError) as e:
            c._call(runtime.OP_STREAM_FREE, runtime._STREAM_FREE_REQ.pack(0, 0))
        assert e.value.status == -3, "stream 0 is the connection's own"
        for st in [*streams[:3], *streams[4:], extra]:
            st.free()
        assert c.status()["streams_now"] == before


def test_a_stream_with_work_queued_cannot_be_released(fx):
    with client(fx) as (c, s, b):
        st = c.stream()
        for attempt in range(3):
            blk = _blocker(s, b, attempt)
            victim = _q(s, b, 2, stream=st)
            try:
                c._call(runtime.OP_STREAM_FREE, runtime._STREAM_FREE_REQ.pack(st.id, 0))
            except ServerError as e:
                assert e.status == runtime.E_BUSY
                break
            blk.result(60)
            victim.result(60)
            st = c.stream()
        else:
            pytest.fail("the stream was never busy")
        blk.result(60)
        assert victim.result(60)[0].shape == (N,)
        st.free()


def test_asyncio_can_await_and_gather_requests(fx):
    with client(fx) as (_c, s, b):
        async def go():
            futs = [asyncio.wrap_future(_q(s, b, 400 + i)) for i in range(40)]
            return await asyncio.gather(*futs)

        got = asyncio.run(go())
        for i, (x, _ck) in enumerate(got):
            assert np.array_equal(x, s.query(b, 5, 600, seed=400 + i)[0])


def test_cancelling_an_awaited_request_does_not_stall_the_event_loop(fx):
    with client(fx) as (c, s, b):
        async def go(attempt):
            blk = asyncio.wrap_future(s.query_async(b, 8, BLOCKER_ROWS[min(attempt + 1, 2)], seed=7))
            await asyncio.sleep(0.01)
            raw = _q(s, b, 2)
            victim = asyncio.wrap_future(raw)
            t0 = time.perf_counter()
            victim.cancel()
            await asyncio.sleep(0)
            stalled = time.perf_counter() - t0
            await blk
            return stalled, raw

        for attempt in range(3):
            stalled, raw = asyncio.run(go(attempt))
            assert stalled < 0.04, f"the loop waited {stalled * 1e3:.0f} ms for the executor"
            done, _ = cf.wait([raw], timeout=10)
            assert done
            if raw.cancelled():
                break
        else:
            pytest.fail("the server never got to cancel it before it ran")
        assert c.ping() > 0


def _raw(fx):
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sock.settimeout(10)
    sock.connect(fx.path)
    return sock


def _hdr(op, ln=0, seq=1, stream=0, deadline_ms=0, magic=runtime.MAGIC, flags=0):
    return struct.pack("<IHHIIII", magic, op, flags, ln, seq, stream, deadline_ms)


def _reply(sock):
    h = b""
    while len(h) < 24:
        c = sock.recv(24 - len(h))
        if not c:
            return None
        h += c
    _magic, op, _f, ln, seq, status, qn = struct.unpack("<IHHIIii", h)
    body = b""
    while len(body) < ln:
        c = sock.recv(ln - len(body))
        if not c:
            return None
        body += c
    return op, seq, status, qn, body


def test_a_version_1_client_is_dropped_at_its_first_message(fx):
    sock = _raw(fx)
    sock.sendall(struct.pack("<IHHII", 0x31545251, runtime.OP_HELLO, 0, 8, 1) + struct.pack("<II", 1, 0))
    sock.settimeout(5)
    with contextlib.suppress(ConnectionResetError):
        assert sock.recv(1) == b""
    sock.close()
    assert fx.rt.ping() > 0


def test_an_older_server_is_reported_as_one(tmp_path):
    path = str(tmp_path / "old.sock")
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(path)
    srv.listen(1)

    def old_server():
        conn, _ = srv.accept()
        conn.recv(64)
        conn.close()

    t = threading.Thread(target=old_server, daemon=True)
    t.start()
    with pytest.raises(runtime.RuntimeUnavailable, match="older"):
        Runtime(path)
    t.join(5)
    srv.close()


def test_the_new_operations_refuse_what_they_cannot_do(fx):
    sock = _raw(fx)
    for op, payload, want in ((runtime.OP_STREAM_NEW, b"", -2), (runtime.OP_STREAM_NEW, struct.pack("<II", 99, 0), -3),
                              (runtime.OP_STREAM_FREE, b"xx", -2),
                              (runtime.OP_STREAM_FREE, struct.pack("<II", 12345, 0), runtime.E_STREAM), (runtime.OP_CANCEL, b"x", -2)):
        sock.sendall(_hdr(op, len(payload), seq=op + 1) + payload)
        r = _reply(sock)
        assert r is not None and r[2] == want, (op, r)
    sock.sendall(_hdr(runtime.OP_STREAM_NEW, 8, seq=30) + struct.pack("<II", 0, 0))
    r = _reply(sock)
    assert r is not None and r[2] == 0
    sock.sendall(_hdr(runtime.OP_CANCEL, 8, seq=40) + struct.pack("<II", 4242, 0))
    r = _reply(sock)
    assert r is not None and r[:3] == (runtime.OP_CANCEL, 40, 0) and struct.unpack("<II", r[4]) == (0, 0)
    sock.sendall(_hdr(runtime.OP_PING, seq=41, stream=77))
    assert _reply(sock)[2] == runtime.E_STREAM
    sock.sendall(_hdr(runtime.OP_PING, seq=42))
    assert _reply(sock)[:3] == (runtime.OP_PING, 42, 0)
    sock.close()


def test_a_flood_of_pipelined_requests_over_the_limit_is_survivable(fx):
    sock = _raw(fx)
    sock.settimeout(0.5)
    n = 200
    with contextlib.suppress(OSError):
        sock.sendall(b"".join(_hdr(runtime.OP_PING, seq=i + 1) for i in range(n)))
    got = 0
    with contextlib.suppress(OSError):
        while got < n and _reply(sock) is not None:
            got += 1
    sock.close()
    assert fx.rt.ping() > 0
