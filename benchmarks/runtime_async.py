from __future__ import annotations

import argparse
import collections
import concurrent.futures as cf
import contextlib
import json
import os
import statistics
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from qernel import _toolchain as tc
from qernel import core, runtime
from qernel.runtime import DeadlineExceeded, Runtime

LIGHT = (5, 2000)
MODERATE = (20, 32000)
HEAVY = (20, 64000)


def pct(v, q):
    return float(np.percentile(np.asarray(v, dtype=np.float64), q))


def build_arrival_order_server(work: Path) -> Path:
    cc = tc.compiler()
    src = runtime._CORE_SRC / "src" / "qrt_server.c"
    text = src.read_text()
    a = text.index("static job_t *pick(void)\n{")
    b = text.index("\n}\n", a) + 3
    body = """static job_t *pick(void)
{
    conn_t *bc = NULL;
    stream_t *bs = NULL;
    for (conn_t *c = G.conns; c; c = c->snext) {
        if (!c->queued) continue;
        for (int i = 0; i < NSLOT; i++) {
            stream_t *s = &c->st[i];
            if (s->used && s->head && (!bs || s->head->t_in < bs->head->t_in)) bs = s, bc = c;
        }
    }
    if (!bs) return NULL;
    job_t *j = bs->head;
    unqueue(bc, bs, NULL, j);
    j->s = bs;
    return j;
}
"""
    (work / "src").mkdir(parents=True, exist_ok=True)
    if not (work / "include").exists():
        (work / "include").symlink_to(runtime._CORE_SRC / "include")
    (work / "src" / "qrt_server.c").write_text(text[:a] + body + text[b:])
    flags, libs = core._FLAG_SETS[0], core._BLAS_LIBS[0]
    objs = []
    for s in (core._KERNELS, core._CORE, work / "src" / "qrt_server.c", runtime._CORE_SRC / "src" / "qrt_client.c"):
        obj = work / (Path(s).stem + ".ao")
        extra = ["-std=c99", "-DQK_QUERY_PAR=1"] if s == core._KERNELS else ["-std=gnu11"]
        err = tc.run(cc, [*flags, *extra, "-w", "-c", str(s), "-o", str(obj), f"-I{runtime._CORE_SRC / 'include'}"])
        if err:
            raise SystemExit(f"cannot build the arrival-order server: {err}")
        objs.append(str(obj))
    exe = work / "qernel-runtime-arrival-order"
    err = tc.run(cc, [*flags, "-pthread", *objs, "-o", str(exe), *libs, "-lm"])
    if err:
        raise SystemExit(f"cannot link the arrival-order server: {err}")
    return exe


class Server:

    def __init__(self, args, xp, yp, m, n, exe: Path | None):
        self.d = tempfile.mkdtemp(prefix="qra")
        self.sock = f"{self.d}/rt.sock"
        old = os.environ.get("QERNEL_RUNTIME_BIN")
        if exe is not None:
            os.environ["QERNEL_RUNTIME_BIN"] = str(exe)
        try:
            self.rt = Runtime.start(self.sock)
        finally:
            if exe is not None:
                if old is None:
                    os.environ.pop("QERNEL_RUNTIME_BIN", None)
                else:
                    os.environ["QERNEL_RUNTIME_BIN"] = old
        ma = self.rt.map_matrix(xp, shape=(m, n), dtype=np.float32, name="higgs-matrix")
        self.s = self.rt.sampler(ma, name="higgs", block_rows=1)
        self.y = self.rt.map_buffer(yp, length=m, name="higgs-y")
        time.sleep(args.settle)

    def client(self):
        c = Runtime(self.sock)
        return c, c.lookup("higgs"), c.lookup("higgs-y")

    def close(self):
        self.rt.shutdown()


def pipeline(args, srv: Server):
    s, y = srv.s, srv.y
    rep = []
    print("\n[pipeline] one client, the same queries back to back: blocking calls against query_async with d requests in flight", flush=True)
    for label, (k, rows), n_q in (("light", LIGHT, args.pipe_queries), ("moderate", MODERATE, max(args.pipe_queries // 4, 60))):
        ref = [s.query(y, k, rows, seed=i)[0] for i in range(8)]
        got = [f.result()[0] for f in [s.query_async(y, k, rows, seed=i) for i in range(8)]]
        same = all(np.array_equal(a, b) for a, b in zip(ref, got, strict=True))
        row = {"query": label, "k": k, "rows": rows, "queries": n_q, "identical_to_blocking": same, "runs": {}}
        exec_s = statistics.median(s.query(y, k, rows, seed=i)[1].exec_s for i in range(20))
        row["server_exec_ms"] = exec_s * 1e3
        for depth in [0, *args.depths]:
            rates, execs = [], []
            for _ in range(args.reps):
                time.sleep(args.settle)
                t0 = time.perf_counter()
                if depth == 0:
                    for i in range(n_q):
                        execs.append(s.query(y, k, rows, seed=i)[1].exec_s)
                else:
                    inflight = collections.deque()
                    for i in range(n_q):
                        if len(inflight) >= depth:
                            execs.append(inflight.popleft().result()[1].exec_s)
                        inflight.append(s.query_async(y, k, rows, seed=i))
                    for f in inflight:
                        execs.append(f.result()[1].exec_s)
                rates.append(n_q / (time.perf_counter() - t0))
            row["runs"][str(depth)] = {"median_qps": statistics.median(rates), "min_qps": min(rates), "max_qps": max(rates),
                                       "server_exec_ms": statistics.median(execs) * 1e3}
        base = row["runs"]["0"]["median_qps"]
        cap = 1.0 / exec_s
        print(f"[pipeline] {label:8s} k={k:<3} rows={rows:<6} server exec {exec_s * 1e3:5.2f} ms (a ceiling of {cap:5.0f} q/s); identical answers: {same}", flush=True)
        for depth, r in row["runs"].items():
            tag = "blocking" if depth == "0" else f"depth {depth:>2}"
            print(f"[pipeline]   {tag:9s} {r['median_qps']:7.1f} q/s [{r['min_qps']:.1f}-{r['max_qps']:.1f}]  x{r['median_qps'] / base:.3f} of blocking; "
                  f"server exec {r['server_exec_ms']:.2f} ms", flush=True)
        rep.append(row)
    k, rows = HEAVY
    blocker = s.query_async(y, k, rows * 8, seed=1)
    time.sleep(0.005)
    t = []
    futs = []
    for i in range(24):
        t0 = time.perf_counter()
        futs.append(s.query_async(y, LIGHT[0], LIGHT[1], seed=i))
        t.append(time.perf_counter() - t0)
    for f in [blocker, *futs]:
        f.result()
    launch = {"median_us": statistics.median(t) * 1e6, "max_us": max(t) * 1e6}
    print(f"[pipeline] query_async returns in {launch['median_us']:.0f} us (max {launch['max_us']:.0f} us) while the executor is busy", flush=True)
    return {"rows": rep, "launch": launch}


def contention(args, srv: Server, hogs: int, depth: int):
    stop, done_at, errors = threading.Event(), [], []
    hk, hrows = HEAVY

    def hog():
        try:
            c, s, y = srv.client()
            with c:
                inflight = collections.deque()
                while not stop.is_set():
                    while len(inflight) < depth:
                        inflight.append(s.query_async(y, hk, hrows))
                    inflight.popleft().result(300)
                    done_at.append(time.perf_counter())
                for f in inflight:
                    f.result(300)
        except Exception as e:
            errors.append(e)

    threads = [threading.Thread(target=hog) for _ in range(hogs)]
    for t in threads:
        t.start()
    c, s, y = srv.client()
    lat, queue, start = [], [], time.perf_counter()
    pk, prows = LIGHT
    with c:
        s.query(y, pk, prows)
        tick = time.perf_counter()
        while time.perf_counter() - start < args.warm + args.seconds:
            t0 = time.perf_counter()
            _x, ck = s.query(y, pk, prows)
            if t0 - start >= args.warm:
                lat.append(time.perf_counter() - t0)
                queue.append(ck.queue_s)
            tick += 0.025
            time.sleep(max(0.0, tick - time.perf_counter()))
    stop.set()
    for t in threads:
        t.join(300)
    if errors:
        raise errors[0]
    window = [a for a in done_at if start + args.warm <= a <= start + args.warm + args.seconds]
    return {"hogs": hogs, "depth": depth, "probe_n": len(lat), "p50_ms": pct(lat, 50) * 1e3, "p90_ms": pct(lat, 90) * 1e3,
            "p99_ms": pct(lat, 99) * 1e3, "max_ms": max(lat) * 1e3, "queue_p50_ms": pct(queue, 50) * 1e3,
            "hog_qps": len(window) / args.seconds}


def shedding(args, srv: Server, deadline: float | None, rate: float, seconds: float, nconn: int = 16):
    clients = [srv.client() for _ in range(nconn)]
    k, rows = MODERATE
    recs: list[tuple[float, cf.Future]] = []
    ends: dict[int, float] = {}
    t0 = time.perf_counter()
    i, nxt = 0, t0
    while time.perf_counter() - t0 < seconds:
        now = time.perf_counter()
        if now < nxt:
            time.sleep(max(0.0, nxt - now - 0.0003))
            continue
        _c, s, y = clients[i % nconn]
        t_sub = time.perf_counter()
        f = s.query_async(y, k, rows, deadline=deadline)
        f.add_done_callback(lambda fut, j=i: ends.__setitem__(j, time.perf_counter()))
        recs.append((t_sub, f))
        i += 1
        nxt += 1.0 / rate
    t_stop = time.perf_counter()
    served, dropped, late = [], 0, []
    for j, (t_sub, f) in enumerate(recs):
        try:
            f.result(600)
            served.append(ends[j] - t_sub)
        except DeadlineExceeded:
            dropped += 1
            late.append(ends[j] - t_sub)
    drain = max(ends.values()) - t_stop
    st = srv.rt.status()
    for c, _s, _y in clients:
        c.close()
    return {"deadline_s": deadline, "submitted": len(recs), "served": len(served), "dropped": dropped,
            "served_p50_ms": pct(served, 50) * 1e3 if served else None, "served_p99_ms": pct(served, 99) * 1e3 if served else None,
            "served_max_ms": max(served) * 1e3 if served else None, "keeps_working_after_burst_s": max(drain, 0.0),
            "dropped_answered_after_ms_p50": pct(late, 50) * 1e3 if late else None, "jobs_expired_total": st["jobs_expired"]}


def cancel_demo(args, srv: Server):
    out = {}
    for variant in ("wait for all", "cancel all"):
        times, ran, cancelled = [], [], []
        for _ in range(args.reps):
            time.sleep(args.settle)
            c, cs, cy = srv.client()
            with c:
                st = c.stream()
                t0 = time.perf_counter()
                blk = cs.query_async(cy, 20, HEAVY[1] * 4, seed=1)
                time.sleep(0.003)
                futs = [cs.query_async(cy, LIGHT[0], LIGHT[1], seed=i, stream=st) for i in range(30)]
                if variant == "cancel all":
                    answers = [f.cancel_nowait() for f in futs]
                    for a in answers:
                        a.result(60)
                blk.result(60)
                for f in futs:
                    with contextlib.suppress(cf.CancelledError):
                        f.result(60)
                times.append(time.perf_counter() - t0)
                cancelled.append(sum(f.cancelled() for f in futs))
                ran.append(sum(not f.cancelled() for f in futs))
        out[variant] = {"seconds_until_free_ms": statistics.median(times) * 1e3, "cancelled": statistics.median(cancelled), "ran": statistics.median(ran)}
        print(f"[cancel] 1 blocker (about 60 ms) + 30 light requests, {variant:12s}: the server is free after {out[variant]['seconds_until_free_ms']:6.1f} ms "
              f"({out[variant]['ran']:.0f} of the 30 ran)", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True, help="the directory runtime_bench.py prepared (X.f32, y.f64, meta.json)")
    ap.add_argument("--sections", nargs="+", default=["pipeline", "contention", "shedding", "cancel"], choices=["pipeline", "contention", "shedding", "cancel"])
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--settle", type=float, default=0.3)
    ap.add_argument("--depths", type=int, nargs="+", default=[1, 2, 4, 8, 32])
    ap.add_argument("--pipe-queries", type=int, default=600)
    ap.add_argument("--seconds", type=float, default=6.0, help="measured seconds per contention scenario")
    ap.add_argument("--warm", type=float, default=1.0)
    ap.add_argument("--scenarios", default="0x0,1x1,1x8,3x1,3x8", help="HOGSxDEPTH, comma separated")
    ap.add_argument("--burst-seconds", type=float, default=3.0)
    ap.add_argument("--deadline", type=float, default=0.25)
    ap.add_argument("--no-baseline", action="store_true", help="skip the arrival-order server")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    work = Path(args.work)
    meta = json.loads((work / "meta.json").read_text())
    xp, yp, m, n = work / "X.f32", work / "y.f64", meta["m"], meta["n"]
    res = {"m": m, "n": n, "cpus": os.cpu_count()}
    base_exe = None
    if "contention" in args.sections and not args.no_baseline:
        base_exe = build_arrival_order_server(Path(tempfile.mkdtemp(prefix="qra-build")))

    srv = Server(args, xp, yp, m, n, None)
    print(f"server pid {srv.rt.server_pid}, {srv.rt.info['threads']} threads, {os.cpu_count()} cpus; matrix {m:,} x {n} float32 ({m * n * 4 / 1e9:.2f} GB)", flush=True)
    try:
        if "pipeline" in args.sections:
            res["pipeline"] = pipeline(args, srv)
        if "shedding" in args.sections:
            k, rows = MODERATE
            e = statistics.median(srv.s.query(srv.y, k, rows, seed=i)[1].exec_s for i in range(30))
            rate = 2.0 / e
            print(f"\n[shedding] a {k}-{rows} query takes {e * 1e3:.1f} ms in the server (capacity {1 / e:.0f} q/s); a burst of {rate:.0f} q/s for "
                  f"{args.burst_seconds:.0f} s from 16 connections", flush=True)
            res["shedding"] = {"server_exec_ms": e * 1e3, "capacity_qps": 1 / e, "arrival_qps": rate, "runs": []}
            for dl in (None, args.deadline):
                time.sleep(args.settle)
                r = shedding(args, srv, dl, rate, args.burst_seconds)
                res["shedding"]["runs"].append(r)
                tag = "no deadline" if dl is None else f"deadline {dl * 1e3:.0f} ms"
                print(f"[shedding] {tag:16s}: {r['served']}/{r['submitted']} served, {r['dropped']} dropped; served latency p50 {r['served_p50_ms']:.0f} ms, "
                      f"p99 {r['served_p99_ms']:.0f} ms, max {r['served_max_ms']:.0f} ms; the server went on working {r['keeps_working_after_burst_s']:.2f} s after the burst", flush=True)
        if "cancel" in args.sections:
            print(flush=True)
            res["cancel"] = cancel_demo(args, srv)
    finally:
        srv.close()

    if "contention" in args.sections:
        scen = [tuple(int(v) for v in s.split("x")) for s in args.scenarios.split(",")]
        res["contention"] = {}
        for mode, exe in (("fair (this server)", None), *((("arrival order", base_exe),) if base_exe else ())):
            srv = Server(args, xp, yp, m, n, exe)
            print(f"\n[contention] {mode}: heavy = {HEAVY[0]}-{HEAVY[1]} (about 15 ms), probe = {LIGHT[0]}-{LIGHT[1]} (about 2 ms) every 25 ms", flush=True)
            rows = []
            try:
                for hogs, depth in scen:
                    time.sleep(args.settle)
                    r = contention(args, srv, hogs, depth)
                    rows.append(r)
                    print(f"[contention]   {hogs} hog(s) x depth {depth}: probe p50 {r['p50_ms']:7.1f} ms  p90 {r['p90_ms']:7.1f}  p99 {r['p99_ms']:7.1f}  "
                          f"max {r['max_ms']:7.1f} ms (queue p50 {r['queue_p50_ms']:.1f}) | hogs {r['hog_qps']:5.1f} q/s", flush=True)
            finally:
                srv.close()
            res["contention"][mode] = rows
    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=1))
        print("wrote", args.out)


if __name__ == "__main__":
    main()
