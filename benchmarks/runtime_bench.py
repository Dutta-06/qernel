from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchmarks.real_data import load_bin, standardise

from qernel import core, cost_model, runtime


def pct(v, q):
    return float(np.percentile(np.asarray(v, dtype=np.float64), q))


def prepare(args) -> tuple[Path, Path, int, int]:
    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    xp, yp = work / "X.f32", work / "y.f64"
    meta = work / "meta.json"
    if not (xp.exists() and yp.exists() and meta.exists()):
        t = time.perf_counter()
        x, y = load_bin(Path(args.bin), args.cols, args.label_col)
        train, _ = standardise(x, args.rows)
        train.tofile(xp)
        y[: args.rows].astype(np.float64).tofile(yp)
        meta.write_text(json.dumps({"m": int(train.shape[0]), "n": int(train.shape[1])}))
        print(f"prepared {train.shape} in {time.perf_counter() - t:.0f} s -> {work}", flush=True)
    m = json.loads(meta.read_text())
    return xp, yp, m["m"], m["n"]


def anon_kb(pid: int) -> int:
    for line in Path(f"/proc/{pid}/status").read_text().splitlines():
        if line.startswith("RssAnon:"):
            return int(line.split()[1])
    return -1


def latency(args, rt, xp, yp, m, n):
    am = np.memmap(xp, dtype=np.float32, mode="r", shape=(m, n))
    y = np.memmap(yp, dtype=np.float64, mode="r", shape=(m,))
    t = time.perf_counter()
    local = core.CoreSampler(am, block_rows=1)
    build_local = time.perf_counter() - t
    with rt.map_matrix(xp, shape=(m, n), dtype=np.float32) as ma:
        remote = rt.sampler(ma, block_rows=1)
        print(f"\n[latency] sampler build: in process {build_local * 1e3:.0f} ms, in the runtime {remote.info.build_s * 1e3:.0f} ms "
              f"(fro_sq equal: {remote.fro_sq == local.fro_sq})", flush=True)
        pings = [rt.ping() for _ in range(2000)]
        print(f"[latency] empty round trip: min {min(pings) * 1e6:.1f} us, median {statistics.median(pings) * 1e6:.1f} us", flush=True)
        rows_out = []
        for k in args.k:
            for eps in args.eps:
                rows = min(m, cost_model.default_rows(k, eps))
                tl, tr, te, tq, same = [], [], [], [], True
                for seed in range(args.reps):
                    time.sleep(args.settle)
                    t0 = time.perf_counter()
                    x0, _ = local.solve(y, k, rows, core.make_rng(seed))
                    tl.append(time.perf_counter() - t0)
                    time.sleep(args.settle)
                    t0 = time.perf_counter()
                    x1, ck = remote.query(yp, k, rows, seed=seed)
                    tr.append(time.perf_counter() - t0)
                    te.append(ck.exec_s)
                    tq.append(ck.queue_s)
                    same &= bool(np.array_equal(x0, x1))
                over = [a - b for a, b in zip(tr, te, strict=True)]
                row = {"k": k, "eps": eps, "rows": rows, "in_process_ms": statistics.median(tl) * 1e3,
                       "in_process_p10_p90_ms": [pct(tl, 10) * 1e3, pct(tl, 90) * 1e3], "runtime_ms": statistics.median(tr) * 1e3,
                       "runtime_p10_p90_ms": [pct(tr, 10) * 1e3, pct(tr, 90) * 1e3], "server_exec_ms": statistics.median(te) * 1e3,
                       "round_trip_overhead_ms": statistics.median(over) * 1e3, "queue_ms": statistics.median(tq) * 1e3, "bit_identical": same}
                rows_out.append(row)
                print(f"[latency] k={k:<3} eps={eps:<5} rows={rows:<6} in process {row['in_process_ms']:6.2f} ms "
                      f"[{row['in_process_p10_p90_ms'][0]:.2f}-{row['in_process_p10_p90_ms'][1]:.2f}] | runtime {row['runtime_ms']:6.2f} ms "
                      f"[{row['runtime_p10_p90_ms'][0]:.2f}-{row['runtime_p10_p90_ms'][1]:.2f}] | server exec {row['server_exec_ms']:6.2f} ms | "
                      f"wall - exec {row['round_trip_overhead_ms'] * 1e3:6.0f} us | queue {row['queue_ms'] * 1e3:.0f} us | same bits {same}", flush=True)
        remote.free()
    return {"ping_min_us": min(pings) * 1e6, "ping_median_us": statistics.median(pings) * 1e6, "build_in_process_s": build_local, "rows": rows_out}


_FIRST_LOCAL = """
import time, numpy as np
t0 = time.perf_counter()
from qernel import core
m, n, k, rows = {m}, {n}, {k}, {rows}
a = np.memmap({xp!r}, dtype=np.float32, mode="r", shape=(m, n)); y = np.memmap({yp!r}, dtype=np.float64, mode="r", shape=(m,))
t1 = time.perf_counter()
s = core.CoreSampler(a, block_rows=1)
t2 = time.perf_counter()
x, ck = s.solve(y, k, rows, core.make_rng(1))
t3 = time.perf_counter()
print(t1 - t0, t2 - t1, t3 - t2, float(x[0]))
"""

_FIRST_REMOTE = """
import time, numpy as np
t0 = time.perf_counter()
from qernel import runtime
k, rows = {k}, {rows}
rt = runtime.Runtime({sock!r}); s = rt.lookup("higgs")
t1 = time.perf_counter()
x, ck = s.query({yp!r}, k, rows, seed=1)
t2 = time.perf_counter()
print(t1 - t0, 0.0, t2 - t1, float(x[0]))
"""


def first_answer(args, sock, xp, yp, m, n):
    k = args.k[0]
    rows = min(m, cost_model.default_rows(k, args.eps[0]))
    out = {}
    for env_tag, env_extra in (("default environment", {}), ("OPENBLAS_NUM_THREADS=1", {"OPENBLAS_NUM_THREADS": "1"})):
        env = dict(os.environ, **env_extra)
        res = {}
        for tag, src in (("in_process", _FIRST_LOCAL), ("runtime", _FIRST_REMOTE)):
            code = src.format(m=m, n=n, k=k, rows=rows, xp=str(xp), yp=str(yp), sock=sock)
            walls, parts, firsts = [], [], []
            for _ in range(args.first_reps):
                time.sleep(args.settle)
                t = time.perf_counter()
                r = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, timeout=600, check=True, env=env)
                walls.append(time.perf_counter() - t)
                vals = [float(v) for v in r.stdout.split()]
                parts.append(vals[:3])
                firsts.append(vals[3])
            res[tag] = {"wall_s": statistics.median(walls), "wall_min_s": min(walls), "setup_s": statistics.median(p[0] for p in parts),
                        "build_s": statistics.median(p[1] for p in parts), "query_s": statistics.median(p[2] for p in parts), "x0": firsts[0]}
            print(f"[first]   {env_tag:22s} {tag:11s} wall {res[tag]['wall_s']:.3f} s (min {res[tag]['wall_min_s']:.3f}) = imports and open "
                  f"{res[tag]['setup_s']:.3f} + sampler {res[tag]['build_s']:.3f} + first query {res[tag]['query_s']:.3f}", flush=True)
        res["same_answer"] = res["in_process"]["x0"] == res["runtime"]["x0"]
        print(f"[first]   {env_tag:22s} same first coefficient: {res['same_answer']}; the runtime is "
              f"{res['in_process']['wall_s'] / res['runtime']['wall_s']:.1f}x sooner", flush=True)
        out[env_tag] = res
    return out


_PROC_LOOP = """
import json, os, sys, time, numpy as np
from qernel import core
m, n, k, rows, start, seconds = {m}, {n}, {k}, {rows}, {start!r}, {seconds}
a = np.memmap({xp!r}, dtype=np.float32, mode="r", shape=(m, n)); y = np.memmap({yp!r}, dtype=np.float64, mode="r", shape=(m,))
s = core.CoreSampler(a, block_rows=1)
s.solve(y, k, rows, core.make_rng(0))
while time.time() < start: time.sleep(0.001)
lat, end = [], time.perf_counter() + seconds
seed = os.getpid() * 1000
while time.perf_counter() < end:
    t = time.perf_counter(); s.solve(y, k, rows, core.make_rng(seed)); lat.append(time.perf_counter() - t); seed += 1
anon = [int(l.split()[1]) for l in open("/proc/self/status") if l.startswith("RssAnon:")][0]
print(json.dumps({{"lat": lat, "anon_kb": anon}}))
"""


def summarise(lat, seconds):
    return {"queries": len(lat), "qps": len(lat) / seconds, "p50_ms": pct(lat, 50) * 1e3, "p99_ms": pct(lat, 99) * 1e3}


def concurrent(args, sock, xp, yp, m, n, server_pid):
    k = args.k[0]
    rows = min(m, cost_model.default_rows(k, args.eps[0]))
    out = {}
    for nc in args.clients:
        lats = [[] for _ in range(nc)]
        start_at = time.perf_counter() + 1.0

        def client(i, lats=lats, start_at=start_at):
            with runtime.Runtime(sock) as c:
                s = c.lookup("higgs")
                s.query(yp, k, rows, seed=0)
                while time.perf_counter() < start_at:
                    time.sleep(0.001)
                end = start_at + args.seconds
                while time.perf_counter() < end:
                    t = time.perf_counter()
                    s.query(yp, k, rows)
                    lats[i].append(time.perf_counter() - t)

        ts = [threading.Thread(target=client, args=(i,)) for i in range(nc)]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        allv = [v for ls in lats for v in ls]
        rt_res = summarise(allv, args.seconds)
        start_wall = time.time() + 6.0 + 2.0 * nc
        code = _PROC_LOOP.format(m=m, n=n, k=k, rows=rows, start=start_wall, seconds=args.seconds, xp=str(xp), yp=str(yp))
        procs = [subprocess.Popen([sys.executable, "-I", "-c", code], stdout=subprocess.PIPE, text=True) for _ in range(nc)]
        results = [json.loads(p.communicate(timeout=600)[0]) for p in procs]
        allp = [v for r in results for v in r["lat"]]
        pr_res = summarise(allp, args.seconds)
        pr_res["anon_mb_each"] = statistics.median(r["anon_kb"] for r in results) / 1024
        pr_res["anon_mb_total"] = sum(r["anon_kb"] for r in results) / 1024
        out[str(nc)] = {"runtime": rt_res, "processes": pr_res}
        print(f"[concurrent] {nc} client(s): runtime {rt_res['qps']:6.1f} q/s, latency p50 {rt_res['p50_ms']:6.1f} / p99 {rt_res['p99_ms']:6.1f} ms | "
              f"{nc} process(es) {pr_res['qps']:6.1f} q/s, p50 {pr_res['p50_ms']:6.1f} / p99 {pr_res['p99_ms']:6.1f} ms | anon memory: "
              f"{pr_res['anon_mb_total']:.0f} MB in the processes (sampler + python each)", flush=True)
    out["server_anon_mb"] = anon_kb(server_pid) / 1024
    print(f"[memory]  the runtime's server holds {out['server_anon_mb']:.0f} MB of anonymous memory for the one resident sampler "
          f"(norms + running sum: 16 bytes x {m:,} rows = {16 * m / 2**20:.0f} MB)", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True)
    ap.add_argument("--cols", type=int, default=29)
    ap.add_argument("--label-col", type=int, default=0)
    ap.add_argument("--rows", type=int, default=10_500_000)
    ap.add_argument("--work", default=str(Path(tempfile.gettempdir()) / "rtbench"))
    ap.add_argument("--k", type=int, nargs="+", default=[20, 5])
    ap.add_argument("--eps", type=float, nargs="+", default=[0.05, 0.1])
    ap.add_argument("--reps", type=int, default=30)
    ap.add_argument("--first-reps", type=int, default=5)
    ap.add_argument("--settle", type=float, default=0.3)
    ap.add_argument("--clients", type=int, nargs="+", default=[1, 2, 4])
    ap.add_argument("--seconds", type=float, default=8.0)
    ap.add_argument("--sections", nargs="+", default=["latency", "first", "concurrent"], choices=["latency", "first", "concurrent"])
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    xp, yp, m, n = prepare(args)
    with tempfile.TemporaryDirectory(prefix="qrt") as d:
        sock = f"{d}/rt.sock"
        rt = runtime.Runtime.start(sock)
        print(f"server pid {rt.server_pid}, {rt.info['threads']} threads, {os.cpu_count()} cpus; matrix {m:,} x {n} float32 "
              f"({m * n * 4 / 1e9:.2f} GB) mapped from {xp}", flush=True)
        res = {"m": m, "n": n, "cpus": os.cpu_count(), "threads": rt.info["threads"]}
        try:
            if "latency" in args.sections:
                res["latency"] = latency(args, rt, xp, yp, m, n)
            ma = rt.map_matrix(xp, shape=(m, n), dtype=np.float32, name="higgs-matrix")
            resident = rt.sampler(ma, name="higgs", block_rows=1)
            if "first" in args.sections:
                res["first"] = first_answer(args, sock, xp, yp, m, n)
            if "concurrent" in args.sections:
                res["concurrent"] = concurrent(args, sock, xp, yp, m, n, rt.server_pid)
            resident.free()
            ma.free()
        finally:
            rt.shutdown()
    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=1))
        print("wrote", args.out)


if __name__ == "__main__":
    main()
