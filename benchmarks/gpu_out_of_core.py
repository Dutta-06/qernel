from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "c" / "python"), str(HERE.parent / "src")]

from c import qernel_c
from benchmarks.real_data import load_bin, standardise


def med(xs: list[float]) -> list[float]:
    return [statistics.median(xs), min(xs), max(xs)]


def log(*a) -> None:
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def mem_available_gb() -> float:
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1e6
    return float("nan")


def register_pinned(torch, arr: np.ndarray) -> bool:
    try:
        res = torch.cuda.cudart().cudaHostRegister(arr.ctypes.data, arr.nbytes, 0)
        if int(res) != 0:
            log("cudaHostRegister returned", int(res))
            return False
    except Exception as e:
        log("cudaHostRegister failed:", repr(e)[:200])
        return False
    return bool(torch.from_numpy(arr[:1024]).is_pinned())


def stream_pass(torch, a_host, b, chunk: int, nbuf: int, nonblock: bool, resident=None, device="cuda", res_chunk: int = 0):
    m, n = a_host.shape
    q = n if b is None else b.shape[1]
    res_rows = 0 if resident is None else resident.shape[0]
    acc = torch.zeros((n, q), dtype=torch.float64, device=device)
    starts = list(range(res_rows, m, chunk))
    cuda = torch.device(device).type == "cuda"
    if cuda:
        copy_stream = torch.cuda.Stream()
        bufs = [torch.empty((chunk, n), dtype=torch.float32, device=device) for _ in range(nbuf)]
        copied = [torch.cuda.Event() for _ in range(nbuf)]
        done = [torch.cuda.Event() for _ in range(nbuf)]

        def issue(i: int) -> None:
            s, j = starts[i], i % nbuf
            r = min(chunk, m - s)
            with torch.cuda.stream(copy_stream):
                if i >= nbuf:
                    copy_stream.wait_event(done[j])
                bufs[j][:r].copy_(a_host[s : s + r], non_blocking=nonblock)
                copied[j].record(copy_stream)

        for i in range(min(nbuf, len(starts))):
            issue(i)
    rc = res_chunk or chunk
    for s in range(0, res_rows, rc):
        r = min(rc, res_rows - s)
        blk = resident[s : s + r]
        acc += (blk.T @ (blk if b is None else b[s : s + r])).double()
    for i, s in enumerate(starts):
        r = min(chunk, m - s)
        if cuda:
            j = i % nbuf
            torch.cuda.current_stream().wait_event(copied[j])
            blk = bufs[j][:r]
        else:
            blk = a_host[s : s + r].to(device)
        acc += (blk.T @ (blk if b is None else b[s : s + r])).double()
        if cuda:
            done[j].record(torch.cuda.current_stream())
            if i + nbuf < len(starts):
                issue(i + nbuf)
    if cuda:
        torch.cuda.synchronize()
    return acc.cpu().numpy()


def timed_passes(torch, reps: int, warm: int, fn) -> tuple[list[float], np.ndarray]:
    out = None
    for _ in range(warm):
        out = fn()
    ts = []
    for _ in range(reps):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = fn()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        ts.append(time.perf_counter() - t0)
    return ts, out


def gpu_sampled(torch, resident, b1d, a, R: dict, shapes, excess_fn) -> None:
    import gpu_baseline

    dev = resident.device
    t0 = time.perf_counter()
    smp = gpu_baseline.GpuSampler(resident, 1 << 22)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    R["gpu_sampler_build_s"] = time.perf_counter() - t0
    log(f"GPU sampler build (norms + running sum on the device): {R['gpu_sampler_build_s']:.3f} s")
    R["gpu_sampled_ms"] = {}
    R["gpu_sampled_train_rmse_excess"] = {}
    for k, eps in shapes:
        q = math.ceil(4 * k / eps**2)
        for s in range(3):
            gpu_baseline.sampled_gpu(resident, b1d, smp, k, q, s)
        ts, x = [], None
        for s in range(21):
            if dev.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            x = gpu_baseline.sampled_gpu(resident, b1d, smp, k, q, 100 + s)
            ts.append(time.perf_counter() - t0)
        R["gpu_sampled_ms"][f"k{k}"] = [v * 1e3 for v in med(ts)]
        msg = f"GPU sampled solve (resident, no gate) k={k} ({q:,} rows a draw): {med(ts)[0] * 1e3:.2f} ms [{med(ts)[1] * 1e3:.2f}, {med(ts)[2] * 1e3:.2f}]"
        if k == a.k:
            R["gpu_sampled_train_rmse_excess"][f"k{k}"] = excess_fn(0, x)
            msg += f"; training RMSE excess on target 0: {100 * R['gpu_sampled_train_rmse_excess'][f'k{k}']:+.3f}%"
        log(msg)
    del smp


class HostRows:

    def __init__(self, torch, a_host, device, max_rows: int):
        self.torch = torch
        self.a_host = a_host
        self.device = torch.device(device)
        self.shape = tuple(a_host.shape)
        self.buf = torch.empty((max_rows, a_host.shape[1]), dtype=torch.float32, pin_memory=self.device.type == "cuda")

    def __getitem__(self, idx):
        out = self.buf[: idx.shape[0]]
        self.torch.index_select(self.a_host, 0, idx.cpu(), out=out)
        return out.to(self.device) if self.device.type == "cuda" else out.clone()


def gpu_sampled_host(torch, a_host, b1d, a, R: dict, shapes, excess_fn) -> None:
    import gpu_baseline

    dev = b1d.device
    t0 = time.perf_counter()
    smp = gpu_baseline.GpuSampler.__new__(gpu_baseline.GpuSampler)
    parts = [a_host[lo : lo + (1 << 20)].to(dev, non_blocking=True).square().sum(dim=1).double() for lo in range(0, a_host.shape[0], 1 << 20)]
    smp.norms = torch.cat(parts)
    del parts
    smp.cdf = torch.cumsum(smp.norms, dim=0)
    smp.fro_sq = smp.cdf[-1]
    smp.m = a_host.shape[0]
    if dev.type == "cuda":
        torch.cuda.synchronize()
    R["gpu_hostfed_sampler_build_s"] = time.perf_counter() - t0
    log(f"GPU sampler build by streaming the matrix (norms + running sum on the device): {R['gpu_hostfed_sampler_build_s']:.2f} s")
    rows = HostRows(torch, a_host, dev, max(math.ceil(4 * k / eps**2) for k, eps in shapes))
    R["gpu_hostfed_ms"], R["gpu_hostfed_gather_ms"], R["gpu_hostfed_train_rmse_excess"] = {}, {}, {}
    for k, eps in shapes:
        q = math.ceil(4 * k / eps**2)
        for s in range(3):
            gpu_baseline.sampled_gpu(rows, b1d, smp, k, q, s)
        ts, x = [], None
        for s in range(21):
            if dev.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            x = gpu_baseline.sampled_gpu(rows, b1d, smp, k, q, 100 + s)
            ts.append(time.perf_counter() - t0)
        R["gpu_hostfed_ms"][f"k{k}"] = [v * 1e3 for v in med(ts)]
        gen = torch.Generator(device=dev)
        gen.manual_seed(5)
        idx = torch.randint(0, rows.shape[0], (q,), device=dev, generator=gen)
        tg = []
        for _ in range(21):
            if dev.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            rows[idx]
            tg.append(time.perf_counter() - t0)
        R["gpu_hostfed_gather_ms"][f"k{k}"] = [v * 1e3 for v in med(tg)]
        msg = (f"GPU sampled solve, matrix in host memory (sampler on the device, no gate) k={k} ({q:,} rows a draw): {med(ts)[0] * 1e3:.2f} ms "
               f"[{med(ts)[1] * 1e3:.2f}, {med(ts)[2] * 1e3:.2f}]; one gather of {q:,} rows and copy alone: {med(tg)[0] * 1e3:.2f} ms")
        if k == a.k:
            R["gpu_hostfed_train_rmse_excess"][f"k{k}"] = excess_fn(0, x)
            msg += f"; training RMSE excess on target 0: {100 * R['gpu_hostfed_train_rmse_excess'][f'k{k}']:+.3f}%"
        log(msg)
    del smp, rows
    if dev.type == "cuda":
        torch.cuda.empty_cache()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--bin", type=Path, required=True)
    p.add_argument("--cols", type=int, required=True)
    p.add_argument("--target-col", type=int, default=0)
    p.add_argument("--train-rows", type=int, required=True)
    p.add_argument("--tiles", type=int, default=0, help="0: as many as fit in RAM (at most 24)")
    p.add_argument("--targets", type=int, default=12)
    p.add_argument("--k", type=int, default=20)
    p.add_argument("--device", default="cuda")
    p.add_argument("--chunk-rows", type=int, default=1 << 20)
    p.add_argument("--nbuf", type=int, default=3)
    p.add_argument("--resident-chunks", default="1048576,4194304,16777216", help="rows per piece of the resident part, one pass each")
    p.add_argument("--gpu-reps", type=int, default=5)
    p.add_argument("--build-reps", type=int, default=3)
    p.add_argument("--threads", type=int, default=os.cpu_count() or 1)
    p.add_argument("--allow-small", action="store_true", help="run even if the matrix fits in the GPU's memory")
    p.add_argument("--out", type=Path, default=None)
    a = p.parse_args()

    import torch

    cuda = a.device.startswith("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    R: dict = {"args": {k: str(v) for k, v in vars(a).items()}, "torch": torch.__version__}
    if cuda:
        pr = torch.cuda.get_device_properties(0)
        R["gpu"] = {"name": pr.name, "total_gb": pr.total_memory / 1e9}
        log("GPU", pr.name, f"{pr.total_memory / 1e9:.1f} GB; torch", torch.__version__)
    qernel_c.LIB.qn_set_threads(a.threads)
    log("host:", os.cpu_count(), "CPUs,", f"{mem_available_gb():.1f} GB available;", a.threads, "threads")

    x, y = load_bin(a.bin, a.cols, a.target_col)
    train, _ = standardise(x, a.train_rows)
    del x
    m1, n = train.shape
    base_y = y[:m1] - y[:m1].mean()
    del y
    bases = [base_y + 0.3 * train[:, j % n].astype(np.float64) for j in range(a.targets)]
    tile_gb = m1 * n * 4 / 1e9
    tiles = a.tiles or max(1, min(24, int((mem_available_gb() - 10.0) / tile_gb)))
    m = tiles * m1
    gb = m * n * 4 / 1e9
    R["matrix"] = {"rows": m, "cols": n, "gb": gb, "tiles": tiles}
    log(f"matrix: {m:,} x {n} float32 = {gb:.1f} GB ({tiles} tiles of {m1:,} rows)")
    if cuda and gb < 1.2 * R["gpu"]["total_gb"] and not a.allow_small:
        sys.exit(f"the matrix ({gb:.1f} GB) is not clearly bigger than the GPU's memory ({R['gpu']['total_gb']:.1f} GB); "
                 "use --tiles or --allow-small")
    A = np.empty((m, n), dtype=np.float32)
    for t in range(tiles):
        A[t * m1 : (t + 1) * m1] = train
    log(f"built; {mem_available_gb():.1f} GB still available")

    xref = [qernel_c.solve_exact(train, bases[j], a.k) for j in range(min(3, a.targets))]
    gram1 = np.zeros((n, n))
    atb1 = [np.zeros(n) for _ in xref]
    for lo in range(0, m1, 1 << 20):
        blk = train[lo : lo + (1 << 20)].astype(np.float64)
        gram1 += blk.T @ blk
        for j in range(len(xref)):
            atb1[j] += blk.T @ bases[j][lo : lo + (1 << 20)]
    btb1 = [float(bases[j] @ bases[j]) for j in range(len(xref))]

    def train_rmse_excess(j: int, xq: np.ndarray) -> float:
        loss = lambda v: btb1[j] - 2.0 * v @ atb1[j] + v @ gram1 @ v
        return float(math.sqrt(loss(xq) / loss(xref[j])) - 1.0)

    builds = []
    sampler = None
    for _ in range(a.build_reps):
        del sampler
        t0 = time.perf_counter()
        sampler = qernel_c.Sampler(A)
        builds.append(time.perf_counter() - t0)
    R["qernel_build_s"] = med(builds)
    log(f"qernel sampler build: {med(builds)[0]:.2f} s [{med(builds)[1]:.2f}, {med(builds)[2]:.2f}]")
    b64 = np.empty(m)
    shapes = [(20, 0.05), (5, 0.1)]
    modes = [("rows", 0), ("blocks", 585)]
    qt: dict = {f"{mode}_{k}": [] for k, _ in shapes for mode, _ in modes}
    qdist: dict = {f"{mode}_{k}": [] for k, _ in shapes for mode, _ in modes}
    qexcess: dict = {f"{mode}_{k}": [] for k, _ in shapes for mode, _ in modes}
    qtrusted: dict = {f"{mode}_{k}": [] for k, _ in shapes for mode, _ in modes}
    for j in range(a.targets):
        for t in range(tiles):
            b64[t * m1 : (t + 1) * m1] = bases[j]
        for k, eps in shapes:
            q = math.ceil(4 * k / eps**2)
            for mode, br in modes:
                key = f"{mode}_{k}"
                if j == 0:
                    sampler.query(b64, k, q, 7, block_rows=br)
                t0 = time.perf_counter()
                xq, ck, _ = sampler.query(b64, k, q, 1000 * j + 1, block_rows=br)
                qt[key].append(time.perf_counter() - t0)
                qtrusted[key].append(qernel_c.trusted(ck))
                if j < len(xref) and k == a.k:
                    qdist[key].append(float(np.linalg.norm(xq - xref[j]) / np.linalg.norm(xref[j])))
                    qexcess[key].append(train_rmse_excess(j, xq))
    R["qernel_query_ms"] = {k: [v * 1e3 for v in med(ts)] for k, ts in qt.items()}
    R["qernel_trusted"] = {k: f"{sum(v)}/{len(v)}" for k, v in qtrusted.items()}
    R["qernel_trusted_per_target"] = {k: [bool(t) for t in v] for k, v in qtrusted.items()}
    R["qernel_rel_distance_to_exact"] = qdist
    R["qernel_train_rmse_excess"] = qexcess
    for k, v in R["qernel_query_ms"].items():
        log(f"qernel {k:>10}: median {v[0]:7.2f} ms [{v[1]:.2f}, {v[2]:.2f}]  trusted {R['qernel_trusted'][k]}")
    log("distance of x to the exact x (targets 0..2, k = 20):", {k: [f"{d:.4f}" for d in v] for k, v in qdist.items() if v})
    log("training RMSE excess over the exact answer (targets 0..2, k = 20):",
        {k: [f"{100 * d:+.3f}%" for d in v] for k, v in qexcess.items() if v})
    log("trusted by the gate, per target:", {k: "".join("Y" if t else "n" for t in v) for k, v in qtrusted.items()})
    del sampler

    for t in range(tiles):
        b64[t * m1 : (t + 1) * m1] = bases[0]
    ts = []
    xfull = None
    for _ in range(3):
        t0 = time.perf_counter()
        xfull = qernel_c.solve_exact(A, b64, a.k)
        ts.append(time.perf_counter() - t0)
    R["cpu_exact_pass_s"] = med(ts)
    R["cpu_exact_scaling_check"] = float(np.linalg.norm(xfull - xref[0]) / np.linalg.norm(xref[0]))
    log(f"CPU exact pass (C core, whole matrix in RAM): {med(ts)[0]:.2f} s [{med(ts)[1]:.2f}, {med(ts)[2]:.2f}]; "
        f"distance to the one-tile solution {R['cpu_exact_scaling_check']:.2e}")
    del b64

    dev = a.device
    A_t = torch.from_numpy(A)
    b32 = np.tile(bases[0].astype(np.float32), tiles)
    b_gpu = torch.from_numpy(b32).to(dev).reshape(m, 1)
    del b32
    ref = np.zeros(n)
    for lo in range(0, m1, 1 << 20):
        ref += train[lo : lo + (1 << 20)].astype(np.float64).T @ bases[0][lo : lo + (1 << 20)]
    ref *= tiles
    G: dict = {}

    def run(name: str, fn, reps: int, warm: int = 1) -> np.ndarray:
        ts, out = timed_passes(torch, reps, warm, fn)
        G[name] = {"s": med(ts), "gb_per_s": gb / statistics.median(ts)}
        log(f"GPU {name:<28} {med(ts)[0]:6.2f} s [{med(ts)[1]:.2f}, {med(ts)[2]:.2f}]  = {gb / statistics.median(ts):5.1f} GB/s of the matrix")
        return out

    if cuda:
        x1 = torch.empty(1 << 28, dtype=torch.uint8)
        t0 = time.perf_counter()
        torch.empty(1 << 28, dtype=torch.uint8, device=dev).copy_(x1)
        torch.cuda.synchronize()
        R["h2d_pageable_gb_s"] = (1 << 28) / 1e9 / (time.perf_counter() - t0)
        del x1
        out = run("pageable, A^T b", lambda: stream_pass(torch, A_t, b_gpu, a.chunk_rows, a.nbuf, False), max(3, a.gpu_reps // 2))
        pinned = register_pinned(torch, A)
        R["pinned"] = pinned
        log("pinned:", pinned)
        if pinned:
            probe = torch.from_numpy(A[: 1 << 21])
            dbuf = torch.empty_like(probe, device=dev)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(4):
                dbuf.copy_(probe, non_blocking=True)
            torch.cuda.synchronize()
            R["h2d_pinned_gb_s"] = 4 * probe.numel() * 4 / 1e9 / (time.perf_counter() - t0)
            del probe, dbuf
            out = run("pinned, A^T b", lambda: stream_pass(torch, A_t, b_gpu, a.chunk_rows, a.nbuf, True), a.gpu_reps)
            R["gpu_atb_rel_error"] = float(np.linalg.norm(out[:, 0] - ref) / np.linalg.norm(ref))
            log("A^T b from the GPU against float64 on the host: relative error", f"{R['gpu_atb_rel_error']:.2e}")
            run("pinned, A^T A (once)", lambda: stream_pass(torch, A_t, None, a.chunk_rows, a.nbuf, True), max(3, a.gpu_reps // 2))
            torch.cuda.empty_cache()
            b8 = torch.randn((m, 8), dtype=torch.float32, device=dev)
            run("pinned, A^T B, 8 targets", lambda: stream_pass(torch, A_t, b8, a.chunk_rows, a.nbuf, True), max(3, a.gpu_reps // 2))
            del b8
            torch.cuda.empty_cache()
            free, _tot = torch.cuda.mem_get_info()
            res_rows = int(max(0, free - 1.4e9 - a.nbuf * a.chunk_rows * n * 4) // (n * 4))
            res_rows = min(res_rows, m)
            resident = torch.empty((res_rows, n), dtype=torch.float32, device=dev)
            for lo in range(0, res_rows, a.chunk_rows):
                hi = min(res_rows, lo + a.chunk_rows)
                resident[lo:hi].copy_(A_t[lo:hi], non_blocking=True)
            torch.cuda.synchronize()
            R["resident_rows"] = res_rows
            R["resident_gb"] = res_rows * n * 4 / 1e9
            log(f"resident prefix: {res_rows:,} rows = {R['resident_gb']:.1f} GB of {gb:.1f} GB")
            for rc in [int(v) for v in a.resident_chunks.split(",")]:
                out = run(f"pinned + resident, A^T b, resident piece {rc >> 20}M rows",
                          lambda rc=rc: stream_pass(torch, A_t, b_gpu, a.chunk_rows, a.nbuf, True, resident, res_chunk=rc), a.gpu_reps)
                R.setdefault("gpu_resident_atb_rel_error", {})[str(rc)] = float(np.linalg.norm(out[:, 0] - ref) / np.linalg.norm(ref))
                log("  relative error", f"{R['gpu_resident_atb_rel_error'][str(rc)]:.2e}")
            R["whole_matrix_resident"] = res_rows == m
            if res_rows == m:
                gpu_sampled(torch, resident, b_gpu[:, 0], a, R, shapes, train_rmse_excess)
            del resident
            torch.cuda.empty_cache()
            gpu_sampled_host(torch, A_t, b_gpu[:, 0], a, R, shapes, train_rmse_excess)
    else:
        out = run("cpu-device, A^T b", lambda: stream_pass(torch, A_t, b_gpu, a.chunk_rows, a.nbuf, False, device="cpu"), 1)
        R["gpu_atb_rel_error"] = float(np.linalg.norm(out[:, 0] - ref) / np.linalg.norm(ref))
        log("A^T b through the harness against float64: relative error", f"{R['gpu_atb_rel_error']:.2e}")
        half = A_t[: m // 2].clone()
        out = run("cpu-device, half resident, A^T b", lambda: stream_pass(torch, A_t, b_gpu, a.chunk_rows, a.nbuf, False, half, device="cpu", res_chunk=1 << 22), 1)
        log("  half resident: relative error", f"{float(np.linalg.norm(out[:, 0] - ref) / np.linalg.norm(ref)):.2e}")
        gpu_sampled(torch, A_t, b_gpu[:, 0], a, R, shapes, train_rmse_excess)
        gpu_sampled_host(torch, A_t, b_gpu[:, 0], a, R, shapes, train_rmse_excess)
    R["gpu"] = {**R.get("gpu", {}), "passes": G}

    best = min((v["s"][0], k) for k, v in G.items() if "A^T b" in k and "8" not in k) if G else None
    if best:
        for key in ("blocks_20", "rows_20", "blocks_5", "rows_5"):
            qm = R["qernel_query_ms"][key][0] / 1e3
            log(f"one new target: best GPU pass ({best[1]}) {best[0]:.2f} s  vs  qernel {key} {qm * 1e3:.1f} ms  = {best[0] / qm:.0f}x")
    if best and "gpu_sampled_ms" in R:
        for kk, v in R["gpu_sampled_ms"].items():
            log(f"GPU-resident sampled solve {kk}: {v[0]:.2f} ms  (qernel blocks_{kk[1:]} {R['qernel_query_ms'][f'blocks_{kk[1:]}'][0]:.2f} ms, rows {R['qernel_query_ms'][f'rows_{kk[1:]}'][0]:.2f} ms)")
    if "gpu_hostfed_ms" in R:
        for kk, v in R["gpu_hostfed_ms"].items():
            log(f"GPU sampled solve with the matrix in host memory {kk}: {v[0]:.2f} ms  (qernel blocks_{kk[1:]} {R['qernel_query_ms'][f'blocks_{kk[1:]}'][0]:.2f} ms, rows {R['qernel_query_ms'][f'rows_{kk[1:]}'][0]:.2f} ms)")
    if a.out:
        a.out.write_text(json.dumps(R, indent=1, default=str))
        log("wrote", a.out)


if __name__ == "__main__":
    main()
