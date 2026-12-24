import math
import os
import sys
import time
from functools import partial

import numpy as np

TWO_PI = 2.0 * np.pi
RX_GROUP = 5
KEEP = 1e-12
CUTOFF = 1e-30


def ising_layers(n, depth, seed):
    rng = np.random.default_rng(seed)
    layers = []
    for layer in range(depth):
        rx = [float(rng.uniform(0, TWO_PI)) for _ in range(n)]
        zz = [(a, float(rng.uniform(0, TWO_PI))) for a in range(layer % 2, n - 1, 2)]
        layers.append((rx, zz))
    return layers


def random_unitary(d, rng):
    z = (rng.standard_normal((d, d)) + 1j * rng.standard_normal((d, d))) / np.sqrt(2.0)
    q, r = np.linalg.qr(z)
    return q * (np.diag(r) / np.abs(np.diag(r)))


def haar_layers(n, depth, seed):
    rng = np.random.default_rng(seed)
    return [[(a, random_unitary(4, rng)) for a in range(layer % 2, n - 1, 2)] for layer in range(depth)]


def _rx(t):
    c, s = math.cos(t / 2), math.sin(t / 2)
    return np.array([[c, -1j * s], [-1j * s, c]])


def _rzz(t):
    e = np.exp(-0.5j * t)
    return np.diag([e, e.conjugate(), e.conjugate(), e])


def timed(fn, reps):
    fn()
    ts = []
    for _ in range(reps):
        t = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t)
    return float(np.median(ts))


def prepare_ising(n, layers, dtype, dev):
    import torch

    ops = []
    for rx, zz in layers:
        q = 0
        while q < n:
            k = min(RX_GROUP, n - q)
            u = np.ones((1, 1), dtype=complex)
            for j in range(k):
                u = np.kron(u, _rx(rx[q + j]))
            ops.append(("block", q, k, torch.tensor(u, dtype=dtype, device=dev)))
            q += k
        paired = dict(zz)
        factors, q = [], 0
        while q < n:
            if q in paired:
                e = np.exp(-0.5j * paired[q])
                factors.append(torch.tensor([e, e.conjugate(), e.conjugate(), e], dtype=dtype, device=dev))
                q += 2
            else:
                factors.append(None)
                q += 1
        ops.append(("diag", factors))
    return ops


def prepare_haar(n, layers, dtype, dev):
    import torch

    ops = []
    for gates in layers:
        for i in range(0, len(gates), 2):
            chunk = gates[i : i + 2]
            u = chunk[0][1] if len(chunk) == 1 else np.kron(chunk[0][1], chunk[1][1])
            ops.append(("block", chunk[0][0], 2 * len(chunk), torch.tensor(u, dtype=dtype, device=dev)))
    return ops


def apply_block(psi, n, q0, k, u):
    left, mid, right = 1 << q0, 1 << k, 1 << (n - q0 - k)
    if right == 1:
        return (psi.view(left, mid) @ u.T).reshape(-1)
    if left == 1:
        return (u @ psi.view(mid, right)).reshape(-1)
    return (u @ psi.view(left, mid, right)).reshape(-1)


def execute(n, ops, dtype, dev):
    import torch

    psi = torch.zeros(1 << n, dtype=dtype, device=dev)
    psi[0] = 1
    for op in ops:
        if op[0] == "block":
            psi = apply_block(psi, n, op[1], op[2], op[3])
            continue
        d = torch.ones(1, dtype=dtype, device=dev)
        for f in op[1]:
            d = (d[:, None] * f[None, :]).reshape(-1) if f is not None else d[:, None].expand(-1, 2).reshape(-1)
        psi.mul_(d)
        del d
    return psi


def time_dense(n, ops, dtype, reps):
    import torch

    def once():
        torch.cuda.synchronize()
        t = time.perf_counter()
        psi = execute(n, ops, dtype, "cuda")
        torch.cuda.synchronize()
        dt = time.perf_counter() - t
        del psi
        return dt

    once()
    return float(np.median([once() for _ in range(reps)]))


def state_stats(psi, n):
    import torch

    p = psi.abs().double() ** 2
    ipr = float((p * p).sum())
    halves = p.view(2, -1).sum(1)
    z0 = float(halves[0] - halves[1])
    s = torch.linalg.svdvals(psi.to(torch.complex128).reshape(1 << (n // 2), -1))
    q = s**2
    q = q[q > 1e-30]
    q = q / q.sum()
    return ipr, z0, float(-(q * q.log()).sum())


def mps_gates(layers):
    gates = []
    for rx, zz in layers:
        gates += [(q, 1, _rx(t)) for q, t in enumerate(rx)]
        gates += [(a, 2, _rzz(t)) for a, t in zz]
    return gates


def mps_run(n, gates, dev):
    import torch

    cd = torch.complex128
    tensors = []
    for _ in range(n):
        t = torch.zeros(1, 2, 1, dtype=cd, device=dev)
        t[0, 0, 0] = 1
        tensors.append(t)
    for q, k, u in gates:
        if k == 1:
            tensors[q] = torch.einsum("st,ltr->lsr", u, tensors[q])
            continue
        left, right = tensors[q].shape[0], tensors[q + 1].shape[2]
        theta = torch.einsum("lsr,rtm->lstm", tensors[q], tensors[q + 1]).reshape(left, 4, right)
        theta = torch.einsum("ij,ljm->lim", u, theta).reshape(left * 2, 2 * right)
        uu, s, vh = torch.linalg.svd(theta, full_matrices=False, **({"driver": "gesvd"} if dev == "cuda" else {}))
        keep = max(1, int((s > KEEP * s[0]).sum()))
        tensors[q] = uu[:, :keep].reshape(left, 2, keep)
        tensors[q + 1] = (s[:keep, None] * vh[:keep]).reshape(keep, 2, right)
    return tensors


def mps_to_dense(tensors):
    psi = tensors[0].reshape(-1, tensors[0].shape[2])
    for t in tensors[1:]:
        psi = (psi @ t.reshape(t.shape[0], -1)).reshape(-1, t.shape[2])
    return psi.reshape(-1)


def _move(gates, dev):
    import torch

    return [(q, k, torch.tensor(u, dtype=torch.complex128, device=dev)) for q, k, u in gates]


def gpu_info():
    import torch

    p = torch.cuda.get_device_properties(0)
    print(f"torch {torch.__version__} | {p.name} | {p.total_memory / 2**30:.1f} GiB | host cores {os.cpu_count()}", flush=True)


def gpu_check(n=14):
    import torch

    print(f"check at n={n}: ipr = sum |amp|^4, <Z_0>, entropy across the middle cut (nats)")
    for name, layers, prep, gates in (
        ("ising", ising_layers(n, 10, 7 + n), prepare_ising, mps_gates),
        ("haar", haar_layers(n, 12, 3 + n), prepare_haar, None),
    ):
        for dtype in (torch.complex64, torch.complex128):
            psi = execute(n, prep(n, layers, dtype, "cuda"), dtype, "cuda")
            ipr, z0, ent = state_stats(psi, n)
            print(f"  {name:5s} dense {str(dtype)[6:]:10s} ipr {ipr:.9f}  Z0 {z0:+.9f}  S {ent:.9f}", flush=True)
        if gates is not None:
            ref = execute(n, prep(n, layers, torch.complex128, "cuda"), torch.complex128, "cuda")
            dense = mps_to_dense(mps_run(n, _move(gates(layers), "cuda"), "cuda"))
            print(f"  {name:5s} MPS port vs dense complex128: max |difference| {float((dense - ref).abs().max()):.2e}", flush=True)


def gpu_ising(ns, depth=10, reps=5):
    import torch

    print(f"\nkicked-Ising brickwork, depth {depth}, dense complex64 on the GPU: time to the final state")
    print(f"{'n':>4s} {'state':>9s} {'peak mem':>9s} {'time':>11s}")
    out = []
    for n in ns:
        try:
            ops = prepare_ising(n, ising_layers(n, depth, 7 + n), torch.complex64, "cuda")
            torch.cuda.reset_peak_memory_stats()
            t = time_dense(n, ops, torch.complex64, reps if n < 30 else 2)
            peak = torch.cuda.max_memory_allocated() / 2**30
            print(f"{n:4d} {(8 << n) / 2**30:7.2f}GiB {peak:7.2f}GiB {t * 1e3:9.2f}ms", flush=True)
            out.append({"n": n, "gpu_s": t, "peak_gib": peak})
        except torch.cuda.OutOfMemoryError:
            print(f"{n:4d} {(8 << n) / 2**30:7.2f}GiB   out of memory", flush=True)
            out.append({"n": n, "gpu_s": None, "oom": True})
        finally:
            ops = None
            torch.cuda.empty_cache()
    return out


def gpu_haar(ns, depth=12, reps=3):
    import torch

    print(f"\nHaar-random brickwork, depth {depth}, dense complex64 on the GPU: time to the final state")
    print(f"{'n':>4s} {'time':>11s}")
    out = []
    for n in ns:
        try:
            ops = prepare_haar(n, haar_layers(n, depth, 3 + n), torch.complex64, "cuda")
            t = time_dense(n, ops, torch.complex64, reps)
            print(f"{n:4d} {t * 1e3:9.2f}ms", flush=True)
            out.append({"n": n, "gpu_s": t})
        except torch.cuda.OutOfMemoryError:
            print(f"{n:4d}   out of memory", flush=True)
            out.append({"n": n, "gpu_s": None, "oom": True})
        finally:
            ops = None
            torch.cuda.empty_cache()
    return out


def gpu_mps(ns=(64,), depth=10, reps=3):
    import torch

    print(f"\nMPS port in torch (complex128, one SVD per gate), Ising depth {depth}: time to the final state")
    print(f"{'n':>4s} {'device':>7s} {'gates':>6s} {'time':>11s}")
    out = []
    for n in ns:
        gates = mps_gates(ising_layers(n, depth, 7 + n))
        for dev in ("cuda", "cpu"):
            moved = _move(gates, dev)

            def run(moved=moved, n=n, dev=dev):
                mps_run(n, moved, dev)
                if dev == "cuda":
                    torch.cuda.synchronize()

            t = timed(run, reps)
            print(f"{n:4d} {dev:>7s} {len(gates):6d} {t * 1e3:9.1f}ms", flush=True)
            out.append({"n": n, "device": dev, "s": t})
    return out


def gpu_aer(ns, depth=10, reps=3, precision="double"):
    from qiskit import QuantumCircuit, transpile
    from qiskit.quantum_info import SparsePauliOp
    from qiskit_aer import AerSimulator

    sim = AerSimulator(method="statevector", device="GPU", precision=precision)
    print(f"\nAer GPU state vector ({precision} precision), Ising depth {depth}: time to run and sample one shot")
    print(f"{'n':>4s} {'time':>11s}")
    out = []
    for n in ns:
        qc = QuantumCircuit(n)
        for rx, zz in ising_layers(n, depth, 7 + n):
            for q, t in enumerate(rx):
                qc.rx(t, q)
            for a, t in zz:
                qc.rzz(t, a, a + 1)
        if n == 14:
            qe = qc.copy()
            qe.save_expectation_value(SparsePauliOp("Z"), [0])
            z0 = float(sim.run(transpile(qe, sim), shots=1).result().data(0)["expectation_value"])
            print(f"      <Z_0> at n=14: {z0:+.9f}", flush=True)
        qc.measure_all()
        tqc = transpile(qc, sim)

        def run(tqc=tqc):
            sim.run(tqc, shots=1).result()

        try:
            t = timed(run, reps if n < 30 else 2)
        except Exception as exc:
            print(f"{n:4d}   failed: {str(exc)[:90]}", flush=True)
            out.append({"n": n, "aer_s": None, "error": str(exc)[:200]})
            continue
        print(f"{n:4d} {t * 1e3:9.2f}ms", flush=True)
        out.append({"n": n, "aer_s": t})
    return out


def cpu_check(n=14):
    from qernel.quantum import brickwork, dense_schmidt, entropy_from_schmidt

    print(f"check at n={n} (qernel's own dense state vector, complex128)")
    for name, kind, depth, seed in (("ising", "ising", 10, 7 + n), ("haar", "haar", 12, 3 + n)):
        c = brickwork(n, depth, np.random.default_rng(seed), kind)
        psi = c.statevector()
        p = np.abs(psi) ** 2
        ent = entropy_from_schmidt(dense_schmidt(psi, n // 2))
        z0 = p[: p.size // 2].sum() - p[p.size // 2 :].sum()
        print(f"  {name:5s} qernel      ipr {(p * p).sum():.9f}  Z0 {z0:+.9f}  S {ent:.9f}")


def cpu_ising(ns, depth=10, reps=5):
    from qernel.quantum import brickwork

    print(f"\nqernel (MPS, exact, no truncation) on this CPU, kicked-Ising brickwork, depth {depth}: time to the final state")
    print(f"{'n':>4s} {'bond':>5s} {'time':>11s}")
    out = []
    for n in ns:
        c = brickwork(n, depth, np.random.default_rng(7 + n), "ising")
        t = timed(partial(c.run, max_bond=1 << 16, cutoff=CUTOFF), reps)
        bond = c.run(max_bond=1 << 16, cutoff=CUTOFF).info().bond_max
        print(f"{n:4d} {bond:5d} {t * 1e3:9.2f}ms", flush=True)
        out.append({"n": n, "bond": bond, "qernel_s": t})
    return out


def cpu_haar(ns, depth=12, reps=3):
    from qernel.quantum import brickwork

    print(f"\nqernel (MPS, exact, no truncation) on this CPU, Haar-random brickwork, depth {depth}: time to the final state")
    print(f"{'n':>4s} {'bond':>5s} {'time':>11s}")
    out = []
    for n in ns:
        c = brickwork(n, depth, np.random.default_rng(3 + n), "haar")
        t = timed(partial(c.run, max_bond=1 << 16, cutoff=CUTOFF), reps if n < 20 else 1)
        bond = c.run(max_bond=1 << 16, cutoff=CUTOFF).info().bond_max
        print(f"{n:4d} {bond:5d} {t * 1e3:9.2f}ms", flush=True)
        out.append({"n": n, "bond": bond, "qernel_s": t})
    return out


if __name__ == "__main__":
    what = sys.argv[2] if len(sys.argv) > 2 else "check"
    if len(sys.argv) < 2 or sys.argv[1] != "cpu":
        sys.exit("usage: gpu_quantum_baseline.py cpu [check|ising|haar]")
    if what == "check":
        cpu_check()
    elif what == "ising":
        cpu_ising([16, 20, 24, 26, 28, 30, 32, 40, 64, 128])
    elif what == "haar":
        cpu_haar([12, 14, 16, 18, 20, 22])
    else:
        sys.exit(f"unknown section {what!r}")
