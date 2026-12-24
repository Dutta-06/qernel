import argparse
import json
import math
import os
import platform
import sys
import time
from functools import partial

import numpy as np

from qernel import mps as qmps
from qernel.quantum import Circuit, brickwork

CUTOFF = 1e-30


def med(fn, reps):
    fn()
    ts = []
    for _ in range(reps):
        t = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t)
    return float(np.median(ts)), ts


def run_aer(sim, circuit, shots):
    result = sim.run(circuit, shots=shots).result()
    if not result.success:
        raise RuntimeError(f"Aer run failed: {result.results[0].status if result.results else result.status}")
    return result


class Aer:

    def __init__(self, path):
        if path:
            sys.path.append(path)
        import qiskit_aer
        from qiskit import QuantumCircuit
        from qiskit.circuit.library import UnitaryGate
        from qiskit_aer import AerSimulator

        self.QC, self.UG, self.Sim, self.version = QuantumCircuit, UnitaryGate, AerSimulator, qiskit_aer.__version__

    def circuit(self, c: Circuit, save: str):
        qc = self.QC(c.n)
        for qs, u in c.ops:
            qc.append(self.UG(u, check_input=False), [qs[0]] if len(qs) == 1 else [qs[1], qs[0]])
        {"mps": qc.save_matrix_product_state, "sv": qc.save_statevector, "measure": qc.measure_all, "none": lambda: None}[save]()
        return qc

    def sim(self, method, chi=None):
        kw = {"method": method}
        if method == "matrix_product_state":
            kw["max_memory_mb"] = 1 << 22
        if chi:
            kw.update(matrix_product_state_max_bond_dimension=chi, matrix_product_state_truncation_threshold=1e-16)
        return self.Sim(**kw)

    def statevector(self, sim, c: Circuit) -> np.ndarray:
        sv = np.asarray(sim.run(self.circuit(c, "sv"), shots=1).result().get_statevector())
        return sv.reshape((2,) * c.n).transpose(tuple(range(c.n))[::-1]).reshape(-1)


def ising(n, depth, seed):
    return brickwork(n, depth, np.random.default_rng(seed), "ising")


def human(b: float) -> str:
    for unit, size in (("TiB", 2**40), ("GiB", 2**30), ("MiB", 2**20), ("KiB", 2**10)):
        if b >= size:
            return f"{b / size:.3g} {unit}"
    return f"{b:.0f} B"


def mps_bytes(state) -> int:
    b = state.info().bonds
    return 16 * sum(b[i] * 2 * b[i + 1] for i in range(len(b) - 1))


def section_check(aer, out):
    c = brickwork(10, 8, np.random.default_rng(0), "haar")
    exact = c.statevector()
    res = {"state_vector_max_amp_diff": float(np.abs(aer.statevector(aer.sim("statevector"), c) - exact).max()),
           "mps_max_amp_diff": float(np.abs(aer.statevector(aer.sim("matrix_product_state"), c) - exact).max())}
    print(f"translation check (10 qubits, Haar, depth 8): Aer state vector {res['state_vector_max_amp_diff']:.1e}, Aer MPS {res['mps_max_amp_diff']:.1e} from qernel's dense result")
    out["check"] = res


def section_scale(aer, out, reps, ns, chi, depth, shots):
    rows = []
    print(f"\nscale: kicked-Ising brickwork, depth {depth}, bond cap {chi}, {shots} shots")
    print(f"{'n':>5s} {'bond':>5s} {'MPS KiB':>8s} | {'qernel run':>11s} {'+sample':>9s} | {'Aer gates':>10s} {'Aer +shots':>11s} | {'dense':>9s}")
    for n in ns:
        c = ising(n, depth, 100 + n)
        t_run, _ = med(partial(c.run, max_bond=chi, cutoff=CUTOFF), reps)
        s = c.run(max_bond=chi, cutoff=CUTOFF)
        t_smp, _ = med(partial(s.sample, shots, seed=1), reps)
        info = s.info()
        row = {"n": n, "gates2": info.gates2, "bond_max": info.bond_max, "mps_bytes": mps_bytes(s), "qernel_run_s": t_run, "qernel_sample_s": t_smp,
               "truncation_weight": info.truncation_weight, "fidelity_estimate": info.fidelity_estimate}
        if aer:
            sim = aer.sim("matrix_product_state", chi)
            qc_g, qc_m = aer.circuit(c, "mps"), aer.circuit(c, "measure")
            row["aer_gates_s"], _ = med(partial(run_aer, sim, qc_g, 1), reps)
            row["aer_gates_shots_s"], _ = med(partial(run_aer, sim, qc_m, shots), max(1, reps // 2))
        if n <= 22:
            row["dense_s"], _ = med(c.statevector, 1)
        rows.append(row)
        aer_part = f"{row['aer_gates_s'] * 1e3:8.2f}ms {row['aer_gates_shots_s'] * 1e3:9.1f}ms" if aer else f"{'-':>10s} {'-':>11s}"
        dense_part = f"{row['dense_s'] * 1e3:7.1f}ms" if "dense_s" in row else f"{'-':>9s}"
        print(f"{n:5d} {info.bond_max:5d} {row['mps_bytes'] / 1024:8.1f} | {t_run * 1e3:9.2f}ms {t_smp * 1e3:7.1f}ms | {aer_part} | {dense_part}")
    out["scale"] = {"depth": depth, "chi": chi, "shots": shots, "rows": rows}


def section_dense(aer, out, reps, ns, depth):
    rows = []
    print(f"\ndense: exact simulation of kicked-Ising brickwork, depth {depth} (no truncation); times to the final state")
    print(f"{'n':>4s} {'bond':>5s} | {'qernel':>10s} {'Aer MPS':>10s} {'Aer sv':>10s} {'NumPy dense':>12s}")
    for n in ns:
        c = ising(n, depth, 7 + n)
        t_q, _ = med(partial(c.run, max_bond=1 << 16, cutoff=CUTOFF), reps)
        info = c.run(max_bond=1 << 16, cutoff=CUTOFF).info()
        t_d, _ = med(c.statevector, 1 if n > 18 else reps)
        row = {"n": n, "bond_max": info.bond_max, "qernel_s": t_q, "dense_s": t_d}
        if aer:
            qm, qs = aer.circuit(c, "mps"), aer.circuit(c, "sv")
            sm, ss = aer.sim("matrix_product_state"), aer.sim("statevector")
            row["aer_mps_s"], _ = med(partial(run_aer, sm, qm, 1), reps)
            row["aer_sv_s"], _ = med(partial(run_aer, ss, qs, 1), 1 if n > 18 else reps)
        rows.append(row)
        print(f"{n:4d} {info.bond_max:5d} | {t_q * 1e3:8.2f}ms " + (f"{row['aer_mps_s'] * 1e3:8.2f}ms {row['aer_sv_s'] * 1e3:8.2f}ms" if aer else f"{'-':>10s} {'-':>10s}") + f" {t_d * 1e3:10.2f}ms")
    out["dense"] = {"depth": depth, "rows": rows}


def section_chi(aer, out, reps, n_fid, n_time, depth, chis):
    print(f"\nchi: Haar-random brickwork, depth {depth}. Fidelity at n={n_fid} (true, against the exact state vector); time at n={n_time}")
    c_f = brickwork(n_fid, depth, np.random.default_rng(5), "haar")
    exact = c_f.statevector()
    c_t = brickwork(n_time, depth, np.random.default_rng(6), "haar")
    rows = []
    print(f"{'chi':>4s} | {'true F':>8s} {'estimate':>9s} {'bound':>8s} {'Aer F':>8s} {'Aer norm':>8s} | {f'qernel n={n_time}':>14s} {f'Aer n={n_time}':>14s}")
    for chi in chis:
        s = c_f.run(max_bond=chi, cutoff=CUTOFF)
        info = s.info()
        f = abs(np.vdot(exact, s.statevector())) ** 2
        row = {"chi": chi, "true_fidelity": float(f), "fidelity_estimate": info.fidelity_estimate, "fidelity_lower_bound": info.fidelity_lower_bound}
        if aer:
            v = aer.statevector(aer.sim("matrix_product_state", chi), c_f)
            row["aer_norm"] = float(np.linalg.norm(v))
            row["aer_true_fidelity"] = float(abs(np.vdot(exact, v / row["aer_norm"])) ** 2)
        row["qernel_s"], _ = med(partial(c_t.run, max_bond=chi, cutoff=CUTOFF), reps)
        if aer:
            sim, qc = aer.sim("matrix_product_state", chi), aer.circuit(c_t, "mps")
            row["aer_s"], _ = med(partial(run_aer, sim, qc, 1), reps)
        rows.append(row)
        print(f"{chi:4d} | {f:8.4f} {info.fidelity_estimate:9.4f} {info.fidelity_lower_bound:8.4f} " + (f"{row['aer_true_fidelity']:8.4f} {row['aer_norm']:8.4f}" if aer else f"{'-':>8s} {'-':>8s}")
              + f" | {row['qernel_s']:12.3f} s " + (f"{row['aer_s']:12.3f} s" if aer else ""))
    out["chi"] = {"depth": depth, "n_fidelity": n_fid, "n_time": n_time, "rows": rows}


def section_capacity(out, depth, chi):
    print("\ncapacity: bytes needed to hold the state (a dense state vector against qernel's MPS)")
    print(f"{'n':>6s} {'dense c64':>12s} {'dense c128':>12s} | {'GHZ MPS':>10s} {f'Ising d={depth} chi<={chi}':>22s}")
    rows = []
    for n in (24, 30, 33, 40, 64, 100, 200, 1000):
        ghz = Circuit(n).h(0)
        for q in range(n - 1):
            ghz.cx(q, q + 1)
        b_ghz = mps_bytes(ghz.run(max_bond=8))
        b_is = mps_bytes(ising(n, depth, 3).run(max_bond=chi, cutoff=CUTOFF))
        rows.append({"n": n, "dense_c64_bytes": 8 * 2.0**n, "dense_c128_bytes": 16 * 2.0**n, "ghz_mps_bytes": b_ghz, "ising_mps_bytes": b_is})
        d64 = human(8 * 2.0**n) if n < 100 else f"2^{n + 3} B"
        d128 = human(16 * 2.0**n) if n < 100 else f"2^{n + 4} B"
        print(f"{n:6d} {d64:>12s} {d128:>12s} | {human(b_ghz):>10s} {human(b_is):>22s}")
    limits = {name: int(math.log2(gib * 2**30 / 8)) for name, gib in (("T4 (15 GiB usable)", 15), ("L4 (22 GiB)", 22), ("A100 / H100 80 GB (78 GiB)", 78), ("8 x 80 GB (624 GiB)", 624))}
    print("largest dense state vector in complex64 (8 bytes/amplitude, nothing else in memory):", limits)
    out["capacity"] = {"rows": rows, "max_dense_qubits_c64": limits}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--aer", help="directory holding qiskit-aer (pip install --target)")
    ap.add_argument("--sections", default="check,scale,dense,chi,capacity")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--quick", action="store_true", help="a few seconds: smaller sizes, fewer repetitions")
    ap.add_argument("--out", help="write the results as JSON")
    a = ap.parse_args()
    sections, reps = set(a.sections.split(",")), (2 if a.quick else a.reps)
    aer = Aer(a.aer) if a.aer else None
    out = {"machine": {"cpus": os.cpu_count(), "python": platform.python_version(), "numpy": np.__version__, "platform": platform.platform(),
                       "aer": aer.version if aer else None, "openblas_threads": os.environ.get("OPENBLAS_NUM_THREADS"), "cutoff": CUTOFF}}
    print(f"qernel.mps {qmps.status()['flags']}\nAer: {aer.version if aer else 'not used'}; {os.cpu_count()} CPUs; OPENBLAS_NUM_THREADS={os.environ.get('OPENBLAS_NUM_THREADS')}")
    if aer and "check" in sections:
        section_check(aer, out)
    if "scale" in sections:
        section_scale(aer, out, reps, (16, 32, 64) if a.quick else (16, 22, 32, 64, 128, 256, 512, 1024), 32, 10, 1000)
    if "dense" in sections:
        section_dense(aer, out, reps, (10, 14) if a.quick else (10, 14, 16, 18, 20, 22), 10)
    if "chi" in sections:
        section_chi(aer, out, reps, 14 if a.quick else 20, 20 if a.quick else 48, 12, (8, 16) if a.quick else (8, 16, 32, 64, 128))
    if "capacity" in sections:
        section_capacity(out, 10, 32)
    if a.out:
        with open(a.out, "w") as f:
            json.dump(out, f, indent=1, default=float)
        print("wrote", a.out)


if __name__ == "__main__":
    main()
