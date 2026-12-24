<h1 align="center">qernel</h1>

<p align="center"><b>Answers from data too big for your GPU, on the CPU you already have.</b></p>

<p align="center">
Quantum-inspired sampling kernels in C with a Python API, a resident runtime and a built-in quantum-circuit simulator.
</p>

<p align="center">
<img alt="License: Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-blue">
<img alt="Python 3.10+" src="https://img.shields.io/badge/python-3.10%2B-blue">
<img alt="Core: C11 + OpenMP" src="https://img.shields.io/badge/core-C11%20%2B%20OpenMP-blue">
<img alt="GPU required: none" src="https://img.shields.io/badge/GPU%20required-none-brightgreen">
</p>

<p align="center">
<a href="https://github.com/Dutta-06/qernel/blob/main/assets/qernel-film.mp4"><img alt="Watch the film" src="https://img.shields.io/badge/Watch%20the%20film-qernel--film.mp4-blue?style=for-the-badge"></a>
</p>

---

**qernel** answers low-rank regression queries on tall matrices by reading a small, carefully weighted sample of rows instead of the whole matrix. The idea comes from quantum machine learning: Tang (2018) showed that an ordinary CPU, given the right access to the data, can match the speedups that quantum algorithms promised for recommendation and regression. qernel turns them into a kernel you can ship: a C core, a cost model that picks the fastest path on your machine, and a quality gate that checks every answer before you get it.

No quantum hardware is needed. No GPU is needed either.

## At a glance

| | |
|---|---|
| **254x faster** than our fastest exact GPU solve | 28 GB matrix on a 15 GB NVIDIA T4: **5.2 ms** against 1.33 s per query |
| **480x faster** than an exact pass when data outgrows RAM | 28 GB file on a 17 GB machine: **53 ms** against 25.3 s |
| **62x faster** than the exact C solver at 31.5M rows | and the query stays at 5.6 to 7.0 ms from 1M to 31.5M rows |
| **Within 0.2%** of the exact answer | test RMSE on three real datasets, checked by a built-in quality gate |
| **86x faster** than a dense simulator on an A100 | 30-qubit low-entanglement circuit in **15 ms** on 4 CPU cores; 128 qubits in 85 ms |
| **4.2x less memory** across processes | the resident runtime shares one 171 MB sampler instead of 726 MB |

Every number comes from a script in [`benchmarks/`](https://github.com/Dutta-06/qernel/blob/main/benchmarks/README.md) and a log in `benchmarks/results/`. Hardware, method and scope for each one are in [`docs/`](#documentation).

## Quickstart

```bash
git clone https://github.com/Dutta-06/qernel && cd qernel
pip install -e .
python examples/quickstart.py
```

```python
from qernel import make_sampler, solve

sampler = make_sampler(A)                        # one pass over A; reuse it for every query
x, report = solve(A, b, k=20, sampler=sampler, eps=0.05)

print(report.path, report.engine, report.trusted, f"{report.entries_read / A.size:.2%}")
# sampling core True 0.91%        <- HIGGS, 10.5 million rows x 28 columns
```

That query read 0.91% of a 10.5-million-row matrix, ran on the C core, and passed the quality gate. `A` can be a NumPy array or an `np.memmap` of a file larger than RAM.

A C compiler with OpenMP and a BLAS/LAPACK (`apt install libopenblas-dev`) gives you the C core; without them qernel runs on NumPy.

## How it works

1. **Sample.** One pass records every row's squared norm. After that, each query draws a few thousand rows with probability proportional to that norm: the ℓ2 sampling access that quantum-inspired algorithms are built on.
2. **Solve.** The sampled rows give the top-`k` subspace of the matrix, and the regression is solved inside it. The cost depends on the sample, not on the number of rows.
3. **Verify.** The answer is solved again from four disjoint shares of the sample and tested on fresh rows. If the shares disagree, qernel retries with more rows or returns the exact answer instead. You always get a `SolveReport` saying which path ran and why.

## Features

- **C core.** C11, OpenMP and BLAS/LAPACK, with fused kernels for the memory-bound passes and a NumPy fallback.
- **A dispatcher that only samples where it wins.** A cost model calibrated on your machine chooses between the sampled path and the exact solvers.
- **A quality gate on every answer.** Distance and loss checks on held-out rows, automatic retry, exact fallback.
- **Out-of-core data.** Memory-mapped matrices, block sampling for cold disks, and a storage calibration for the cost model.
- **A resident runtime.** `qernel-rt` keeps samplers in memory behind a Unix socket, with C and Python clients, futures and `asyncio`, ordered streams, a fair scheduler, deadlines and cancel. See [the runtime](https://github.com/Dutta-06/qernel/blob/main/docs/runtime.md).
- **A quantum-circuit simulator.** Matrix product states in C: exact sampling, reported truncation error, and a fidelity quantum kernel. See [simulating quantum circuits](https://github.com/Dutta-06/qernel/blob/main/docs/quantum.md).
- **Tested.** 1,033 Python tests, 6,207 C checks, clean under AddressSanitizer and UBSan, with a GitHub Actions workflow for Python 3.10, 3.12 and 3.13.

## Benchmarks

### Your data grows. The query time does not.

HIGGS, `k = 20`, 4 vCPUs ([details](https://github.com/Dutta-06/qernel/blob/main/docs/gpu-baselines.md)):

| rows | matrix | qernel query | exact solve (C) | qernel is faster by |
|---:|---:|---:|---:|---:|
| 1,000,000 | 112 MB | 5.6 ms | 14 ms | 2.5x |
| 3,000,000 | 336 MB | 7.0 ms | 36 ms | 5.2x |
| 10,500,000 | 1.2 GB | 5.9 ms | 120 ms | 20x |
| 31,500,000 | 3.5 GB | 6.6 ms | 411 ms | **62x** |

### When the data is bigger than the GPU's memory

One new regression target per query on a matrix held in host RAM, GPU and qernel on the same machine ([details](https://github.com/Dutta-06/qernel/blob/main/docs/gpu-baselines.md)):

| | T4 (15 GB), 28.2 GB matrix | L4 (24 GB), 28.2 GB matrix | L4 (24 GB), 32.9 GB matrix |
|---|---:|---:|---:|
| Fastest exact GPU solve we could build | 1.33 s | 0.71 s | 1.10 s |
| Exact CPU pass | 2.66 s | 1.64 s | 1.92 s |
| **qernel** | **5.2 ms** | **4.6 ms** | **4.8 ms** |
| qernel against the GPU | **254x** | **153x** | **232x** |
| Answers the quality gate trusted | 12 of 12 | 12 of 12 | 12 of 12 |

The sampler pays for itself after two queries. A hundred new targets take 2.4 s with qernel, build included, against 133 s on the T4: **56 times less waiting**.

### When the data is bigger than RAM

| | exact pass | qernel | |
|---|---:|---:|---:|
| 28.2 GB file on a machine with 16.9 GB of RAM | 25.3 s | 53 ms | **480x** |
| 1.2 GB file read from a cold disk | 2.1 to 2.4 s | 130 to 167 ms | **14x to 17x** |

### Accuracy you can check

- Within about **0.2% test RMSE** of the exact answer on YearPredictionMSD, Buzz and HIGGS ([measurements](https://github.com/Dutta-06/qernel/blob/main/docs/measurements.md)).
- On the 28 GB problem the sampled answer's RMSE is within 0.13% of the exact one, and the gate trusted 12 of 12 queries.
- On wide matrices (1,024 columns, synthetic) a query is **4.4x to 21.5x faster** than the best exact or randomized CPU baseline.

### A runtime that keeps samplers resident

- **The same bits** as the in-process core for the same seed.
- **First answer 1.5x sooner** in a new process (0.16 s against 0.25 s), because nothing is rebuilt.
- **4.2x less memory**: one 171 MB sampler serves four processes that would otherwise hold 726 MB.
- **A small query never waits behind a queue.** With 24 heavy queries ahead of it, the fair scheduler answers it in 8 ms; in arrival order it waits 377 ms.

### Quantum circuits on a CPU

Low-entanglement circuits (kicked-Ising brickwork, depth 10), time to the final state ([details](https://github.com/Dutta-06/qernel/blob/main/docs/quantum.md)):

| qubits | qernel, 4 CPU cores | dense GPU simulator, A100 | Qiskit Aer GPU, A100 |
|---:|---:|---:|---:|
| 24 | 10 ms | 23 ms (**2.3x**) | 57 ms (**5.5x**) |
| 28 | 13 ms | 472 ms (**36x**) | 829 ms (**62x**) |
| 30 | 15 ms | 1,296 ms (**86x**) | 3,510 ms (**232x**) |
| 31 | 16 ms at 32 | out of memory | no result |
| 128 | 85 ms | cannot be stored | cannot be stored |
| 1,024 | 0.57 s | cannot be stored | cannot be stored |

- On an NVIDIA L4 the dense simulator ran out of memory at 30 qubits, where qernel took 13 ms.
- A 1,000-qubit state takes **30 MiB**. A state vector would need 2^1003 bytes.
- **1,000 shots 3.2x to 5.5x faster** than Qiskit Aer's matrix-product-state method on the same CPU, from 16 to 1,024 qubits.
- On entangling Haar circuits at 48 qubits, **1.1x to 2.4x faster** than Aer and at least as accurate at every bond cap.
- Agrees with an independent dense simulator to about 1e-15, and reports what any truncation cost.

```python
from qernel.quantum import Circuit

n = 100
ghz = Circuit(n).h(0)
for q in range(n - 1):
    ghz.cx(q, q + 1)
state = ghz.run()                       # 100 qubits, a few KiB
print(state.expect_pauli({0: "Z", n - 1: "Z"}), state.sample(5, seed=1))
```

## Built for

- Tall matrices, from millions to hundreds of millions of rows, with low-rank structure.
- Many questions about the same data: new targets, new ranks, new users.
- Data that does not fit in GPU memory, and machines with no GPU at all.
- Data that does not fit in RAM.
- Low-entanglement quantum circuits at sizes no state vector can hold.

## Documentation

- [Measurements](https://github.com/Dutta-06/qernel/blob/main/docs/measurements.md): real datasets, disk-resident matrices, the quality gate, synthetic data.
- [GPU baselines](https://github.com/Dutta-06/qernel/blob/main/docs/gpu-baselines.md): a T4, an L4 and an A100, including matrices larger than the GPU's memory.
- [The standalone runtime](https://github.com/Dutta-06/qernel/blob/main/docs/runtime.md): the resident server, asynchronous launch and streams.
- [Simulating quantum circuits](https://github.com/Dutta-06/qernel/blob/main/docs/quantum.md): the simulator, the fidelity kernel, CPU and GPU comparisons.
- [Status and limits](https://github.com/Dutta-06/qernel/blob/main/docs/limits.md): the scope of every result and what is not measured yet.
- [Progress log](https://github.com/Dutta-06/qernel/blob/main/docs/progress.md) and [continuous integration](https://github.com/Dutta-06/qernel/blob/main/docs/ci.md).
- [Benchmarks](https://github.com/Dutta-06/qernel/blob/main/benchmarks/README.md): datasets and the commands that reproduce the numbers above.

## Develop

```bash
pip install -e '.[dev]' && pytest          # 1,033 tests
make -C c && make -C c test                # the C core, the runtime and the simulator
make -C c asan asan_qmps                   # the same under AddressSanitizer and UBSan
python examples/runtime_quickstart.py      # a resident sampler, queried through a socket
python examples/quantum_quickstart.py      # the circuit simulator and the fidelity kernel
```

qernel is at version 0.0.1 and its API may still change. A PyPI release under the name `qrnl` is planned (`pip install qrnl`, then `import qernel`).

## References

- E. Tang, *A quantum-inspired classical algorithm for recommendation systems*, STOC 2019, [arXiv:1807.04271](https://arxiv.org/abs/1807.04271)
- N. Chia et al., *Sampling-based sublinear low-rank matrix arithmetic framework for dequantizing quantum machine learning*, JACM 2022, [arXiv:1910.06151](https://arxiv.org/abs/1910.06151)
- J. M. Arrazola et al., *Quantum-inspired algorithms in practice*, Quantum 2020, [arXiv:1905.10415](https://arxiv.org/abs/1905.10415)
- G. Vidal, *Efficient classical simulation of slightly entangled quantum computations*, PRL 91, 147902, 2003, [arXiv:quant-ph/0301063](https://arxiv.org/abs/quant-ph/0301063)
- U. Schollwöck, *The density-matrix renormalization group in the age of matrix product states*, Annals of Physics 326, 96, 2011, [arXiv:1008.3477](https://arxiv.org/abs/1008.3477)
- Y. Zhou, E. M. Stoudenmire, X. Waintal, *What limits the simulation of quantum computers?*, Phys. Rev. X 10, 041038, 2020, [arXiv:2002.07730](https://arxiv.org/abs/2002.07730)
- V. Havlíček et al., *Supervised learning with quantum-enhanced feature spaces*, Nature 567, 209, 2019, [arXiv:1804.11326](https://arxiv.org/abs/1804.11326)
- A. Frieze, R. Kannan, S. Vempala, *Fast Monte-Carlo algorithms for finding low-rank approximations*, JACM 2004
- N. Halko, P. Martinsson, J. Tropp, *Finding structure with randomness*, SIAM Review 2011, [arXiv:0909.4061](https://arxiv.org/abs/0909.4061)

## License

Apache-2.0. See [LICENSE](https://github.com/Dutta-06/qernel/blob/main/LICENSE).
