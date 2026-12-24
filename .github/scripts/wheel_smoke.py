from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

checkout = Path(sys.argv[1]).resolve()
work = Path(tempfile.mkdtemp(prefix="qrnl_smoke_"))
os.environ["QERNEL_CACHE_DIR"] = str(work / "cache")
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np

import qernel
from qernel import core, mps, native, runtime, solve
from qernel.quantum import Circuit
from qernel.synthetic import low_rank_problem

where = Path(qernel.__file__).resolve()
assert not where.is_relative_to(checkout), f"this is the source tree, not the installed wheel: {where}"
print("package:", where)

for name, st, key in (("core", core.status(), "available"), ("kernels", native.status(), "enabled"), ("simulator", mps.status(), "available")):
    assert st.get(key), f"{name} is not available: {st}"
    print(f"{name}: available")

a, b, _ = low_rank_problem(m=100_000, n=32, rank=6, decay=1.0, noise=0.05, seed=0)
sampler = qernel.make_sampler(a)
assert type(sampler).__name__ == "CoreSampler", type(sampler).__name__
x, rep = solve(a, b, k=6, sampler=sampler, eps=0.1, seed=0)
assert x.shape == (32,) and np.isfinite(x).all(), x
print(f"solve: path {rep.path}, trusted {rep.trusted}")

zz = Circuit(2).h(0).cx(0, 1).run().expect_pauli({0: "Z", 1: "Z"})
assert abs(zz - 1.0) < 1e-12, zz
print("simulator: Bell <ZZ> =", zz)

a.astype(np.float32).tofile(work / "a.f32")
b.astype(np.float64).tofile(work / "b.f64")
rt = runtime.Runtime.start(work / "s.sock")
try:
    remote = rt.sampler(rt.map_matrix(work / "a.f32", shape=a.shape, dtype="float32"))
    coef, check = remote.query(work / "b.f64", k=6, rows=3000)
    assert len(coef) == 32 and np.isfinite(coef).all()
    print("runtime: answered, trusted =", check.trusted)
finally:
    rt.shutdown()
print("wheel smoke test passed")
