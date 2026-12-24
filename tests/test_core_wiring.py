from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from qernel import CoreSampler, Hardware, NormSampler, core, make_sampler, native, solve
from qernel.quality import ConvergenceCheck
from qernel.solvers import relative_residual, truncated_solve_gram
from qernel.synthetic import low_rank_problem

ROOT = Path(__file__).resolve().parents[1]
HW = Hardware(gflops=50.0, gbs=10.0)

needs_core = pytest.mark.skipif(
    not native._enabled or not core.available(),
    reason="C code switched off (QERNEL_NATIVE=0)" if not native._enabled else f"C core not available: {core.status()['reason']}",
)


@pytest.fixture
def core_on():
    before = core._enabled
    core.set_enabled(True)
    yield
    core.set_enabled(before)


def _problem(m=200_000, n=32, rank=4, seed=3, dtype=np.float64):
    a, b, _ = low_rank_problem(m, n, rank, noise=0.05, seed=seed)
    return a.astype(dtype), b


def _exact(a, b, k):
    return relative_residual(a, b, truncated_solve_gram(a, b, k))


def test_packaged_sources_equal_the_c_directory():
    pairs = {
        "src/qernel.c": "src/qernel/_native/core/src/qernel.c",
        "src/qk.h": "src/qernel/_native/core/src/qk.h",
        "include/qernel.h": "src/qernel/_native/core/include/qernel.h",
        "src/qrt_server.c": "src/qernel/_native/core/src/qrt_server.c",
        "src/qrt_client.c": "src/qernel/_native/core/src/qrt_client.c",
        "include/qernel_rt.h": "src/qernel/_native/core/include/qernel_rt.h",
    }
    if not (ROOT / "c" / "src" / "qernel.c").exists():
        pytest.skip("the c/ directory is not part of this checkout")
    for original, copy in pairs.items():
        assert (ROOT / "c" / original).read_bytes() == (ROOT / copy).read_bytes(), f"{copy} differs: run `make -C c sync`"


@needs_core
def test_library_loads_with_the_expected_version():
    st = core.status()
    assert st["available"] and st["reason"] == "ok" and st["threads"] >= 1
    assert core.LIB.qn_version() == core.EXPECTED_VERSION


@needs_core
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_both_engines_give_a_trusted_answer_close_to_the_exact_one(dtype, core_on):
    a, b = _problem(dtype=dtype)
    exact = _exact(a, b, 4)
    for sampler, engine in ((CoreSampler(a), "core"), (NormSampler(a), "python")):
        x, rep = solve(a, b, 4, sampler=sampler, eps=0.15, seed=0, hardware=HW, policy="sampling")
        assert rep.engine == engine and rep.path == "sampling" and rep.trusted
        assert relative_residual(a, b, x) < 1.05 * exact
        assert abs(rep.est_rel_residual - relative_residual(a, b, x)) < 0.1 * exact + 0.01
        assert rep.entries_read < 0.05 * a.size and rep.rows_sketch >= 1 and rep.subspace == "exact"


@needs_core
def test_the_sampler_chooses_the_engine(core_on):
    a, b = _problem(m=50_000)
    kw = {"eps": 0.2, "seed": 1, "hardware": HW, "policy": "sampling"}
    assert solve(a, b, 4, **kw)[1].engine == "core"
    assert solve(a, b, 4, sampler=NormSampler(a), **kw)[1].engine == "python"
    assert solve(a, b, 4, sampler=CoreSampler(a), **kw)[1].engine == "core"
    assert isinstance(make_sampler(a), CoreSampler)
    core.set_enabled(False)
    assert solve(a, b, 4, **kw)[1].engine == "python"
    assert isinstance(make_sampler(a), NormSampler)


@needs_core
def test_a_prebuilt_core_sampler_serves_many_queries(core_on):
    a, b = _problem(m=100_000)
    sampler = CoreSampler(a)
    xs = []
    for seed in range(4):
        x, rep = solve(a, b, 4, sampler=sampler, eps=0.2, seed=seed, hardware=HW, policy="sampling")
        assert rep.engine == "core" and rep.sampler_built is False and rep.entries_read < 0.1 * a.size
        xs.append(x)
    assert not np.array_equal(xs[0], xs[1])
    again, _ = solve(a, b, 4, sampler=sampler, eps=0.2, seed=0, hardware=HW, policy="sampling")
    assert np.array_equal(again, xs[0])


@needs_core
def test_core_sampler_has_the_same_total_energy_as_the_python_one():
    a, _ = _problem(m=30_000, dtype=np.float64)
    assert CoreSampler(a).fro_sq == pytest.approx(NormSampler(a).fro_sq, rel=1e-9)
    with pytest.raises(ValueError, match="all zeros"):
        CoreSampler(np.zeros((100, 4)))
    with pytest.raises(ValueError):
        CoreSampler(a, min_draws=0)


@needs_core
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("ridge", [0.0, 5.0])
def test_core_exact_solve_matches_the_python_one(dtype, ridge):
    a, b = _problem(m=20_000, n=24, dtype=dtype)
    ref = truncated_solve_gram(a, b, 4, ridge)
    assert np.linalg.norm(core.solve_exact(a, b, 4, ridge) - ref) < 1e-4 * np.linalg.norm(ref)


@needs_core
def test_the_exact_baselines_stay_on_python_whatever_the_sampler(core_on):
    a, b = _problem(m=20_000, n=24)
    for sampler in (None, NormSampler(a), CoreSampler(a)):
        x, rep = solve(a, b, 4, sampler=sampler, policy="gram", hardware=HW)
        assert rep.engine == "python" and rep.path == "gram"
        assert np.array_equal(x, truncated_solve_gram(a, b, 4))


@needs_core
def test_the_gate_still_refuses_a_flat_spectrum_on_the_core(core_on):
    a, b, _ = low_rank_problem(200_000, 128, 64, noise=0.05, balanced=True, seed=12)
    x, rep = solve(a, b, 8, sampler=CoreSampler(a), eps=0.2, seed=0, hardware=HW, min_speedup=0.0)
    assert rep.path in {"gram", "randomized"} and rep.trusted is False and rep.spread > 0.01
    assert relative_residual(a, b, x) < 1.05 * _exact(a, b, 8)
    assert rep.sampler_built is False and rep.reason.endswith("falling back")


@needs_core
def test_a_memory_map_is_sampled_in_blocks_on_the_core(tmp_path, core_on):
    a, b, _ = low_rank_problem(40_000, 16, 4, decay=1.0, noise=0.05, seed=1)
    mm = np.memmap(tmp_path / "a.dat", dtype=a.dtype, mode="w+", shape=a.shape)
    mm[:] = a
    mm.flush()
    ro = np.memmap(tmp_path / "a.dat", dtype=a.dtype, mode="r", shape=a.shape)
    x, rep = solve(ro, b, 4, sampler=CoreSampler(ro, block_rows=64, min_draws=1), eps=0.1, seed=0, policy="sampling")
    assert rep.engine == "core" and rep.path == "sampling" and rep.block_rows > 1
    assert relative_residual(a, b, x) < 1.05 * _exact(a, b, 4)
    assert CoreSampler(ro).block_rows == (64 << 10) // (16 * 8)
    assert CoreSampler(a).block_rows == 1


@needs_core
def test_core_check_gives_the_decisions_of_the_python_check():
    a, b = _problem(m=100_000)
    sampler = CoreSampler(a)
    rng = core.make_rng(5)
    for rows in (300, 700, 1500, 4000):
        _, ck = sampler.solve(b, 4, rows, rng)
        py = ConvergenceCheck(ck.spread, ck.spread_se, ck.rel_residual, ck.shrink, ck.splits, ck.val_draws, ck.excess,
                              ck.excess_se, ck.method, ck.loss_sd)
        assert ck.loss_upper() == pytest.approx(py.loss_upper(), rel=1e-12) or (np.isinf(ck.loss_upper()) and np.isinf(py.loss_upper()))
        for tol in (1e-4, 1e-2, 0.5):
            for loss_tol in (None, 1e-3, 0.03, 1.0):
                assert ck.trusted(tol, loss_tol=loss_tol) == py.trusted(tol, loss_tol=loss_tol), (rows, tol, loss_tol)
                assert abs(ck.rows_needed(rows, tol, loss_tol=loss_tol) - py.rows_needed(rows, tol, loss_tol=loss_tol)) <= 1


@needs_core
def test_inputs_the_core_cannot_read_run_on_python(core_on):
    a, b = _problem(m=40_000, n=16)
    kw = {"eps": 0.2, "seed": 0, "hardware": HW, "policy": "sampling"}
    assert not core.supported(a.astype(np.float16)) and not core.supported(np.asfortranarray(a)) and not core.supported(a[:, ::2])
    assert solve(a.astype(np.float16), b, 4, **kw)[1].engine == "python"
    assert solve(np.asfortranarray(a), b, 4, **kw)[1].engine == "python"
    assert solve(a[:, ::2], b, 4, **kw)[1].engine == "python"
    with pytest.raises(ValueError):
        CoreSampler(np.asfortranarray(a))


@needs_core
def test_target_dtype_and_memory_map(tmp_path, core_on):
    a, b = _problem(m=40_000, n=16)
    kw = {"eps": 0.2, "seed": 0, "hardware": HW, "policy": "sampling"}
    x64, rep = solve(a, b, 4, **kw)
    assert rep.engine == "core" and core.target(b, len(b)) is b
    x32, rep32 = solve(a, b.astype(np.float32), 4, **kw)
    assert rep32.engine == "core" and relative_residual(a, b, x32) < 1.05 * _exact(a, b, 4)
    path = tmp_path / "b32.dat"
    mm = np.memmap(path, dtype=np.float32, mode="w+", shape=b.shape)
    mm[:] = b
    mm.flush()
    ro = np.memmap(path, dtype=np.float32, mode="r", shape=b.shape)
    assert core.target(ro, len(b)) is None
    assert solve(a, ro, 4, **kw)[1].engine == "python"
    with pytest.raises(ValueError, match="float64"):
        solve(a, ro, 4, sampler=CoreSampler(a), **kw)
    mm64 = np.memmap(tmp_path / "b64.dat", dtype=np.float64, mode="w+", shape=b.shape)
    mm64[:] = b
    assert core.target(mm64, len(b)) is mm64
    assert x64.shape == (16,)


def _run_without(env_extra: dict, code: str) -> str:
    env = {k: v for k, v in os.environ.items() if k not in ("QERNEL_C_LIB", "QERNEL_CORE", "QERNEL_NATIVE", "CC")}
    env.update(env_extra, PYTHONPATH=str(ROOT / "src"))
    r = subprocess.run([sys.executable, "-I", "-c", code], env=env, capture_output=True, text=True, timeout=300, check=False)
    assert r.returncode == 0, r.stderr[-2000:]
    return r.stdout.strip()


_PROBE = """
import numpy as np
from qernel import Hardware, core, solve
from qernel.solvers import relative_residual, truncated_solve_gram
from qernel.synthetic import low_rank_problem
a, b, _ = low_rank_problem(60_000, 16, 3, noise=0.05, seed=2)
x, rep = solve(a, b, 3, eps=0.2, seed=0, hardware=Hardware(gflops=50.0, gbs=10.0), policy="sampling")
good = relative_residual(a, b, x) < 1.1 * relative_residual(a, b, truncated_solve_gram(a, b, 3))
print(core.status()["available"], rep.engine, rep.path, good, x.shape[0])
"""


def test_solve_works_without_a_compiler(tmp_path):
    out = _run_without({"PATH": str(tmp_path), "QERNEL_CACHE_DIR": str(tmp_path / "cache")}, _PROBE)
    assert out == "False python sampling True 16"


def test_solve_works_when_the_named_library_is_missing(tmp_path):
    out = _run_without({"QERNEL_C_LIB": str(tmp_path / "nope.so"), "QERNEL_CACHE_DIR": str(tmp_path / "cache")}, _PROBE)
    assert out == "False python sampling True 16"


@needs_core
def test_the_switches_turn_the_core_off(tmp_path):
    for env in ({"QERNEL_CORE": "0"}, {"QERNEL_NATIVE": "0"}):
        out = _run_without(env, _PROBE)
        assert out.split()[:2] == ["True", "python"], env


@pytest.fixture
def engines(monkeypatch):
    from qernel import cost_model

    seen, real = [], cost_model.estimate

    def spy(*args, **kw):
        seen.append(kw.get("engine", "python"))
        return real(*args, **kw)

    monkeypatch.setattr(cost_model, "estimate", spy)
    return seen


def _small_problem(m=20_000, n=24, seed=0):
    rng = np.random.default_rng(seed)
    a = (rng.standard_normal((m, 4)) @ rng.standard_normal((4, n)) + 0.01 * rng.standard_normal((m, n))).astype(np.float32)
    return a, rng.standard_normal(m)


@needs_core
def test_solve_prices_a_core_query_with_the_cores_model_and_a_python_one_with_the_python_model(engines, core_on):
    a, b = _small_problem()
    solve(a, b, 4, sampler=CoreSampler(a), seed=1)
    solve(a, b, 4, sampler=NormSampler(a), seed=1)
    solve(a, b, 4, seed=1)
    assert engines[0] == "core" and engines[1] == "python" and engines[2] == "core"


@needs_core
def test_solve_prices_a_query_the_core_cannot_read_with_the_python_model(engines, core_on, tmp_path):
    a, b = _small_problem()
    path = tmp_path / "b.f32"
    b.astype(np.float32).tofile(path)
    b32 = np.memmap(path, dtype=np.float32, mode="r", shape=(len(b),))
    solve(a, b32, 4, seed=1)
    solve(a, b.astype(np.float32), 4, seed=1)
    assert engines[0] == "python" and engines[1] == "core"


@needs_core
@pytest.mark.parametrize("make", [
    lambda b: b,
    lambda b: b.astype(np.float32),
    lambda b: b[::2].copy(),
    lambda b: np.asfortranarray(b[:, None])[:, 0],
    lambda b: b[:, None],
    lambda b: list(b),
])
def test_target_ok_agrees_with_target(make):
    b = make(np.random.default_rng(1).standard_normal(1000))
    assert core.target_ok(b, 1000) == (core.target(b, 1000) is not None)
