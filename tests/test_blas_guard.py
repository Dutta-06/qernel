from __future__ import annotations

import ctypes
import subprocess
import sys
import threading
import time

import pytest

from qernel import core, mps

CONFIGURED = 3


def _openblas():
    try:
        lib = ctypes.CDLL("libopenblas.so.0")
        lib.openblas_get_num_threads.restype = ctypes.c_int
        lib.openblas_set_num_threads.argtypes = [ctypes.c_int]
    except (OSError, AttributeError):
        return None
    return lib


@pytest.fixture
def guard():
    blas = _openblas()
    if blas is None:
        pytest.skip("OpenBLAS's thread control is not reachable")
    c, m = core._load(), mps._load() if mps.status()["available"] else None
    if c is None or m is None or not all(hasattr(c, f"qn_blas_{w}") for w in ("enter", "leave")) or not hasattr(m, "qm_blas_enter"):
        pytest.skip("the core or the simulator is not available, or was built without the guard")
    get, setn = blas.openblas_get_num_threads, blas.openblas_set_num_threads
    original = get()
    try:
        setn(CONFIGURED)
        c.qn_blas_enter()
        held_to_one = get() == 1
        c.qn_blas_leave()
        if not held_to_one or get() != CONFIGURED:
            pytest.skip("the libraries are linked to another BLAS than this OpenBLAS")
        yield get, setn, (c.qn_blas_enter, c.qn_blas_leave), (m.qm_blas_enter, m.qm_blas_leave)
    finally:
        setn(original)


def test_overlapping_sections_of_the_two_libraries_count_together(guard):
    get, _, core_guard, sim_guard = guard
    for (a_in, a_out), (b_in, b_out) in ((core_guard, sim_guard), (sim_guard, core_guard)):
        a_in()
        b_in()
        assert get() == 1
        a_out()
        assert get() == 1, "the count was put back while the other library was still inside"
        b_out()
        assert get() == CONFIGURED, "the last one out must put back the count that was configured"


def test_nested_sections_across_the_libraries_put_the_count_back_once(guard):
    get, _, (c_in, c_out), (s_in, s_out) = guard
    c_in()
    c_in()
    s_in()
    s_out()
    c_out()
    assert get() == 1
    c_out()
    assert get() == CONFIGURED


def churn(get, core_guard, sim_guard, setn, *, cycles=40, workers=4, hold_s=0.004):
    setn(CONFIGURED)
    inside = threading.Event()
    stop = threading.Event()
    seen_while_held: list[int] = []

    def holder():
        for _ in range(cycles):
            core_guard[0]()
            inside.set()
            time.sleep(hold_s)
            inside.clear()
            core_guard[1]()
            time.sleep(0.0005)

    def worker(i):
        enter, leave = (sim_guard, core_guard)[i % 2]
        while not stop.is_set():
            enter()
            end = time.perf_counter() + 0.0002
            while time.perf_counter() < end:
                pass
            leave()

    def monitor():
        while not stop.is_set():
            if inside.is_set():
                n = get()
                if inside.is_set():
                    seen_while_held.append(n)
            time.sleep(0.0003)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(workers)] + [threading.Thread(target=monitor)]
    h = threading.Thread(target=holder)
    for t in threads:
        t.start()
    h.start()
    h.join()
    stop.set()
    for t in threads:
        t.join()
    return seen_while_held, get()


def test_sections_that_overlap_from_many_threads_leave_the_configured_count(guard):
    get, setn, core_guard, sim_guard = guard
    seen, final = churn(get, core_guard, sim_guard, setn)
    assert seen, "the monitor never sampled while the holder was inside"
    assert set(seen) == {1}, f"OpenBLAS had {sorted(set(seen))} threads while a section was open"
    assert final == CONFIGURED, f"OpenBLAS was left on {final} threads"


_ORDER = """
import ctypes, sys
from qernel import core, mps
first, second = (core, mps) if sys.argv[1] == "core" else (mps, core)
first._load(), second._load()
c, m = core._load(), mps._load()
blas = ctypes.CDLL("libopenblas.so.0")
blas.openblas_get_num_threads.restype = ctypes.c_int
blas.openblas_set_num_threads.argtypes = [ctypes.c_int]
get, setn = blas.openblas_get_num_threads, blas.openblas_set_num_threads
setn(3)
c.qn_blas_enter(); m.qm_blas_enter(); c.qn_blas_leave()
a = get()
m.qm_blas_leave()
b = get()
m.qm_blas_enter(); c.qn_blas_enter(); m.qm_blas_leave()
d = get()
c.qn_blas_leave()
print(a, b, d, get())
"""


@pytest.mark.parametrize("first", ["core", "mps"])
def test_either_library_can_be_the_one_loaded_first(guard, first):
    done = subprocess.run([sys.executable, "-c", _ORDER, first], capture_output=True, text=True, timeout=120, check=False)
    assert done.returncode == 0, done.stderr[-500:]
    assert done.stdout.split() == ["1", "3", "1", "3"], f"counts after each step with the {first} loaded first: {done.stdout}"


_REOPEN = """
import ctypes
from qernel import core, mps
c = core._load()  # the core is loaded first, so it is the process's guard
mps._load()
core.use_library(core.status()["path"])  # the same file again: the provider must not be pointed at itself
blas = ctypes.CDLL("libopenblas.so.0")
blas.openblas_get_num_threads.restype = ctypes.c_int
blas.openblas_set_num_threads.argtypes = [ctypes.c_int]
blas.openblas_set_num_threads(3)
c.qn_blas_enter(); c.qn_blas_enter(); c.qn_blas_leave()
inside = blas.openblas_get_num_threads()
c.qn_blas_leave()
print(inside, blas.openblas_get_num_threads())
"""


def test_opening_a_library_again_does_not_point_it_at_itself(guard):
    done = subprocess.run([sys.executable, "-c", _REOPEN], capture_output=True, text=True, timeout=120, check=False)
    assert done.returncode == 0, f"exit {done.returncode}: {done.stderr[-300:]}"
    assert done.stdout.split() == ["1", "3"]
