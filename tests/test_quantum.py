import numpy as np
import pytest

from qernel import mps
from qernel.mps import MPS
from qernel.quantum import (
    CNOT,
    CZ,
    PAULI,
    SWAP,
    Circuit,
    H,
    apply_dense,
    bits_to_index,
    brickwork,
    dense_expect,
    dense_schmidt,
    entropy_from_schmidt,
    random_unitary,
    rzz,
)

EXACT = {"max_bond": 4096, "cutoff": 1e-28}


def _rng(seed=0):
    return np.random.default_rng(seed)


def _random_circuit(n, gates, rng, p_two=0.6):
    c = Circuit(n)
    for _ in range(gates):
        if n > 1 and rng.random() < p_two:
            a, b = rng.choice(n, size=2, replace=False)
            c.unitary(random_unitary(4, rng), int(a), int(b))
        else:
            c.unitary(random_unitary(2, rng), int(rng.integers(n)))
    return c


def _kron_matrix(n, u, qubits):
    dim = 2**n
    full = np.zeros((dim, dim), dtype=complex)
    k = len(qubits)
    for col in range(dim):
        bits = [(col >> (n - 1 - i)) & 1 for i in range(n)]
        sub_in = sum(bits[q] << (k - 1 - j) for j, q in enumerate(qubits))
        for sub_out in range(2**k):
            amp = u[sub_out, sub_in]
            if amp == 0:
                continue
            new = list(bits)
            for j, q in enumerate(qubits):
                new[q] = (sub_out >> (k - 1 - j)) & 1
            full[sum(b << (n - 1 - i) for i, b in enumerate(new)), col] += amp
    return full


def test_the_oracle_follows_the_documented_conventions():
    assert np.argmax(np.abs(Circuit(3).x(0).statevector())) == 0b100
    assert np.argmax(np.abs(Circuit(3).x(2).statevector())) == 0b001
    assert np.argmax(np.abs(Circuit(2).x(1).cx(1, 0).statevector())) == 0b11
    assert np.argmax(np.abs(Circuit(2).x(0).cx(1, 0).statevector())) == 0b10
    bell = Circuit(2).h(0).cx(0, 1).statevector()
    assert np.allclose(bell, [2**-0.5, 0, 0, 2**-0.5])
    assert np.allclose(Circuit(2).x(0).swap(0, 1).statevector(), [0, 1, 0, 0])


@pytest.mark.parametrize("seed", range(4))
def test_the_oracle_equals_dense_matrix_products(seed):
    rng = _rng(seed)
    n = 5
    c = _random_circuit(n, 14, rng)
    psi = np.zeros(2**n, dtype=complex)
    psi[0] = 1
    for qs, u in c.ops:
        psi = _kron_matrix(n, u, qs) @ psi
    assert np.allclose(c.statevector(), psi, atol=1e-13)


def test_the_oracle_refuses_what_does_not_fit():
    with pytest.raises(ValueError, match="does not fit"):
        Circuit(40).statevector()


def test_circuit_rejects_bad_gates():
    c = Circuit(3)
    with pytest.raises(ValueError, match="not unitary"):
        c.unitary(np.array([[1, 1], [0, 1]]), 0)
    with pytest.raises(ValueError, match="distinct"):
        c.cx(1, 1)
    with pytest.raises(ValueError, match="distinct"):
        c.cx(0, 3)
    with pytest.raises(ValueError, match="matrix"):
        c.unitary(np.eye(4), 0)
    with pytest.raises(ValueError):
        Circuit(0)
    assert len(c) == 0


def test_compile_layout():
    c = Circuit(4).h(0).cx(0, 3).rz(0.3, 2).swap(3, 1)
    qa, qb, mats = c.compile()
    assert qa.tolist() == [0, 0, 2, 3] and qb.tolist() == [-1, 3, -1, 1]
    assert mats.shape == (4 + 16 + 4 + 16,) and mats.dtype == np.complex128
    assert np.array_equal(mats[4:20], CNOT.reshape(-1))


@pytest.mark.parametrize("n,gates,seed", [(1, 6, 0), (2, 10, 1), (3, 20, 2), (6, 60, 3), (9, 90, 4), (12, 80, 5)])
def test_random_circuits_match_the_state_vector(n, gates, seed):
    c = _random_circuit(n, gates, _rng(seed))
    exact = c.statevector()
    s = c.run(**EXACT)
    assert np.allclose(s.statevector(), exact, atol=1e-12)
    assert s.norm() == pytest.approx(1.0, abs=1e-12)
    for idx in _rng(seed).integers(0, 2**n, size=6):
        bits = [(int(idx) >> (n - 1 - i)) & 1 for i in range(n)]
        assert s.amplitude(bits) == pytest.approx(exact[idx], abs=1e-12)
    assert s.info().truncation_weight < 1e-20


@pytest.mark.parametrize("n,depth,kind", [(8, 6, "haar"), (10, 10, "haar"), (12, 14, "ising"), (14, 20, "ising")])
def test_brickwork_circuits_match(n, depth, kind):
    c = brickwork(n, depth, _rng(n + depth), kind)
    assert np.allclose(c.run(**EXACT).statevector(), c.statevector(), atol=1e-12)


def test_one_qubit_gates_leave_a_product_state():
    c = Circuit(30)
    rng = _rng(7)
    for q in range(30):
        c.unitary(random_unitary(2, rng), q)
    s = c.run()
    assert s.info().bond_max == 1
    assert s.norm() == pytest.approx(1.0, abs=1e-13)
    assert all(s.entropy(k) < 1e-12 for k in range(1, 30))


def test_a_gate_on_distant_qubits_equals_swaps_around_it():
    rng = _rng(11)
    prep = _random_circuit(7, 30, rng)
    u = random_unitary(4, rng)
    far = Circuit(7)
    far.ops = list(prep.ops)
    far.unitary(u, 1, 5)
    ref = Circuit(7)
    ref.ops = list(prep.ops)
    ref.unitary(u, 1, 5)
    assert np.allclose(far.run(**EXACT).statevector(), ref.statevector(), atol=1e-12)
    rev = Circuit(7)
    rev.ops = list(prep.ops)
    rev.unitary(u, 5, 1)
    assert np.allclose(rev.run(**EXACT).statevector(), rev.statevector(), atol=1e-12)
    assert not np.allclose(rev.statevector(), ref.statevector(), atol=1e-3)


def test_pauli_strings_and_general_operators_match():
    rng = _rng(21)
    c = _random_circuit(9, 70, rng)
    exact = c.statevector()
    s = c.run(**EXACT)
    for _ in range(25):
        k = int(rng.integers(1, 5))
        sites = sorted(rng.choice(9, size=k, replace=False).tolist())
        letters = rng.choice(list("XYZ"), size=k)
        ref = dense_expect(exact, {q: PAULI[ch] for q, ch in zip(sites, letters, strict=True)})
        assert s.expect_pauli(dict(zip(sites, letters.tolist(), strict=True))) == pytest.approx(ref.real, abs=1e-12)
    ops = {2: random_unitary(2, rng) * 0.7 + 0.1, 6: rng.standard_normal((2, 2)) + 1j * rng.standard_normal((2, 2))}
    assert s.expect(ops) == pytest.approx(dense_expect(exact, ops), abs=1e-12)
    assert s.expect_pauli("I" * 9) == 1.0
    assert s.expect_pauli({}) == 1.0


def test_schmidt_values_and_entropy_at_every_cut():
    c = _random_circuit(10, 100, _rng(31))
    exact = c.statevector()
    s = c.run(**EXACT)
    for cut in range(1, 10):
        ref = dense_schmidt(exact, cut)
        got = s.schmidt(cut)
        k = min(len(ref), len(got))
        assert np.allclose(got[:k], ref[:k], atol=1e-12)
        assert s.entropy(cut) == pytest.approx(entropy_from_schmidt(ref), abs=1e-10)
    with pytest.raises(ValueError):
        s.schmidt(0)
    with pytest.raises(ValueError):
        s.schmidt(10)


def test_overlap_fidelity_and_copy():
    rng = _rng(41)
    a, b = _random_circuit(8, 60, rng), _random_circuit(8, 60, rng)
    sa, sb = a.run(**EXACT), b.run(**EXACT)
    ref = np.vdot(a.statevector(), b.statevector())
    assert sa.overlap(sb) == pytest.approx(ref, abs=1e-12)
    assert sb.overlap(sa) == pytest.approx(np.conj(ref), abs=1e-12)
    assert sa.fidelity(sb) == pytest.approx(abs(ref) ** 2, abs=1e-12)
    assert sa.fidelity(sa) == pytest.approx(1.0, abs=1e-12)
    cp = sa.copy()
    assert np.array_equal(cp.statevector(), sa.statevector())
    cp.gate1(PAULI["X"], 3)
    assert np.allclose(sa.statevector(), a.statevector(), atol=1e-12)
    assert not np.allclose(cp.statevector(), a.statevector(), atol=1e-3)
    assert cp.overlap(sa) != sa.overlap(sa)


def test_reading_does_not_change_the_state():
    c = _random_circuit(8, 50, _rng(51))
    s = c.run(**EXACT)
    before = s.statevector()
    s.entropy(4)
    s.expect_pauli("ZIIIIIIX")
    s.sample(10)
    s.schmidt(2)
    assert np.allclose(s.statevector(), before, atol=1e-13)
    s.gate2(CZ, 6, 1)
    ref = Circuit(8)
    ref.ops = list(c.ops)
    ref.cz(6, 1)
    assert np.allclose(s.statevector(), ref.statevector(), atol=1e-12)


def test_samples_follow_the_exact_distribution():
    c = _random_circuit(5, 40, _rng(61))
    p = np.abs(c.statevector()) ** 2
    shots = 200_000
    bits = c.run(**EXACT).sample(shots, seed=5)
    counts = np.bincount(bits_to_index(bits), minlength=32).astype(float)
    big = p * shots >= 10
    chi2 = (((counts[big] - p[big] * shots) ** 2) / (p[big] * shots)).sum()
    rest_e, rest_o = p[~big].sum() * shots, counts[~big].sum()
    if rest_e > 0:
        chi2 += (rest_o - rest_e) ** 2 / rest_e
    df = int(big.sum()) - 1 + (1 if rest_e > 0 else 0)
    assert chi2 < df + 6 * np.sqrt(2 * df), (chi2, df)


def test_sampling_is_deterministic_and_thread_independent():
    s = _random_circuit(12, 120, _rng(71)).run(max_bond=64)
    try:
        mps.set_threads(1)
        a = s.sample(5000, seed=9)
        mps.set_threads(4)
        b = s.sample(5000, seed=9)
    finally:
        mps.set_threads(0)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, s.sample(5000, seed=10))
    assert s.sample(0, seed=1).shape == (0, 12)
    assert s.sample(3, seed=1).dtype == np.uint8


def test_a_basis_state_always_samples_itself():
    c = Circuit(6).x(1).x(4)
    out = c.run().sample(50, seed=2)
    assert (out == np.array([0, 1, 0, 0, 1, 0])).all()


@pytest.mark.parametrize("n,depth,chi,seed", [(10, 8, 4, 0), (10, 10, 8, 1), (12, 10, 12, 2), (12, 14, 6, 3)])
def test_truncation_errors_are_reported_honestly(n, depth, chi, seed):
    c = brickwork(n, depth, _rng(seed), "haar")
    exact = c.statevector()
    s = c.run(max_bond=chi, cutoff=1e-20)
    info = s.info()
    assert info.bond_max <= chi
    assert info.truncations > 0
    assert s.norm() == pytest.approx(1.0, abs=1e-10)
    true_f = abs(np.vdot(exact, s.statevector())) ** 2
    assert 0.0 <= true_f <= 1.0 + 1e-12
    assert info.fidelity_lower_bound <= true_f + 1e-12
    assert info.fidelity_lower_bound <= info.fidelity_estimate + 1e-12 or info.fidelity_lower_bound < 1e-6
    assert info.truncation_weight > 0 and info.max_truncation_weight <= info.truncation_weight
    assert 0 < info.fidelity_estimate < 1
    w = info.truncation_weight
    assert 1 - w - 1e-12 <= info.fidelity_estimate <= np.exp(-w) + 1e-12


def test_the_bound_is_tight_when_the_truncation_is_tiny():
    c = brickwork(10, 8, _rng(5), "ising")
    exact = c.statevector()
    s = c.run(max_bond=64, cutoff=1e-10)
    info = s.info()
    true_f = abs(np.vdot(exact, s.statevector())) ** 2
    assert 1 - true_f < 1e-8
    assert info.fidelity_lower_bound <= true_f + 1e-12
    assert info.fidelity_estimate == pytest.approx(true_f, abs=1e-8)


def test_gate_counts_are_kept():
    c = Circuit(6).h(0).rx(0.3, 1).cx(0, 1).cz(2, 3).t(5).rzz(0.4, 3, 4)
    info = c.run().info()
    assert info.gates1 == 3 and info.gates2 == 3
    far = Circuit(6).cx(0, 4).run().info()
    assert far.gates2 == 1 + 2 * 3


def test_the_default_cutoff_keeps_product_like_states_small():
    g = Circuit(40).h(0)
    for q in range(39):
        g.cx(q, q + 1)
    for q in range(40):
        g.rx(0.0, q)
    assert g.run().info().bond_max == 2


def test_a_hundred_qubit_ghz_state():
    n = 100
    g = Circuit(n).h(0)
    for q in range(n - 1):
        g.cx(q, q + 1)
    s = g.run(max_bond=8)
    assert s.info().bond_max == 2 and s.info().truncations == 0
    assert s.amplitude([0] * n) == pytest.approx(2**-0.5, abs=1e-14)
    assert s.amplitude([1] * n) == pytest.approx(2**-0.5, abs=1e-14)
    assert abs(s.amplitude([0] * 50 + [1] * 50)) < 1e-14
    assert all(s.entropy(k) == pytest.approx(np.log(2), abs=1e-12) for k in (1, 25, 50, 99))
    smp = s.sample(500, seed=4)
    assert (smp.min(axis=1) == smp.max(axis=1)).all() and 0.4 < smp[:, 0].mean() < 0.6
    assert s.expect_pauli({0: "Z", 99: "Z"}) == pytest.approx(1.0, abs=1e-13)
    assert s.expect_pauli({0: "Z"}) == pytest.approx(0.0, abs=1e-13)
    assert s.expect_pauli("X" * n) == pytest.approx(1.0, abs=1e-12)
    with pytest.raises(ValueError):
        s.statevector()


def test_a_cluster_state_has_its_stabilisers_and_one_bit_of_entanglement_per_cut():
    n = 60
    c = Circuit(n)
    for q in range(n):
        c.h(q)
    for q in range(n - 1):
        c.cz(q, q + 1)
    s = c.run(max_bond=16)
    assert s.info().bond_max == 2
    for i in (1, 10, 30, 58):
        assert s.expect_pauli({i - 1: "Z", i: "X", i + 1: "Z"}) == pytest.approx(1.0, abs=1e-12)
    assert s.expect_pauli({0: "X", 1: "Z"}) == pytest.approx(1.0, abs=1e-12)
    assert s.expect_pauli(dict.fromkeys(range(5, 12), "X")) == pytest.approx(0.0, abs=1e-12)
    assert all(s.entropy(k) == pytest.approx(np.log(2), abs=1e-12) for k in range(1, n))
    smp = s.sample(40_000, seed=8)
    assert np.abs(smp.mean(axis=0) - 0.5).max() < 0.02
    assert abs(np.corrcoef(smp[:, 20], smp[:, 21])[0, 1]) < 0.03


def test_a_circuit_the_dense_oracle_cannot_hold_runs_in_milliseconds_and_stays_normalised():
    n = 64
    c = brickwork(n, 6, _rng(3), "ising")
    s = c.run(max_bond=32)
    info = s.info()
    assert info.bond_max < 32
    assert info.truncation_weight < 1e-18 and info.fidelity_estimate == pytest.approx(1.0, abs=1e-15)
    assert s.norm() == pytest.approx(1.0, abs=1e-12)
    assert abs(s.expect_pauli({10: "Z", 11: "Z"})) <= 1.0 + 1e-12


def test_bad_arguments_are_refused():
    s = MPS(4)
    with pytest.raises(ValueError):
        s.gate1(np.eye(4), 0)
    with pytest.raises(ValueError):
        s.gate2(np.eye(2), 0, 1)
    with pytest.raises(RuntimeError, match="invalid"):
        s.gate1(H, 4)
    with pytest.raises(RuntimeError, match="invalid"):
        s.gate2(CNOT, 2, 2)
    with pytest.raises(RuntimeError, match="invalid"):
        s.gate2(CNOT, 0, 9)
    with pytest.raises(ValueError):
        s.amplitude([0, 1])
    with pytest.raises(ValueError):
        s.amplitude([0, 1, 2, 0])
    with pytest.raises(ValueError, match="qubits"):
        s.run(Circuit(5))
    with pytest.raises(ValueError):
        MPS(0)
    with pytest.raises(ValueError):
        MPS(4, max_bond=0)
    with pytest.raises(ValueError):
        MPS(4, cutoff=1.5)
    with pytest.raises(ValueError):
        s.overlap(MPS(5))
    s.close()
    with pytest.raises(ValueError, match="closed"):
        s.statevector()
    s.close()


def test_status_reports_a_loaded_library():
    st = mps.status()
    assert st["available"] and st["reason"] == "ok" and st["path"]


def test_fidelity_matrix_matches_dense_overlaps():
    rng = _rng(81)
    circs = [_random_circuit(7, 40, rng) for _ in range(6)]
    states = [c.run(**EXACT) for c in circs]
    vecs = [c.statevector() for c in circs]
    ref = np.array([[abs(np.vdot(a, b)) ** 2 for b in vecs] for a in vecs])
    gram = mps.fidelity_matrix(states)
    assert np.allclose(gram, ref, atol=1e-12) and np.allclose(gram, gram.T, atol=0) and np.allclose(np.diag(gram), 1, atol=1e-12)
    cross = mps.fidelity_matrix(states[:2], states[2:])
    assert cross.shape == (2, 4) and np.allclose(cross, ref[:2, 2:], atol=1e-12)
    try:
        mps.set_threads(1)
        one = mps.fidelity_matrix(states)
        mps.set_threads(4)
        four = mps.fidelity_matrix(states)
    finally:
        mps.set_threads(0)
    assert np.array_equal(one, four) and np.array_equal(one, gram)
    with pytest.raises(ValueError):
        mps.fidelity_matrix([MPS(3), MPS(4)])


def test_run_batch_equals_running_each_circuit():
    rng = _rng(91)
    n, count = 8, 7
    circs = []
    for _ in range(count):
        c = Circuit(n)
        for q in range(n):
            c.ry(float(rng.uniform(0, 6)), q)
        for q in range(n - 1):
            c.rzz(float(rng.uniform(0, 6)), q, q + 1)
        c.cx(0, 5)
        circs.append(c)
    qa, qb, _ = circs[0].compile()
    mats = np.stack([c.compile()[2] for c in circs])
    try:
        mps.set_threads(4)
        batch = mps.run_batch(n, qa, qb, mats, max_bond=16)
    finally:
        mps.set_threads(0)
    for c, b in zip(circs, batch, strict=True):
        assert np.array_equal(b.statevector(), c.run(max_bond=16).statevector())
        assert np.allclose(b.statevector(), c.statevector(), atol=1e-12)
    with pytest.raises(ValueError):
        mps.run_batch(n, qa, qb, mats[0], max_bond=16)


def test_gate_matrices_in_the_library_are_what_they_say():
    assert np.allclose(rzz(0.7), np.diag(np.exp(-0.35j * np.array([1, -1, -1, 1]))))
    assert np.allclose(SWAP @ SWAP, np.eye(4))
    psi = np.zeros((2, 2), dtype=complex)
    psi[0, 1] = 1
    assert np.allclose(apply_dense(psi, SWAP, (0, 1)).reshape(-1), [0, 0, 1, 0])
    assert np.allclose(apply_dense(psi, SWAP, (1, 0)).reshape(-1), [0, 0, 1, 0])


def test_threads_that_come_and_go_get_the_same_results():
    from concurrent.futures import ThreadPoolExecutor

    circuits = [brickwork(10, 8, np.random.default_rng(seed), "haar") for seed in range(6)]
    want = [c.statevector() for c in circuits]

    def run(c):
        return c.run(max_bond=4096, cutoff=1e-28).statevector()

    for _ in range(3):
        with ThreadPoolExecutor(4) as pool:
            got = list(pool.map(run, circuits))
        for g, w in zip(got, want, strict=True):
            assert np.allclose(g, w, atol=1e-12)
