import numpy as np
import pytest

from qernel import mps
from qernel.qkernel import feature_circuit, feature_states, fidelity_kernel


def _angles(count, n, seed):
    return np.random.default_rng(seed).uniform(0, np.pi, size=(count, n))


@pytest.mark.parametrize("n,reps", [(2, 1), (4, 2), (7, 1), (9, 2), (11, 3)])
def test_states_equal_the_dense_simulation(n, reps):
    X = _angles(5, n, n + reps)
    for x, s in zip(X, feature_states(X, reps, max_bond=1 << 12, cutoff=1e-28), strict=True):
        assert np.allclose(s.statevector(), feature_circuit(x, reps).statevector(), atol=1e-12)
        assert s.norm() == pytest.approx(1.0, abs=1e-12)


@pytest.mark.parametrize("n,reps", [(5, 1), (8, 2), (12, 2)])
def test_the_kernel_equals_dense_squared_overlaps(n, reps):
    A, B = _angles(6, n, 1), _angles(4, n, 2)
    va = np.array([feature_circuit(x, reps).statevector() for x in A])
    vb = np.array([feature_circuit(x, reps).statevector() for x in B])
    want = np.abs(va.conj() @ vb.T) ** 2
    got = fidelity_kernel(A, B, reps, max_bond=1 << 12, cutoff=1e-28)
    assert got.shape == (6, 4) and np.allclose(got, want, atol=1e-12)
    gram = fidelity_kernel(A, None, reps, max_bond=1 << 12, cutoff=1e-28)
    assert np.allclose(gram, np.abs(va.conj() @ va.T) ** 2, atol=1e-12)
    assert np.array_equal(gram, gram.T) and np.allclose(np.diag(gram), 1.0, atol=1e-12)


def test_a_kernel_is_positive_semidefinite_with_values_in_zero_one():
    X = _angles(60, 10, 3)
    K = fidelity_kernel(X, reps=2)
    assert K.min() >= -1e-15 and K.max() <= 1 + 1e-12
    assert np.linalg.eigvalsh(K).min() > -1e-10


def test_identical_points_have_kernel_one_and_the_map_is_not_constant():
    x = _angles(1, 6, 4)
    K = fidelity_kernel(np.vstack([x, x, x + 0.3]), reps=2)
    assert K[0, 1] == pytest.approx(1.0, abs=1e-12)
    assert K[0, 2] < 0.999


def test_the_bond_stays_small_for_nearest_neighbour_entanglers():
    X = _angles(4, 28, 5)
    for s in feature_states(X, reps=2):
        info = s.info()
        assert info.bond_max <= 16 and info.truncation_weight < 1e-12


def test_the_result_does_not_depend_on_the_thread_count():
    X = _angles(30, 9, 6)
    try:
        mps.set_threads(1)
        one = fidelity_kernel(X, reps=2)
        mps.set_threads(4)
        four = fidelity_kernel(X, reps=2)
    finally:
        mps.set_threads(0)
    assert np.array_equal(one, four)


def test_bad_input_is_refused():
    with pytest.raises(ValueError):
        fidelity_kernel(np.zeros(5))
    with pytest.raises(ValueError):
        fidelity_kernel(np.zeros((3, 1)))
    with pytest.raises(ValueError, match="reps"):
        feature_states(np.zeros((3, 4)), reps=0)
    with pytest.raises(ValueError, match="same number"):
        fidelity_kernel(np.zeros((3, 4)), np.zeros((3, 5)))
