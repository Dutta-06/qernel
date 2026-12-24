import numpy as np

from qernel.qkernel import fidelity_kernel
from qernel.quantum import Circuit, brickwork

n = 100
ghz = Circuit(n).h(0)
for q in range(n - 1):
    ghz.cx(q, q + 1)
state = ghz.run()
print(f"GHZ-{n}: bond {state.info().bond_max}, <Z_0 Z_{n - 1}> = {state.expect_pauli({0: 'Z', n - 1: 'Z'}):+.3f}, "
      f"entropy across the middle = {state.entropy(n // 2):.4f} (ln 2 = {np.log(2):.4f})")
shots = state.sample(5, seed=1)
print("five shots, one string per row (all equal, as a GHZ state must give):\n", shots[:, :12], "...")

c = brickwork(12, 8, np.random.default_rng(0), "haar")
mine = c.run(max_bond=4096, cutoff=1e-28).statevector()
exact = c.statevector()
print(f"12 qubits, Haar brickwork: largest amplitude difference from the exact state vector {np.abs(mine - exact).max():.1e}")

for chi in (4, 16, 64):
    s = brickwork(20, 12, np.random.default_rng(1), "haar").run(max_bond=chi)
    i = s.info()
    print(f"bond cap {chi:3d}: kept {i.bond_max:3d}, fidelity estimate {i.fidelity_estimate:.4f}, "
          f"rigorous lower bound {i.fidelity_lower_bound:.4f}")

rng = np.random.default_rng(2)
X = rng.uniform(0, 0.1, size=(40, 20))
K = fidelity_kernel(X, reps=2)
print(f"kernel matrix {K.shape}, symmetric: {np.array_equal(K, K.T)}, diagonal {K.diagonal().min():.3f}..{K.diagonal().max():.3f}, "
      f"mean off-diagonal {(K.sum() - len(K)) / (len(K) * (len(K) - 1)):.3f}")
