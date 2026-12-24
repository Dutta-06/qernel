from qernel import make_sampler, solve
from qernel.solvers import relative_residual, truncated_solve_gram
from qernel.synthetic import low_rank_problem

a, b, _ = low_rank_problem(m=400_000, n=128, rank=8, decay=1.0, noise=0.05, seed=0)

sampler = make_sampler(a)
x, report = solve(a, b, k=8, sampler=sampler, eps=0.1, seed=0)

print(f"path:            {report.path} (engine: {report.engine})")
print(f"why:             {report.reason}")
print(f"entries read:    {report.entries_read / a.size:.2%} of A")
print(f"held-out resid.: {report.est_rel_residual:.4f} (estimated on fresh rows; spread {report.spread:.4f} +- {report.spread_se:.4f})")
print(f"exact resid.:    {relative_residual(a, b, x):.4f}")
print(f"best possible:   {relative_residual(a, b, truncated_solve_gram(a, b, 8)):.4f} (rank-8 exact)")
