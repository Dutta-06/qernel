from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from qernel.subspace import choose_method, exact_top_subspace, randomized_top_subspace


def old_route(s: np.ndarray, k: int):
    r, n = s.shape
    if n <= r:
        evals, evecs = np.linalg.eigh(s.T @ s)
        top = np.argsort(evals)[::-1][:k]
        return evecs[:, top], np.sqrt(np.clip(evals[top], 0.0, None))
    _, sig, vt = np.linalg.svd(s, full_matrices=False)
    return vt[:k].T, sig[:k]


def sin_theta(v1: np.ndarray, v2: np.ndarray) -> float:
    q1, _ = np.linalg.qr(v1)
    q2, _ = np.linalg.qr(v2)
    sv = np.linalg.svd(q1.T @ q2, compute_uv=False)
    return float(np.sqrt(max(0.0, 1.0 - sv.min() ** 2)))


def best(f, reps: int) -> float:
    f()
    ts = []
    for _ in range(reps):
        t = time.perf_counter()
        f()
        ts.append(time.perf_counter() - t)
    return min(ts)


def sketch(r: int, n: int, spectrum: str, rng) -> np.ndarray:
    sv = np.r_[np.full(8, 10.0), np.full(56, 0.5)] if spectrum == "gapped" else 10.0 * 0.9 ** np.arange(64)
    u, w = rng.standard_normal((r, len(sv))), rng.standard_normal((len(sv), n))
    return (u * sv) @ w / np.sqrt(n) + 0.01 * rng.standard_normal((r, n))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--k", type=int, default=8)
    p.add_argument("--n", type=int, nargs="+", default=[128, 256, 512, 1024, 2048])
    p.add_argument("--r", type=int, nargs="+", default=[3200, 800])
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()

    rng = np.random.default_rng(0)
    lines = [
        f"k = {args.k}, float64, best of {args.reps}; times in ms; sin theta = largest principal angle vs the SVD's top-k subspace",
        "",
        "| spectrum | n | r | old | exact | iterative | iterative speedup vs old | auto picks | sin theta: exact | sin theta: iterative |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for spectrum in ("gapped", "decay 0.9"):
        for n in args.n:
            for r in args.r:
                s = sketch(r, n, spectrum, rng)
                _, _, vt = np.linalg.svd(s, full_matrices=False)
                ref = vt[: args.k].T
                t_old = best(lambda: old_route(s, args.k), args.reps)
                t_ex = best(lambda: exact_top_subspace(s, args.k), args.reps)
                t_it = best(lambda: randomized_top_subspace(s, args.k, np.random.default_rng(1)), args.reps)
                e_ex = sin_theta(ref, exact_top_subspace(s, args.k)[0])
                e_it = sin_theta(ref, randomized_top_subspace(s, args.k, np.random.default_rng(1))[0])
                lines.append(
                    f"| {spectrum} | {n} | {r} | {t_old * 1e3:.1f} | {t_ex * 1e3:.1f} | {t_it * 1e3:.1f} | {t_old / t_it:.1f}x "
                    f"| {choose_method(r, n, args.k)} | {e_ex:.0e} | {e_it:.0e} |"
                )
                print(lines[-1], flush=True)
    text = "\n".join(lines) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.with_suffix(".md").write_text(text)


if __name__ == "__main__":
    main()
