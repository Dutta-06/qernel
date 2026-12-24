import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")


def main() -> None:
    import tempfile
    from pathlib import Path

    import numpy as np

    from qernel import runtime
    from qernel.synthetic import low_rank_problem

    work = Path(tempfile.gettempdir()) / "qernel-runtime-example"
    work.mkdir(exist_ok=True)
    a_path, b_path, shape = work / "a.f32", work / "b.f64", (400_000, 64)
    if not a_path.exists():
        a, b, _ = low_rank_problem(m=shape[0], n=shape[1], rank=8, decay=1.0, noise=0.05, seed=0)
        a.astype(np.float32).tofile(a_path)
        b.astype(np.float64).tofile(b_path)

    rt = runtime.Runtime.start()
    try:
        sampler = rt.lookup("example")
        print("found the resident sampler:", sampler)
    except runtime.ServerError:
        matrix = rt.map_matrix(a_path, shape=shape, dtype="float32", name="example-matrix")
        sampler = rt.sampler(matrix, name="example")
        print(f"built the sampler in the server in {sampler.info.build_s * 1e3:.1f} ms:", sampler)

    x, check = sampler.query(b_path, k=8, rows=4000)
    print(f"answer of {len(x)} coefficients in {check.exec_s * 1e3:.2f} ms (waited {check.queue_s * 1e6:.0f} us); "
          f"trusted: {check.trusted}; check spread {check.spread:.4f} +- {check.spread_se:.4f}")

    with rt.map_buffer(b_path, length=shape[0]) as target, rt.stream() as stream:
        futures = [sampler.query_async(target, k=8, rows=4000, stream=stream, deadline=10.0) for _ in range(8)]
        stream.synchronize()
    waits = [f.result()[1].queue_s for f in futures]
    print(f"launched 8 queries without waiting; the last one waited {waits[-1] * 1e3:.1f} ms in the server for the ones before it")


if __name__ == "__main__":
    main()
