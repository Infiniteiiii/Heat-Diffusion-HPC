"""Measure CPU latency and steady-state process throughput with matched workloads."""

import argparse
import json
import platform
from concurrent.futures import ProcessPoolExecutor
from statistics import median
from time import perf_counter

import numpy as np

from .plate import HeatSource, MATERIALS, PlateConfig


def solve(job):
    grid, backend, x = job
    plate = PlateConfig(.1, .08, .002, MATERIALS["aluminum"], grid, grid, 25, 25)
    source = HeatSource(x, .04, .02, .016, 8)
    return plate.simulate(source, 2, backend=backend).temperatures


def measure(run):
    run()
    samples = []
    for _ in range(5):
        start = perf_counter()
        run()
        samples.append((perf_counter() - start) * 1000)
    return {"median_ms": median(samples), "min_ms": min(samples), "max_ms": max(samples)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cuda", action="store_true", help="Compare CUDA and NumPy on device 0")
    args = parser.parse_args()
    results = {"cpu": platform.processor(), "numpy": np.__version__, "single": {}, "sweep": {}}
    if args.cuda:
        for grid in (21, 41, 81, 161, 241):
            expected = solve((grid, "numpy", .05))
            actual = solve((grid, "cuda", .05))
            np.testing.assert_allclose(expected, actual, atol=1e-10, rtol=0)
            results["single"][grid] = {
                backend: measure(lambda: solve((grid, backend, .05)))
                for backend in ("numpy", "cuda")
            }
        print(json.dumps(results, indent=2))
        return
    for grid in (21, 41, 81):
        reference = solve((grid, "python", .05))
        np.testing.assert_allclose(reference, solve((grid, "numpy", .05)), atol=1e-10, rtol=0)
        results["single"][grid] = {}
        for backend in ("python", "numpy"):
            results["single"][grid][backend] = measure(lambda: solve((grid, backend, .05)))

    jobs = [(61, "numpy", .02 + index * .0025) for index in range(24)]
    sequential = [solve(job) for job in jobs]
    results["sweep"]["serial"] = measure(lambda: [solve(job) for job in jobs])
    for workers in (2, 4):
        with ProcessPoolExecutor(max_workers=workers) as pool:
            def sweep():
                return list(pool.map(solve, jobs))
            np.testing.assert_allclose(sequential, sweep(), atol=1e-10, rtol=0)
            results["sweep"][str(workers)] = measure(sweep)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
