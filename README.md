# Heat Diffusion Simulator

I’m building a Python simulator for heat spreading across a thin plate. The first 2D demo will show a hot spot cooling over time. Later, I’ll vary the heat source or edge cooling and compare how the plate responds.

The HPC question is how runtime changes as the grid and the number of simulations grow. I’ll use my first working solver as the reference for every optimization.

## First milestone

Simulate heat diffusion along a line with five temperature values. Start with a hot center and keep the two ends at fixed temperatures. Write a loop that computes each new interior temperature from the previous step, using a separate list for the updated values. Check the first step by hand and verify that the result stays symmetric.

## Roadmap

1. **Build a reference solver.** Extend the 1D script to a 2D plate using explicit finite differences. Document the grid spacing, time step, and boundary conditions. Check that a uniform plate stays uniform when its edges are held at the same temperature.
2. **Vectorize with NumPy.** Update the interior grid using array operations. Verify that it matches the reference solver within a documented tolerance. Benchmark both solvers on the same grids, with the same initial conditions and step counts.
3. **Parallelize a parameter sweep.** Run independent plate simulations across CPU processes. Measure total runtime and speedup at different worker counts. Report when process overhead outweighs the savings.
4. **Try GPU computing.** Once the CPU benchmarks are in place, test a GPU version for large single grids or batches. Report end-to-end time, including data transfers, and compare against the optimized CPU baseline.
5. **Train an ML surrogate.** Use solver runs to train a small model that predicts peak plate temperature at a fixed time from heat-source and cooling settings. Hold out entire configurations, compare against a simple baseline, and report both prediction error and inference time.

## Planned demo

An animation of the plate cooling, a table comparing solver runtimes, and a short write-up showing where each optimization helped.

## Status

Planning. The first milestone uses Python lists and loops.
