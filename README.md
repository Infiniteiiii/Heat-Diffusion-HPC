# Heat Diffusion Simulator

Python simulator for transient heat conduction across a thin plate, with a trained neural surrogate for rapid thermal prediction. The reference implementation simulates a hot spot cooling over time or a prescribed heat source with fixed edge temperatures. The intended application is electronics thermal design.

The HPC question is how runtime changes as the grid and the number of simulations grow. I’ll use my first working solver as the reference for every optimization.

## Standalone website

Run `python -m heat_diffusion.export` to build `artifacts/index.html`. Open that file directly or serve it from a static host. The page includes the model, graphics and a double-precision JavaScript solver, so all controls work offline. Rebuild after changing the model or UI. The Python server remains available for reference simulations. The comparison test uses Node.js to check four cases against Python.

## Quick start

From the repository root, using Python 3.10 or newer:

```sh
python -m heat_diffusion
python -m unittest discover -s tests -v
```

The reference solver uses the Python standard library. The demo runs a one-second simulation on an 11 by 11 grid with fixed 20 °C edges and a 100 °C initial center point. It prints the initial and final peak temperatures. The tests check the hand-calculated 1D update, 2D symmetry and cooling, stability, the exact discrete sine mode, prescribed heating, and time stepping.

## Interactive Thermal Lab (local prototype)

On Windows, double-click `start-lab.cmd` or run `.\start-lab.cmd` from PowerShell in the repository root. The launcher uses the project virtual environment first, then the per-user Python installation, then Python on PATH. Keep the window open while using the website. Press Ctrl+C to stop the server.

With a working `python` command, you can also start the server directly.

```sh
python -m heat_diffusion.web --port 8769
```

Open `http://127.0.0.1:8769/`. The dashboard provides configurable plate and heat-source parameters, a solver-backed thermal map and 3D temperature surface, time playback, point probes, temperature history and live solver timings. The reference backend works with the Python standard library; NumPy is selected when installed. Material presets are approximate and the simulation assumes constant properties and fixed-temperature edges. The prototype is intended for local use.

The website compares simulated peaks with neural estimates at each frame. The model ships as JSON and runs with standard Python. Training and CPU benchmarking require additional packages.

In **3D surface**, drag horizontally to orbit and vertically to tilt. Touch and arrow keys work too. Use **Reset view** or Home to return to the initial camera. Camera changes preserve the simulation and current frame.

## Expanded thermal experiment

Use Python 3.12 with NumPy 2.3.5 and SciPy 1.18.0 to reproduce the training run. The experiment rewrites the bundled model. Set OPENBLAS_NUM_THREADS to 1 for the original training configuration.

```sh
python -m heat_diffusion.experiment
python -m heat_diffusion.benchmark
python -m heat_diffusion.design
```

The seed-2026 study generated 4,400 observations from 1,100 configurations on a 41 by 41 grid. Each simulation contributed four snapshots. The grouped split used 700 training, 150 validation, 150 test and 100 extra-wide cases. Width varied from 80 to 140 mm during training and from 155 to 190 mm on the separate extrapolation set. Height ranged from 60 to 110 mm, thickness from 1 to 4 mm, power from 2 to 16 W and edge temperature from 15 to 40 degrees Celsius. Each plate began at edge temperature. Run durations spanned 2.2 to 12 seconds. See `surrogate.LIMITS` for remaining bounds.

Learned models predict the fraction of adiabatic temperature rise retained at the hotspot using dimensionless diffusion time, aspect ratio, footprint and edge proximity. Only training data determines scaling. Validation MAE selected ridge penalty 10, tree depth 13 and 16 tanh units for the single-hidden-layer network. L-BFGS-B reached its 350-iteration budget. Both test sets were excluded from selection.

| Model | Test MAE (K) | RMSE (K) | 95th percentile absolute error (K) | Worst (K) | Wide MAE (K) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Training mean | 3.789 | 5.614 | 9.729 | 39.268 | 3.414 |
| Adiabatic estimate | 14.239 | 25.093 | 52.959 | 160.871 | 10.011 |
| Ridge | 0.137 | 0.256 | 0.476 | 2.680 | 0.234 |
| Regression tree | 0.120 | 0.232 | 0.413 | 2.524 | 0.234 |
| Neural network | 0.038 | 0.074 | 0.132 | 0.831 | 0.053 |

Portable inference averaged 16.8 microseconds per peak across 4,400 rows in one run. Its outputs matched NumPy predictions across the dataset. Mean absolute changes in final peak for the first 12 training cases were 0.00735 K from 41 to 81 nodes per side and 0.00229 K from 81 to 161. These comparisons concern numerical agreement. Experimental device validation remains open.

## CPU performance and placement search

On Intel family 6 model 183, five timed trials after warm-up gave the following median and min-max elapsed times in milliseconds for a 100 by 80 by 2 mm aluminum plate with an 8 W source over two simulated seconds. Timings include setup and final field conversion. Fields agreed within 1e-10 K.

| Grid | Python | NumPy | Median speedup |
| --- | ---: | ---: | ---: |
| 21 by 21 | 2.60 (2.09-3.08) | 0.59 (0.58-0.65) | 4.4x |
| 41 by 41 | 33.09 (32.38-34.28) | 2.89 (2.85-3.72) | 11.5x |
| 81 by 81 | 527.56 (525.51-533.04) | 21.66 (20.46-22.65) | 24.4x |

A sweep of 24 independent 61 by 61 simulations took 223.95 ms sequentially, 117.95 ms with two workers and 66.07 ms with four. This includes result transfer and excludes pool startup.

For a 10 second run with 25 degree Celsius edges, the network ranked 169 placements of a 20 by 16 mm source at 5 percentage point increments from 20% to 80% on each axis. The 41 by 41 solver checked every position. A minimum occurred at (20%, 20%), with a simulated peak of 29.26 degrees Celsius versus 30.84 at the center. Symmetric placements tie. Fixed-temperature edges favor positions near the boundary.

## Peak temperature regression pilot

With NumPy installed, run `python -m heat_diffusion.pilot` to regenerate the CSV, model weights and metrics in `data/generated/pilot/`. Tested with Python 3.12 and NumPy 2.3.5. Seed 42 generates 300 single-source configurations on a 100 by 80 mm plate, with 25 °C fixed edges, a 31 by 31 grid and four snapshots per configuration over six seconds. Material, source power, footprint, placement and plate thickness vary.

The model uses a no-conduction heating estimate, dimensionless diffusion time, source size and edge distance. All snapshots of each configuration stay together. Scaling uses 210 training cases, 45 validation cases select the ridge penalty and 45 test cases measure error on 180 snapshots.

| Model | Test MAE (K) | RMSE (K) | 95th percentile absolute error (K) | Worst absolute error (K) |
| --- | ---: | ---: | ---: | ---: |
| Training mean | 4.036 | 6.087 | 9.689 | 34.837 |
| Ridge | 0.090 | 0.129 | 0.263 | 0.651 |

These errors quantify agreement with the simulated peak temperature rise within the sampled domain. Physical measurement accuracy, generalization to other plate sizes and prediction speed remain open questions. See [ROADMAP.md](ROADMAP.md) for remaining milestones.

## CUDA scaling study

Run `python -m heat_diffusion.benchmark --cuda` with NumPy and an NVIDIA driver supporting PTX 7.0 and compute capability 7.5 or newer. The optional backend uses device 0 and compiles the bundled PTX through the CUDA driver. Use `backend="cuda"` in `PlateConfig.simulate` for GPU runs. The interactive website runs on the CPU and displays the recorded GPU measurements.

The RTX 5060 Laptop GPU (driver 621.14) and NumPy 2.3.5 ran the same 2 s aluminum plate problem in float64. Measurements include setup, host-to-device copies, loop execution, synchronization, device-to-host transfer and final conversion. One-time initialization and compilation occurred before timing. Each row gives the median and range over five warm trials in milliseconds. Each final field agreed within 1e-10 K absolute tolerance.

| Grid | NumPy ms | CUDA ms | NumPy time / CUDA time |
| --- | ---: | ---: | ---: |
| 21 by 21 | 0.63 (0.63-0.69) | 1.15 (1.14-1.32) | 0.55x |
| 41 by 41 | 3.07 (3.04-3.19) | 3.72 (3.65-4.07) | 0.83x |
| 81 by 81 | 22.95 (22.39-23.81) | 11.38 (10.59-12.07) | 2.02x |
| 161 by 161 | 218.64 (218.45-220.43) | 46.50 (36.79-47.12) | 4.70x |
| 241 by 241 | 1122.73 (1052.90-1146.57) | 100.47 (89.85-126.15) | 11.17x |

On this workload, the first measured GPU advantage occurred at 81 nodes per side. The smaller grids favored NumPy. The earlier CPU-only results came from a separate run.
