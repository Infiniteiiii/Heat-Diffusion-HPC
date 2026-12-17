# Heat Diffusion Simulator

Python simulator for transient heat conduction across a thin plate, with a planned machine learning surrogate for rapid thermal prediction. The reference implementation simulates a hot spot cooling over time or a prescribed heat source with fixed edge temperatures. The intended application is electronics thermal design.

The HPC question is how runtime changes as the grid and the number of simulations grow. I’ll use my first working solver as the reference for every optimization.

## Quick start

From the repository root, using Python 3.10 or newer:

```sh
python -m heat_diffusion
python -m unittest discover -s tests -v
```

The reference solver uses the Python standard library. The demo runs a one-second simulation on an 11 by 11 grid with fixed 20 °C edges and a 100 °C initial center point. It prints the initial and final peak temperatures. The tests check the hand-calculated 1D update, 2D symmetry and cooling, stability, the exact discrete sine mode, prescribed heating, and time stepping.

## Roadmap

1. **Build a reference solver.** Implemented 1D and 2D explicit finite differences with fixed boundary temperatures, prescribed 2D source rates and stable time steps.
2. **Parameterize and vectorize.** Add physical material and heat-source settings, update the interior grid using NumPy, and verify agreement with the reference solver.
3. **Build the dataset and train regression baselines.** Generate deterministic simulations, hold out entire configurations, and predict peak temperature rise from design parameters and elapsed time.
4. **Train a neural surrogate.** Compare a small MLP and, if warranted, a spatial temperature-field model against the regression baselines. Report prediction error and inference time.
5. **Benchmark CPU and GPU computing.** Compare sequential and parallel CPU performance with a compatible GPU backend, including transfer costs and numerical agreement.

## Planned demo

### Interactive Thermal Lab (local prototype)

Run the web interface from the repository root:

```sh
python -m heat_diffusion.web --port 8769
```

Open `http://127.0.0.1:8769/`. The dashboard provides configurable plate and heat-source parameters, a solver-backed thermal map and 3D temperature surface, time playback, point probes, temperature history and live solver timings. The reference backend works with the Python standard library; NumPy is selected when installed. Material presets are approximate and the simulation assumes constant properties and fixed-temperature edges. The prototype is intended for local use.

The public portfolio version will include measured model accuracy, reference-versus-ML comparison, CPU/GPU benchmarks and a verified design optimization example.

## Status

The reference solver, parameterized heat-source configurations and local visualization prototype are implemented. Ten tests pass and the NumPy agreement test is available but was skipped in the initial environment. Browser visual verification, ML training and performance benchmarking are tracked in [ROADMAP.md](ROADMAP.md), which records acceptance criteria and ongoing progress.
