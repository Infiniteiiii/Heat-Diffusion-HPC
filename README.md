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

On Windows, double-click `start-lab.cmd` or run `.\start-lab.cmd` from PowerShell in the repository root. The launcher uses the project virtual environment first, then the per-user Python installation, then Python on PATH. Keep the window open while using the website. Press Ctrl+C to stop the server.

With a working `python` command, you can also start the server directly.

```sh
python -m heat_diffusion.web --port 8769
```

Open `http://127.0.0.1:8769/`. The dashboard provides configurable plate and heat-source parameters, a solver-backed thermal map and 3D temperature surface, time playback, point probes, temperature history and live solver timings. The reference backend works with the Python standard library; NumPy is selected when installed. Material presets are approximate and the simulation assumes constant properties and fixed-temperature edges. The prototype is intended for local use.

The public portfolio version will include measured model accuracy, reference-versus-ML comparison, CPU/GPU benchmarks and a verified design optimization example.

In **3D surface**, drag horizontally to orbit and vertically to tilt. Touch and arrow keys work too. Use **Reset view** or Home to return to the initial camera. Camera changes preserve the simulation and current frame.

## Peak temperature regression pilot

With NumPy installed, run `python -m heat_diffusion.pilot` to regenerate the CSV, model weights and metrics in `data/generated/pilot/`. Tested with Python 3.12 and NumPy 2.3.5. Seed 42 generates 300 single-source configurations on a 100 by 80 mm plate, with 25 °C fixed edges, a 31 by 31 grid and four snapshots per configuration over six seconds. Material, source power, footprint, placement and plate thickness vary.

The model uses a no-conduction heating estimate, dimensionless diffusion time, source size and edge distance. All snapshots of each configuration stay together. Scaling uses 210 training cases, 45 validation cases select the ridge penalty and 45 test cases measure error on 180 snapshots.

| Model | Test MAE (K) | RMSE (K) | 95th percentile absolute error (K) | Worst absolute error (K) |
| --- | ---: | ---: | ---: | ---: |
| Training mean | 4.036 | 6.087 | 9.689 | 34.837 |
| Ridge | 0.090 | 0.129 | 0.263 | 0.651 |

These errors quantify agreement with the simulated peak temperature rise within the sampled domain. Physical measurement accuracy, generalization to other plate sizes and prediction speed remain open questions. See [ROADMAP.md](ROADMAP.md) for remaining milestones.
