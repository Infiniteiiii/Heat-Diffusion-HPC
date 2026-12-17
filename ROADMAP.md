# Heat Diffusion HPC and ML — project roadmap

## Objective

Build a reproducible scientific ML project for predicting transient thermal response of a thin plate with localized electronic heat sources. A verified finite-difference solver supplies simulation data; an ML surrogate predicts temperature rise, and a CPU/GPU study establishes the cost of generating that data. The primary portfolio result is a measured error-versus-latency comparison for unseen thermal configurations.

Build an interactive portfolio website, Thermal Lab, from the same simulation and inference pipeline. Visitors should be able to vary physical inputs, inspect the resulting temperature field over time, and compare measured ML and solver performance. The website is a first-class delivery goal alongside the research and engineering code.

### Target application and scope

- Model a rectangular, homogeneous thin plate with through-thickness temperature assumed uniform, constant material properties, in-plane conduction, fixed edge temperatures, and prescribed internal heating. Start with a single rectangular source; add explicit convection only after the conduction baseline is verified.
- Predict temperature rise above the reference ambient and peak temperature at a specified elapsed time. The stretch target is a spatial temperature field on a fixed normalized grid, allowing hotspot localization and thermal design comparisons.
- Use SI units (m, s, W, kg, J, K; temperature differences in K). Absolute temperatures may be entered in Celsius consistently for this linear model.
- Treat simulated results as numerical evidence within these assumptions. Experimental validation requires measured data and is outside the initial scope.

## Technical plan

The full plate model satisfies

    dT/dt = alpha * (d²T/dx² + d²T/dy²) + S(x,y)
    alpha = k / (rho * cp)
    S = q'' / (rho * cp * thickness)

where `S` is a prescribed temperature-rise rate in K/s and `q''` is the power per unit plate area in W/m². Use a uniform rectangular grid and explicit centered spatial differences. For the reference solver, preserve fixed edge values, update from the previous time step, and choose `dt` so `alpha * dt * (1/dx² + 1/dy²) <= 1/2`. Shorten the time step to end exactly at the requested physical time. The default reference safety factor is 0.9.

For parameterized electronics heating, rasterize the source by area overlap with grid control volumes and normalize the resulting weights so total source power is conserved. Keep sources inside the interior region. Report grid resolution and time-step policy alongside results. Later consider a semi-implicit solver if explicit time stepping becomes a dominant constraint.

## Milestones and acceptance criteria

| ID | Milestone | Evidence required to mark complete | Status |
| --- | --- | --- | --- |
| M0 | Establish scope and repo | README, this roadmap, reproducible run instructions for implemented features | Complete |
| M1 | Reference CPU solver | Hand-checked 1D step; 2D fixed-boundary diffusion with source-rate grid; tests for symmetry, uniform field, known mode, stability, and exact physical end time | Complete |
| M2 | Thermal configurations and NumPy solver | Typed physical configuration, localized source power mapping, deterministic inputs, field/peak outputs, grid-convergence study and reference agreement within stated tolerances; plots of transient heating | Complete for reference and NumPy CPU paths |
| W1 | Interactive thermal explorer | Browser controls for material, dimensions, source geometry/power, temperature, time and grid; solver-backed 2D heat map, 3D surface, playback, point probe, history chart and numerical details; browser interaction verification | Implemented locally; browser verification pending |
| M3 | Dataset and baseline ML | Reproducible configuration-level sampling and split manifest; train-only preprocessing; constant, linear/ridge and tree-based regressors evaluated on held-out source/material/cooling/time combinations | Complete for single-source study |
| M4 | Neural surrogate | Train and compare a small MLP against M3 baselines; if warranted, train a spatial-field surrogate; report MAE, RMSE, worst-case and percentile errors, and per-case inference latency | Complete for peak prediction |
| M5 | HPC benchmarks | Benchmark NumPy, optional compiled CPU kernels, multiprocessing for independent scenarios, and GPU computation if a compatible CUDA runtime is available; verify outputs and publish measured scaling curves | Complete for NumPy, multiprocessing and CUDA |
| W2 | ML and performance explorer | Side-by-side reference and surrogate predictions, error plots, held-out results, accuracy/runtime comparison and measured CPU/GPU scaling; expose model/domain limits | Model comparison and CPU/GPU scaling implemented, visual checks pending |
| M6 | Portfolio release | Responsive public demo with example configurations, validated results, reproducible model artifacts or training instructions, bounded workloads and deployment instructions; link from GitHub | Pending |

Prioritize M2–M4 before expanding beyond the single-source plate. M5 can proceed incrementally as soon as an optimized solver exists. Any GPU claim must be supported by an actual run.

## Interactive website goals

- Communicate the physical model through an engineering-style dashboard, with a high-resolution, fixed-color-scale temperature map, a 3D surface derived from temperature values, an animated timeline, and clickable point probes. Show units, source footprint, plate dimensions, duration, and model assumptions. Keep values and scales consistent across views.
- Provide controls for material and physical properties, plate size/thickness, source position, footprint, power, edge cooling temperature, time and resolution. Begin with the three illustrative material presets; add editable properties and multiple-source or convective cases after validation.
- Connect the local website to the actual Python solver over a JSON API, preserving a single physics implementation. Keep workloads bounded for responsiveness. Use Canvas rendering for exact numerical graphics; improve interactive surface navigation, accessible plotting, downloads and layout as the UI evolves.
- After ML training, add a comparison view with reference and predicted temperatures, actual error, inference time and solver time. If a field model is trained, plot simulation, prediction and residual fields with matching temperature scales; otherwise clearly present scalar peak predictions. Include held-out evaluation plots and model domain information.
- Add a benchmark view displaying actual results for CPU, parallel CPU and GPU where available, and allow a thermal-design search with numerical verification of the chosen configuration.
- For the public release, decide hosting based on backend needs. Deploy the Python API with request-size, compute and concurrency limits, or use a validated browser-side inference model and precomputed reference results where appropriate. A local demo does not require a hosting account.

## Dataset and ML methodology

- A configuration includes plate geometry and thickness, conductivity, density, heat capacity, edge temperature, source position and dimensions, power, initial temperature and time. Use plausible, documented ranges for a compact electronics-cooling test case. Start with a small pilot to establish cost and coverage, then increase to thousands of unique configurations if feasible.
- Store input values, solver version, grid resolution, time step, output peak temperature and field (when required), split assignments and random seed. Include a manifest and data-generation command; keep large regenerable datasets out of Git.
- Hold out complete physical configurations, including every time snapshot from a given run. Use grouped train/validation/test splits so a run cannot appear in multiple partitions. Reserve separately defined out-of-distribution groups for extrapolation tests; fit feature scaling on training only.
- Compare a training-set mean, a simple physical or linear baseline, a nonlinear tree-based regressor and an MLP. Predict peak temperature rise first. If learning a field, derive its peak from the predicted field and measure field MAE and hotspot-localization error. Use the same held-out cases in all comparisons.
- Record MAE and RMSE in K, absolute error percentiles, maximum error, model size, inference latency for single cases and batches, and speedup relative to a converged numerical reference. Document training and generation time separately. Publish actual values even when the neural model underperforms another baseline.
- For thermal design, demonstrate a bounded search over source placements or cooling settings with the chosen surrogate and re-run the numerical solver on the selected designs to check feasibility and ranking.

## HPC methodology

- Measure sequential Python and NumPy on common grids, then compare process-parallel parameter sweeps and a GPU backend at larger grid and batch sizes. Consider Numba if compatible with the environment; prefer a small dependency set.
- Match physical input, precision, grid, number of time steps and saved outputs. Validate each backend against the trusted reference before measuring speed. Perform warm-up, multiple timed trials, and report median and spread as well as device, CPU, software versions, worker count, and data-transfer policy.
- For GPU measurements, synchronize before ending timers and report end-to-end latency (including host/device transfers) alongside kernel timing when available. Report CPU-to-GPU crossover and memory limits only from measured results. Separate single-simulation acceleration from throughput of independent parameter sweeps.

## Development conventions

- Keep the reference implementation dependency-free. Introduce NumPy and Matplotlib at M2, scikit-learn at M3, and an appropriate GPU/ML framework after checking local compatibility. Use a project virtual environment and pin the working environment for reproducibility.
- `heat_diffusion/` contains importable physics, dataset, modeling and benchmarking modules as they are implemented. `tests/` contains focused numerical checks. Add experiment configurations and reports only when needed. Keep raw generated data, virtual environments and model caches out of Git.
- Each completed milestone should have a runnable command, verification results, and a clear description of what actually works. Update this roadmap and README when changing scope or completing a milestone.
- Resume claims follow evidence: record implemented methods and measured results as they are verified. Distinguish simulations from physical experiments, and planned features from completed work.

## Progress log

- Initial repository: README and project idea.
- M0/M1: implemented `step_line`, `simulate_plate`, and a runnable cooling demo. All six tests passed on Python 3.14.6 using `python -m unittest discover -s tests -v`. The 11 by 11 demonstration cooled from 100.00 °C to 27.81 °C in four 0.25 s steps. This is an illustrative initial condition, not a measured device temperature.
- Environment: Python 3.14.6 was available through its installed executable; the Windows Store alias did not launch in the development session. NumPy, scikit-learn, PyTorch and Matplotlib were not installed in that interpreter at the initial check. Use a repo-local virtual environment and verify supported package/interpreter versions for subsequent milestones.
- M2/W1: added typed material/plate/source parameters, area-overlap power mapping, optional NumPy stepping, frame snapshots and a local Thermal Lab web UI. The reference solver passed ten tests including source conservation, continuous sine-mode refinement, frame timing and API payload validation. The NumPy equivalence test was skipped because the environment could not install NumPy. JavaScript syntax validation passed. Browser preview attempts failed to connect to the local server from the browser surface.
- M2/W1: all 11 numerical tests passed using Python 3.12 and NumPy 2.3.5, including CPU backend agreement to ten decimal places. Added mouse, touch and keyboard orbit, tilt, camera reset and gradient controls. A Node smoke test checked drag, tilt limits, redraw, reset and track fill. Visual browser checks remain pending.
- M3: ran the first 300-configuration pilot with grouped splits and 1,200 observations. Ridge test MAE was 0.090 K against the solver versus 4.036 K for the training mean. See README for conditions and reproduction.
- M3/M4: expanded to 1,100 grouped configurations and 4,400 rows, including 100 wide plates. Test MAE was 0.038 K for the 16-unit network, 0.120 K for the tree and 0.137 K for ridge. Portable inference matched vectorized predictions. See README for refinement and extrapolation.
- M5/W2: recorded matched CPU benchmarks and a 169-position design study. Added live neural peak estimates, model-domain indicators, held-out metrics and CPU results to Thermal Lab. The default launcher can run inference without numerical dependencies.
- M5: measured synchronized float64 CUDA against NumPy on five grids, including transfers. The RTX 5060 Laptop GPU achieved 11.17x at 241 by 241. NumPy was faster on the two smallest grids. Results and reproduction commands are in README.
- W2/M6: added a GPU scaling chart and a standalone HTML export. The offline solver and neural model matched Python across four configurations, including every stored frame. The static site requires no hosted API. Local file preview was blocked by browser URL policy.
- Next: visually verify desktop and mobile controls and choose a publication destination. The offline export is ready to review before public hosting.
