# Thermal Lab

How much cooler can a component run if you move it a few centimetres?

I built Thermal Lab to explore that question on a thin aluminum plate. You can move a heat source, change its power, and watch heat spread through the plate. A neural network estimates the hottest temperature while the simulator calculates the temperature at every point on the grid.

![Simulated temperature after ten seconds. With the source centered the peak is 30.84 °C. Moving it toward two cooled edges lowers the peak to 29.26 °C. Both maps use the same color scale.](docs/placement.png)

For this experiment, I kept the power at 8 W and held all four edges at 25 °C. Moving the source from the center toward a corner lowered the peak by **1.58 °C after ten seconds**. Heat had a shorter path to two cooled edges. That last detail matters. A different cooling arrangement could change which position works best.

## Full-field machine learning

The local and offline demos compare full temperature maps from a trained modal neural network and spectral regression with the solver. The local server supports ONNX Runtime inference and a NumPy fallback. On 1,000 held-out cases for the fixed 100 by 80 by 2 mm plate, the mean absolute field error was 0.00124 K. I trained three PyTorch U-Net variants on an RTX 5060 Laptop GPU and compared their validation curves, including a heat-equation penalty and an Optuna search. [View the recorded GPU results](docs/field-models.md#gpu-experiments). [See the experiment, limitations and training commands](docs/field-models.md).

## Try it yourself

Download or clone this repository. The demo runs with Python 3.10 or newer and includes the trained model. On Windows, double-click **start-lab.cmd**. You can also run this command from the project folder.

```sh
python -m heat_diffusion.web --port 8769
```

Open [Thermal Lab in your browser](http://127.0.0.1:8769/). The default settings reproduce the image on the left. Move **X position** and **Y position** from 50% to 20%, then click **Run simulation** to reproduce the image on the right.

Try clicking a point on the heat map and pressing play. The probe tracks that point as the plate warms up. Switch to **3D surface** and drag to rotate the field. The surface height represents temperature.

For a single file you can open offline, run `python -m heat_diffusion.export` and open `artifacts/index.html`. This version runs the simulation and neural network in your browser.

## How it works

The project starts with the two-dimensional heat equation. The plate is divided into a grid, and at each time step the finite-difference solver updates the temperature of a point based on its neighbours and the heat being supplied. Repeating this calculation gives the temperature field over time.

The same solver provides the training data for the machine learning models and a reference for checking whether a faster implementation still gives the right answer.

```mermaid
flowchart TD
    A[Heat equation] --> B[Finite-difference solver]
    B --> C[Python reference and NumPy solver]
    C --> D[CPU multiprocessing]
    C --> E[CUDA GPU solver]
    C --> F["4,400 simulated observations"]
    F --> G[Physics-based features]
    G --> H[Train and compare ML models]
    H --> I[Neural network surrogate]
    I --> J[Rank heat-source positions]
    J --> K[Verify with the simulator]
    D --> L[Performance benchmarks]
    E --> L
    C --> M[Interactive Thermal Lab]
    I --> M
    K --> M
    L --> M
```

In the browser, you can change the plate dimensions, material, power and source position, watch the temperature field evolve in 2D or as a rotatable 3D surface, and compare the neural network's peak estimate with the simulated result. The network predicts a single temperature rather than the whole field, which makes it useful for screening design alternatives before running a more detailed simulation.

## Can the network pick a good location?

The simulator answers a detailed question about one design. When comparing many designs, I often only need one number from each run, the peak temperature. I trained a small neural network to estimate that number from the plate, material, heat source and elapsed time.

I used 1,100 simulated configurations and sampled each one at four times. I kept all four readings from a plate together so the network could never see an early snapshot in training and get tested on a later snapshot of the same run.

The model also uses features based on the physics, such as how far heat can diffuse over a given time and how close the source is to a cooled edge. These help describe why otherwise similar plates can reach different temperatures.

On 150 held-out configurations, the network's mean absolute error was **0.038 °C**. A regression tree averaged 0.120 °C and ridge regression averaged 0.137 °C. On a separate set of 100 plates wider than any in training, the network averaged 0.053 °C.

The placement experiment gave me a way to check whether those errors mattered. I asked the network to rank 169 positions, then ran the full simulation at every one. The network estimated 29.02 °C at its chosen position. The solver gave 29.26 °C there and confirmed it was tied for the coolest position in the search.

## When does the GPU help?

I started with a Python loop so I could check each temperature update by hand. I then implemented the same calculation in NumPy and wrote a CUDA kernel that updates the interior of the plate in parallel.

At 81 × 81, NumPy was **24.4× faster** than the Python reference. Running 24 independent simulations across four CPU processes was **3.39× faster** than running them in sequence, excluding the time to start the processes. This is useful when generating training data or comparing a series of designs.

On my RTX 5060 Laptop GPU, NumPy won on the two smallest grids. CUDA first pulled ahead at 81 × 81. At 241 × 241, the same two seconds of simulated heating took **1.12 seconds with NumPy and 100 milliseconds with CUDA**, an 11.17× speedup including data transfers. I checked that the final temperatures agreed across all five grid sizes.

## What the model assumes

The plate has one material, a uniform temperature through its thickness and fixed edge temperatures. The heat source is rectangular and supplies constant power. The model leaves out airflow, contact resistance and changes in material properties with temperature. All reported prediction errors measure agreement with the numerical solver. I haven't tested the model against physical hardware.

## Technology stack

| Area | Tools |
| --- | --- |
| Physics and computation | Python, NumPy, finite differences |
| High-performance computing | CPU multiprocessing, NVIDIA CUDA, custom PTX kernel |
| Machine learning | NumPy, SciPy, ridge regression, regression tree, neural network |
| Interactive visualization | HTML, CSS, JavaScript, Canvas |
| Software and validation | Python HTTP server, JSON API, unittest, Node.js solver checks |

## Reproduce the results

Run `python -m unittest discover -s tests -v` from the repository root. NumPy enables the accelerated solver checks, and Node.js enables the offline browser solver comparison.

The [experiment notes](docs/experiments.md) include the training settings, test splits, placement search, benchmark commands and timing ranges. The [roadmap](ROADMAP.md) tracks remaining work.
