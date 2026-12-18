# Predicting a temperature map

The local Python server compares the final simulation frame with learned predictions. Install NumPy and run `python -m heat_diffusion.web --port 8769` in the same environment. The default example works with the included spectral weights. The offline export runs both full-field models in JavaScript. The Python server uses ONNX Runtime for the neural model when installed and otherwise evaluates its weights with NumPy.

The field models use a 100 by 80 by 2 mm plate, 41 by 41 nodes, one rectangular source and uniform fixed edges. Vary material, source location (15–85% per axis), footprint (8–25% of each dimension), power (2–16 W) and duration (1–15 s). Both models predict temperature rise, so changing edge and initial temperature together simply shifts the output. No solver temperatures enter inference. The server runs the solver separately to compute errors. Model time includes first-call loading and covers one final field. The solver also records intermediate frames, so these timings are unsuitable for speedup claims.

## Measured results

Seed 42 generated 10,000 independent cases with the existing NumPy finite-difference solver. Cases 1–8,000 train the models, 8,001–9,000 serve as validation and 9,001–10,000 form the test set. Each case has one final time. This measures interpolation within the specified domain. Experimental measurements and unseen plate shapes have not been evaluated.

| Spectral regression | Validation | Test |
|---|---:|---:|
| Mean absolute field error (K) | 0.001218 | 0.001242 |
| Field RMSE (K) | 0.002981 | 0.003181 |
| Worst pointwise error (K) | 0.19748 | 0.23873 |
| Mean absolute peak error (K) | 0.008145 | 0.008885 |
| 95th percentile absolute peak error (K) | 0.03998 | 0.04779 |

The fixed edges make sine modes a natural basis. Training fits a 128-knot piecewise linear response by least squares on transformed source and temperature fields. Each mode uses the logarithm of one plus its discrete decay rate times duration as the input. Inference multiplies the transformed heating rate by duration and the learned gain, then transforms back. The strong geometry assumptions make this a demanding baseline for a CNN.

## Reproduce and extend

On Windows, `train-ml.cmd` installs the optional packages in the project environment, runs tests, reuses the generated dataset when available, benchmarks peak regressors and trains the U-Net with local MLflow tracking. Install a compatible CUDA build of PyTorch first if you want GPU training. Check it with `python -c "import torch; print(torch.cuda.is_available())"`. Training defaults to CPU when CUDA is unavailable.

Individual commands from the repository root follow. Use the same interpreter for training and serving.

```sh
python -m pip install -r requirements-ml.txt
python -m heat_diffusion.fields --count 10000 --seed 42
python -m heat_diffusion.spectral
python -m unittest discover -s tests -v
python -m heat_diffusion.baselines
python -m heat_diffusion.train --device cuda --batch 128 --epochs 20 --track
python -m heat_diffusion.train --device cuda --batch 128 --epochs 20 --track --variant physics --physics 0.01
python -m heat_diffusion.train --device cuda --batch 128 --epochs 20 --track --variant tuned --trials 3 --trial-epochs 4
python -m heat_diffusion.publish_results
python -m heat_diffusion.export
```

Each training command updates its own unet.pt, unet.json and local MLflow runs.db in artifacts, artifacts/physics or artifacts/tuned. The website loads available checkpoints on the Python server. The standalone HTML includes measured results and validation curves for all three runs. Its live inference options are limited to the modal neural network and spectral regression.

The U-Net takes an 8 W reference heating map, material diffusivity and time. It rescales predictions by power and enforces zero rise at the edges. The optional physics loss compares the predicted rate of change over one solver step with diffusion and heating. The coefficient is experimental. AdamW, validation-based learning rate reduction, gradient clipping and early stopping are enabled. The server discovers artifacts/unet.pt when running with PyTorch installed.

### GPU experiments

PyTorch 2.11.0 with CUDA 12.8 ran on an NVIDIA GeForce RTX 5060 Laptop GPU. All three final training runs used batch size 128, seed 42 and a 20-epoch cap. The selected checkpoint minimized validation field MAE. Optuna evaluated three configurations for four epochs each and selected width 32 and learning rate 0.000772538. The search budget was small, and the results are from a single seed.

| Model | Best epoch | Field MAE (K) | Peak MAE (K) | Worst point (K) |
|---|---:|---:|---:|---:|
| U-Net | 20 | 0.08490 | 0.62939 | 9.741 |
| Physics-informed U-Net | 20 | 0.08964 | 0.63213 | 9.506 |
| Optuna U-Net | 19 | 0.05952 | 0.43903 | 6.810 |

The physics penalty at weight 0.01 increased mean field error in the matched comparison. The modal network remains more accurate on this geometry. For peak-only regression, XGBoost achieved 0.165 K MAE, random forest 0.198 K and ridge 2.828 K. All metrics use the same 1,000 held-out simulations. [Training histories and trial scores](gpu-results.json)


## Modal neural network and ONNX deployment

A 37-parameter network with 12 tanh units learns a shared gain for each discrete sine mode. It uses the same physical input as the piecewise linear regression. Training groups nearby log frequencies into 4,096 bins, weights each by source energy and fits all parameters using SciPy Levenberg-Marquardt least squares with an analytic Jacobian. Fitting stopped at the 250-evaluation budget. The reported scores describe that checkpoint.

The neural model achieved a 0.001236 K test field MAE and 0.008976 K peak MAE. Neither model dominates across both measures. The ONNX graph applies the learned gains and inverse sine transform to preprocessed inputs. Its maximum absolute difference from NumPy was 0.000024 K across 1,681,000 test points.

| CPU method | Median (ms) | 95th percentile (ms) |
|---|---:|---:|
| NumPy finite differences | 111.18 | 143.25 |
| Spectral regression | 4.48 | 7.08 |
| Neural network with NumPy | 6.62 | 9.78 |
| Neural network with ONNX Runtime | 5.01 | 7.08 |

These local timings include heat-source mapping and final-field computation for the centered 8 W aluminum example at 10 seconds. Five warmups precede 50 interleaved trials in randomized order. No intermediate frames, browser rendering, disk loading or HTTP overhead are timed. Absolute timings varied with system load. [Machine-readable results](modal-results.json)

To reproduce after generating the dataset, run the following commands. Re-export after changing the weights.

```sh
python -m pip install numpy scipy onnxruntime
python -m heat_diffusion.modal_net
python -m heat_diffusion.export_modal
python -m heat_diffusion.evaluate_modal
python -m heat_diffusion.export
```
