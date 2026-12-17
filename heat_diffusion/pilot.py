"""Reproducible peak-temperature regression pilot. Requires NumPy."""

import csv
import json
from pathlib import Path

import numpy as np

from .plate import HeatSource, MATERIALS, PlateConfig


def generate(seed=42, cases=300):
    rng = np.random.default_rng(seed)
    for case in range(cases):
        material = rng.choice(list(MATERIALS))
        size = rng.uniform(0.14, 0.24)
        x, y = rng.uniform(0.18, 0.82, 2)
        power = rng.uniform(2, 16)
        thickness = rng.uniform(0.001, 0.004)
        plate = PlateConfig(0.1, 0.08, thickness, MATERIALS[material], 31, 31, 25, 25)
        source = HeatSource(x * plate.width, y * plate.height, size * plate.width,
                            size * plate.height, power)
        simulation = plate.simulate(source, 6, snapshot_count=5, backend="numpy")
        split = "train" if case < cases * 0.7 else "validation" if case < cases * 0.85 else "test"
        for frame in simulation.frames[1:]:
            yield dict(case=case, split=split, material=material, thickness_m=thickness,
                       x=x, y=y, size=size, power_w=power, time_s=frame.time,
                       steps=simulation.steps, dt=simulation.time_step,
                       rise_k=max(map(max, frame.temperatures)) - plate.edge_temperature)


def features(row):
    material = MATERIALS[row["material"]]
    time = row["time_s"]
    area = 0.1 * 0.08 * row["size"] ** 2
    # Dimensionless diffusion time and a no-conduction estimate of the rise.
    fourier = material.diffusivity * time / area
    adiabatic = row["power_w"] * time / (material.density * material.heat_capacity
                                         * row["thickness_m"] * area)
    distance = min(0.1 * min(row["x"], 1-row["x"]), 0.08 * min(row["y"], 1-row["y"]))
    return [adiabatic, fourier, distance, row["size"], adiabatic / (1 + fourier),
            adiabatic / (1 + 4 * fourier), adiabatic / np.sqrt(1 + fourier)]


def metrics(truth, predictions):
    errors = np.abs(truth - predictions)
    return dict(mae=float(errors.mean()), rmse=float(np.sqrt(np.mean(errors**2))),
                p95=float(np.percentile(errors, 95)), worst=float(errors.max()))


def main():
    folder = Path("data/generated/pilot")
    folder.mkdir(parents=True, exist_ok=True)
    rows = list(generate())
    with (folder / "cases.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    x = np.array([features(row) for row in rows])
    y = np.array([row["rise_k"] for row in rows])
    splits = np.array([row["split"] for row in rows])
    train = splits == "train"
    valid = splits == "validation"
    test = splits == "test"
    center, scale = x[train].mean(axis=0), x[train].std(axis=0)
    z = (x - center) / scale
    baseline = y[train].mean()
    candidates = []
    for penalty in (0.001, 0.1, 1.0, 10.0):
        gram = z[train].T @ z[train] + penalty * np.eye(z.shape[1])
        weights = np.linalg.solve(gram, z[train].T @ (y[train] - baseline))
        prediction = baseline + z[valid] @ weights
        candidates.append((metrics(y[valid], prediction)["mae"], penalty, weights))
    validation_mae, penalty, weights = min(candidates, key=lambda candidate: candidate[0])
    report = dict(seed=42, numpy=np.__version__, grid=31, configurations=300,
                  rows=len(rows), penalty=penalty, validation_mae=validation_mae,
                  mean_test=metrics(y[test], baseline),
                  ridge_test=metrics(y[test], baseline + z[test] @ weights))
    np.savez(folder / "ridge.npz", center=center, scale=scale, intercept=baseline, weights=weights)
    summary = json.dumps(report, indent=2)
    (folder / "metrics.json").write_text(summary + "\n", encoding="utf8")
    print(summary)


if __name__ == "__main__":
    main()
