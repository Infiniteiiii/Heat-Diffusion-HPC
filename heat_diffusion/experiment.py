"""Run the grouped thermal surrogate experiment with NumPy and SciPy."""

import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import minimize

from .pilot import metrics
from .plate import MATERIALS, HeatSource, PlateConfig
from .surrogate import LIMITS, MODEL, inputs, load_model, predict


def simulate(case, grid):
    width, height = case["width"] / 1000, case["height"] / 1000
    plate = PlateConfig(width, height, case["thickness"] / 1000, MATERIALS[case["material"]],
                        grid, grid, case["edge"], case["edge"])
    source = HeatSource(width * case["sourceX"], height * case["sourceY"],
                        width * case["sourceSize"], height * case["sourceSize"], case["power"])
    return plate.simulate(source, case["duration"], backend="numpy", snapshot_count=5)


def generate():
    rng = np.random.default_rng(2026)
    for split, count in [("train", 700), ("validation", 150), ("test", 150), ("wide", 100)]:
        for index in range(count):
            case = {key: rng.uniform(*bounds) for key, bounds in LIMITS.items()}
            if split == "wide":
                case["width"] = rng.uniform(155, 190)
            case.update(material=str(rng.choice(list(MATERIALS))), duration=rng.uniform(2.2, 12))
            result = simulate(case, 41)
            for frame in result.frames[1:]:
                yield dict(case, group=f"{split}-{index}", split=split, seconds=frame.time,
                           steps=result.steps, dt=result.time_step,
                           target=max(map(max, frame.temperatures)) - case["edge"])


def tree_fit(x, y, depth):
    """Least-squares regression tree with at least eight observations per leaf."""
    if depth == 0 or len(y) < 16:
        return float(y.mean())
    best_score = -np.inf
    for feature in range(x.shape[1]):
        order = x[:, feature].argsort()
        values = x[order, feature]
        total = y[order].cumsum()
        cuts = np.flatnonzero(values[:-1] < values[1:]) + 1
        cuts = cuts[(cuts >= 8) & (cuts <= len(y)-8)]
        if not cuts.size:
            continue
        left = total[cuts-1]
        scores = left**2 / cuts + (total[-1]-left)**2 / (len(y)-cuts)
        k = scores.argmax()
        if scores[k] > best_score:
            best_score = scores[k]
            column, threshold = feature, values[cuts[k]]
    if best_score == -np.inf:
        return float(y.mean())
    mask = x[:, column] < threshold
    return (column, threshold, tree_fit(x[mask], y[mask], depth-1),
            tree_fit(x[~mask], y[~mask], depth-1))


def tree_predict(tree, row):
    while isinstance(tree, tuple):
        column, threshold, left, right = tree
        tree = left if row[column] < threshold else right
    return tree


def fit_network(x, y, width):
    # Fit the fraction of adiabatic heating retained at the peak.
    n = x.shape[1]
    rng = np.random.default_rng(42)
    initial = np.r_[rng.normal(0, .2, (n+1)*width), np.zeros(width), y.mean()]

    def unpack(params):
        return (params[:n*width].reshape(n, width), params[n*width:(n+1)*width],
                params[(n+1)*width:-1], params[-1])

    def objective(params):
        weights, offset, output, bias = unpack(params)
        hidden = np.tanh(x @ weights + offset)
        residual = hidden @ output + bias - y
        delta = residual[:, None] * output * (1-hidden**2)
        gradient = np.r_[(x.T @ delta).ravel(), delta.sum(axis=0), hidden.T @ residual, residual.sum()]
        return .5 * residual @ residual, gradient

    fit = minimize(objective, initial, method="L-BFGS-B", jac=True, options={"maxiter": 350})
    if not np.isfinite(fit.fun) or fit.status not in (0, 1):
        raise RuntimeError(fit.message)
    return unpack(fit.x), fit.nit


def main():
    folder = Path("data/generated/expanded")
    folder.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    rows = list(generate())
    generation = perf_counter() - start
    with (folder / "cases.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    raw = [inputs(row, row["seconds"]) for row in rows]
    rise = np.array([item[0] for item in raw])
    x = np.array([item[1] for item in raw])
    target = np.array([row["target"] for row in rows])
    split = np.array([row["split"] for row in rows])
    train, valid = split == "train", split == "validation"
    center, scale = x[train].mean(axis=0), x[train].std(axis=0)
    x = (x - center) / scale
    y = target[train] / rise[train]
    predictions = {"mean": np.full_like(target, target[train].mean()), "adiabatic": rise}
    choices = {}

    def select(name, candidates):
        def score(candidate):
            return np.mean(abs(candidate[1][valid] - target[valid]))
        choice = min(candidates, key=score)
        choices[name] = choice[0]
        predictions[name] = choice[1]
        return choice

    design = np.column_stack([x, np.ones(len(x))])
    penalty = np.eye(design.shape[1])
    penalty[-1, -1] = 0
    ridge = []
    for strength in (.001, .1, 1, 10):
        weights = np.linalg.solve(design[train].T @ design[train] + strength * penalty,
                                  design[train].T @ y)
        ridge.append((strength, rise * np.clip(design @ weights, 0, 1)))
    select("ridge", ridge)
    trees = []
    for depth in (5, 9, 13):
        tree = tree_fit(x[train], y, depth)
        trees.append((depth, rise * np.clip([tree_predict(tree, v) for v in x], 0, 1)))
    select("tree", trees)
    nets = []
    for width in (8, 16):
        params, iterations = fit_network(x[train], y, width)
        weights, offset, output, bias = params
        fraction = np.tanh(x @ weights + offset) @ output + bias
        nets.append((width, rise * np.clip(fraction, 0, 1), params, iterations))
    _, expected, params, iterations = select("mlp", nets)
    weights, offset, output, bias = params
    model = dict(center=center.tolist(), scale=scale.tolist(), hidden=weights.T.tolist(),
                 offset=offset.tolist(), output=output.tolist(), bias=float(bias))
    scores = {key: {name: metrics(target[split == key], values[split == key])
                    for name, values in predictions.items()} for key in ("validation", "test", "wide")}
    # Refine the same heated cases using the same end time.
    refinement = []
    for row in rows[3:48:4]:
        peaks = [max(map(max, simulate(row, grid).temperatures)) for grid in (41, 81, 161)]
        refinement.append([abs(peaks[0]-peaks[1]), abs(peaks[1]-peaks[2])])
    report = dict(seed=2026, grid=41, rows=len(rows), choices=choices, iterations=iterations,
                  scores=scores, refinement_mean_k=np.mean(refinement, axis=0).tolist())
    model["report"] = report
    MODEL.write_text(json.dumps(model, indent=2) + "\n", encoding="utf8")
    load_model.cache_clear()
    start = perf_counter()
    exported = [predict(row, row["seconds"]) - row["edge"] for row in rows]
    micros = (perf_counter()-start) * 1e6 / len(rows)
    np.testing.assert_allclose(exported, expected, atol=1e-10)
    print(f"Generation {generation:.2f}s, portable inference {micros:.1f} us/row")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
