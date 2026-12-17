"""Check an ML-ranked placement search against every candidate in a small grid."""

from itertools import product

from .experiment import simulate
from .surrogate import predict


def main():
    case = dict(width=100, height=80, thickness=2, edge=25, sourceSize=.20,
                material="aluminum", power=8, duration=10)
    candidates = []
    for x, y in product(range(20, 81, 5), repeat=2):
        config = dict(case, sourceX=x/100, sourceY=y/100)
        predicted = predict(config, config["duration"])
        actual = max(map(max, simulate(config, 41).temperatures))
        candidates.append((predicted, actual, x, y))
    selected = min(candidates)
    optimal = min(candidates, key=lambda item: item[1])
    center = next(item for item in candidates if item[2:] == (50, 50))
    print(f"{len(candidates)} positions, x and y in percent of dimensions")
    for label, result in [("Center", center), ("ML choice", selected), ("Solver minimum", optimal)]:
        predicted, actual, x, y = result
        print(f"{label} ({x}, {y}): predicted {predicted:.5f} C, simulated {actual:.5f} C")
    print(f"Regret: {selected[1] - optimal[1]:.6f} K")


if __name__ == "__main__":
    main()
