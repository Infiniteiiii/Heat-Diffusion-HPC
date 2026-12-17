"""Portable inference for the single-source thermal model."""

import json
from functools import lru_cache
from math import log1p, tanh
from pathlib import Path

from .plate import MATERIALS

MODEL = Path(__file__).with_name("peak_model.json")
LIMITS = {"width": (80, 140), "height": (60, 110), "thickness": (1, 4),
          "edge": (15, 40), "sourceX": (.18, .82), "sourceY": (.18, .82),
          "sourceSize": (.14, .24), "power": (2, 16)}


def inputs(case, seconds):
    material = MATERIALS[case["material"]]
    width, height = case["width"] / 1000, case["height"] / 1000
    size = case["sourceSize"]
    area = width * height * size**2
    capacity = material.density * material.heat_capacity * case["thickness"] / 1000
    adiabatic = case["power"] * seconds / (capacity * area)
    diffusion = material.diffusivity * seconds / area
    x, y = case["sourceX"], case["sourceY"]
    features = [log1p(diffusion), 1 / (1 + 4 * diffusion), width / height,
                min(x, 1-x), min(y, 1-y), size]
    return adiabatic, features


@lru_cache
def load_model():
    return json.loads(MODEL.read_text(encoding="utf8"))


def predict(case, seconds):
    if seconds == 0:
        return case["edge"]
    model = load_model()
    rise, features = inputs(case, seconds)
    values = [(v - m) / s for v, m, s in zip(features, model["center"], model["scale"])]
    fraction = model["bias"]
    for weights, offset, coefficient in zip(model["hidden"], model["offset"], model["output"]):
        activation = sum(w * v for w, v in zip(weights, values)) + offset
        fraction += coefficient * tanh(activation)
    return case["edge"] + rise * max(0, min(1, fraction))


def outside_domain(case, seconds):
    return [key for key, (low, high) in LIMITS.items() if not low <= case[key] <= high] + (
        ["time"] if seconds > 12 or 0 < seconds < 0.5 else [])
