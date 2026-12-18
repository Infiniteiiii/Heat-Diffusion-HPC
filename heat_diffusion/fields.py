"""Full-field benchmark. Each sample is an independent solver run."""
import argparse
import json
from pathlib import Path
import numpy as np
from .plate import HeatSource, MATERIALS, PlateConfig

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/generated/fields.npz"
FIT = ROOT / "data/spectral.json"
CHECKPOINT = ROOT / "artifacts/unet.pt"
N = 41


def case(row):
    material, x, y, size, power, duration = row
    plate = PlateConfig(.1, .08, .002, list(MATERIALS.values())[int(material)], N, N, 0, 0)
    source = HeatSource(.1*x, .08*y, .1*size, .08*size, power)
    return plate, source, duration


def generate(count, seed, path=DATA):
    if count < 10:
        raise ValueError("Need at least 10 independent cases")
    rng = np.random.default_rng(seed)
    rows = rng.uniform([0,.15,.15,.08,2,1], [3,.85,.85,.25,16,15], (count,6))
    rows[:,0] = np.floor(rows[:,0])
    fields = np.empty((count,N,N), dtype=np.float32)
    rates = np.empty_like(fields)
    for i,row in enumerate(rows):
        plate, source, time = case(row)
        rates[i] = plate.source_field(source)
        fields[i] = plate.simulate(source,time,backend="numpy").temperatures
        if i % 500 == 0:
            print(i, "of", count, flush=True)
    path.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(path, rows=rows, rates=rates, fields=fields, seed=seed)


def split(n):
    return slice(0,8*n//10), slice(8*n//10,9*n//10), slice(9*n//10,None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    generate(args.count,args.seed)
