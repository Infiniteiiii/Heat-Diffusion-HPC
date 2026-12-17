"""Local interactive simulator; run with python -m heat_diffusion.web."""

import argparse
import importlib.util
import json
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from math import isfinite
from pathlib import Path
from time import perf_counter

from .plate import HeatSource, MATERIALS, PlateConfig
from .surrogate import load_model, outside_domain, predict


WEB_ROOT = Path(__file__).resolve().parents[1] / "web"


def run_simulation(payload: dict) -> dict:
    def number(name, low, high):
        value = payload[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value):
            raise ValueError(f"{name} must be a finite number.")
        if not low <= value <= high:
            raise ValueError(f"{name} must be between {low} and {high}.")
        return value

    material = payload.get("material")
    if material not in MATERIALS:
        raise ValueError("Unknown material.")
    resolution = number("resolution", 21, 81)
    if not isinstance(resolution, int):
        raise ValueError("Resolution must be an integer.")
    width = number("width", 50, 200) / 1000
    height = number("height", 50, 200) / 1000
    edge = number("edge", 0, 80)
    plate = PlateConfig(width, height, number("thickness", 0.5, 10) / 1000,
                        MATERIALS[material], resolution, resolution, edge, edge)
    source = HeatSource(width * number("sourceX", 0.15, 0.85),
                        height * number("sourceY", 0.15, 0.85),
                        width * number("sourceSize", 0.08, 0.25),
                        height * number("sourceSize", 0.08, 0.25),
                        number("power", 0, 30))
    duration = number("duration", 0.1, 60)
    backend = "numpy" if importlib.util.find_spec("numpy") else "python"
    steps = plate.estimated_steps(duration)
    if steps * (resolution - 2)**2 > 12_000_000 or steps > 100_000:
        raise ValueError("This configuration is too large for the interactive demo. Reduce duration or resolution, or increase plate dimensions.")
    start = perf_counter()
    result = plate.simulate(source, duration, snapshot_count=49, backend=backend)
    elapsed = perf_counter() - start
    frames = []
    for frame in result.frames:
        values = [value for row in frame.temperatures for value in row]
        weighted_sum = sum(value * (0.5 if y in (0, resolution - 1) else 1)
                           * (0.5 if x in (0, resolution - 1) else 1)
                           for y, row in enumerate(frame.temperatures) for x, value in enumerate(row))
        frames.append({"time": frame.time, "peak": max(values), "minimum": min(values),
                       "mean": weighted_sum / (resolution - 1)**2,
                       "field": [round(v, 5) for v in values]})
    report = load_model()["report"]
    start = perf_counter()
    predictions = [predict(payload, frame["time"]) for frame in frames]
    inference = perf_counter() - start
    for frame, prediction in zip(frames, predictions):
        frame["prediction"] = prediction
        frame["outsideDomain"] = outside_domain(payload, frame["time"])
    return {"report": report, "inferenceSeconds": inference,
            "rows": resolution, "columns": resolution, "steps": result.steps,
            "dt": result.time_step, "solverSeconds": elapsed, "backend": backend,
            "diffusivity": plate.material.diffusivity, "conductivity": plate.material.conductivity,
            "density": plate.material.density, "heatCapacity": plate.material.heat_capacity,
            "scaleMin": min(f["minimum"] for f in frames), "scaleMax": max(f["peak"] for f in frames),
            "frames": frames}


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(WEB_ROOT), **kwargs)

    def do_POST(self):
        if self.path != "/api/simulate":
            self.send_error(404)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 8192:
                raise ValueError("Invalid request length.")
            payload = json.loads(self.rfile.read(length))
            if not isinstance(payload, dict):
                raise ValueError("Expected a JSON object.")
            body = run_simulation(payload)
            status = 200
        except (ValueError, KeyError, TypeError) as exc:
            body, status = {"error": str(exc)}, 400
        content = json.dumps(body, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        print(f"Thermal Lab: http://127.0.0.1:{args.port}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
