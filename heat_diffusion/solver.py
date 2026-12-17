"""Explicit finite-difference heat conduction on uniform grids."""

from dataclasses import dataclass, field
from math import ceil, isfinite


@dataclass
class TemperatureFrame:
    time: float
    temperatures: list[list[float]]


@dataclass
class SimulationResult:
    temperatures: list[list[float]]
    time_step: float
    steps: int
    frames: list[TemperatureFrame] = field(default_factory=list)


def step_line(temperatures: list[float], ratio: float) -> list[float]:
    """Advance a 1D line with fixed endpoint temperatures and alpha*dt/dx²."""
    if len(temperatures) < 3:
        raise ValueError("At least three points are required.")
    if not isfinite(ratio) or not 0 <= ratio <= 0.5:
        raise ValueError("The 1D diffusion ratio must be between 0 and 0.5.")
    if not all(isfinite(value) for value in temperatures):
        raise ValueError("Temperatures must be finite.")
    updated = temperatures.copy()
    for i in range(1, len(temperatures) - 1):
        updated[i] = temperatures[i] + ratio * (
            temperatures[i - 1] - 2 * temperatures[i] + temperatures[i + 1]
        )
    return updated


def simulate_plate(
    initial: list[list[float]],
    *,
    width: float,
    height: float,
    diffusivity: float,
    duration: float,
    source_rate: list[list[float]] | None = None,
    max_time_step: float | None = None,
    snapshot_count: int = 0,
    backend: str = "python",
) -> SimulationResult:
    """Advance a rectangular plate with its initial edge temperatures fixed.

    Dimensions are in metres, diffusivity in m²/s, duration in seconds.
    Grid rows correspond to y and columns to x. Optional source_rate is
    a constant-in-time temperature rise rate (K/s) at each interior node.
    Edge heating is unsupported because the boundary temperatures are fixed.
    Requested snapshots include the initial and final field when possible.
    """
    rows = len(initial)
    columns = len(initial[0]) if rows else 0
    if rows < 3 or columns < 3 or any(len(row) != columns for row in initial):
        raise ValueError("A rectangular grid of at least 3 by 3 points is required.")
    if not all(isfinite(value) for row in initial for value in row):
        raise ValueError("Initial temperatures must be finite.")
    if any(not isfinite(value) or value <= 0 for value in (width, height, diffusivity)):
        raise ValueError("Dimensions and diffusivity must be finite and positive.")
    if not isfinite(duration) or duration < 0:
        raise ValueError("Duration must be finite and nonnegative.")
    if max_time_step is not None and (not isfinite(max_time_step) or max_time_step <= 0):
        raise ValueError("Maximum time step must be finite and positive.")
    if not isinstance(snapshot_count, int) or snapshot_count < 0 or snapshot_count == 1:
        raise ValueError("Snapshot count must be zero or at least two.")
    if backend not in ("python", "numpy", "cuda"):
        raise ValueError("Backend must be python, numpy or cuda.")

    if source_rate is None:
        source_rate = [[0.0] * columns for _ in range(rows)]
    if len(source_rate) != rows or any(len(row) != columns for row in source_rate):
        raise ValueError("Source rate must have the same shape as the temperature grid.")
    for y, row in enumerate(source_rate):
        for x, value in enumerate(row):
            if not isfinite(value):
                raise ValueError("Source rates must be finite.")
            if (y in (0, rows - 1) or x in (0, columns - 1)) and value != 0:
                raise ValueError("Source rates must be zero on fixed boundaries.")

    current = [list(map(float, row)) for row in initial]
    if duration == 0:
        frames = [TemperatureFrame(0, current)] if snapshot_count else []
        return SimulationResult(current, 0.0, 0, frames)

    dx = width / (columns - 1)
    dy = height / (rows - 1)
    x_rate = diffusivity / dx**2
    y_rate = diffusivity / dy**2
    stable_step = 0.45 / (x_rate + y_rate)
    step_limit = min(stable_step, max_time_step) if max_time_step is not None else stable_step
    steps = ceil(duration / step_limit)
    dt = duration / steps
    rx = x_rate * dt
    ry = y_rate * dt
    count = min(snapshot_count, steps + 1)
    capture = {round(i * steps / (count - 1)) for i in range(count)} if count else set()
    frames = [TemperatureFrame(0, [row.copy() for row in current])] if capture else []

    if backend == "cuda":
        from .cuda import advance
        return advance(current, source_rate, dt, steps, rx, ry, capture, frames)

    if backend == "numpy":
        import numpy as np

        array = np.array(current, dtype=np.float64)
        updated_array = array.copy()
        heating = np.array(source_rate, dtype=np.float64)[1:-1, 1:-1] * dt
        for step in range(1, steps + 1):
            center = array[1:-1, 1:-1]
            updated_array[1:-1, 1:-1] = (
                center
                + rx * (array[1:-1, :-2] - 2 * center + array[1:-1, 2:])
                + ry * (array[:-2, 1:-1] - 2 * center + array[2:, 1:-1])
                + heating
            )
            array, updated_array = updated_array, array
            if step in capture:
                frames.append(TemperatureFrame(step * dt, array.tolist()))
        return SimulationResult(array.tolist(), dt, steps, frames)

    updated = [row.copy() for row in current]

    for step in range(1, steps + 1):
        for y in range(1, rows - 1):
            for x in range(1, columns - 1):
                center = current[y][x]
                updated[y][x] = (
                    center
                    + rx * (current[y][x - 1] - 2 * center + current[y][x + 1])
                    + ry * (current[y - 1][x] - 2 * center + current[y + 1][x])
                    + dt * source_rate[y][x]
                )
        current, updated = updated, current
        if step in capture:
            frames.append(TemperatureFrame(step * dt, [row.copy() for row in current]))

    return SimulationResult(current, dt, steps, frames)
