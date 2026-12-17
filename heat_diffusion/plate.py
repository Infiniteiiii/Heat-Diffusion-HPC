"""Physical plate parameters and conservative rectangular heat-source mapping."""

from dataclasses import dataclass
from math import ceil, isfinite

from .solver import SimulationResult, simulate_plate


@dataclass(frozen=True)
class Material:
    conductivity: float
    density: float
    heat_capacity: float

    def __post_init__(self):
        if any(not isfinite(v) or v <= 0 for v in (self.conductivity, self.density, self.heat_capacity)):
            raise ValueError("Material properties must be finite and positive.")

    @property
    def diffusivity(self) -> float:
        return self.conductivity / (self.density * self.heat_capacity)


MATERIALS = {
    "aluminum": Material(205.0, 2700.0, 900.0),
    "copper": Material(385.0, 8960.0, 385.0),
    "steel": Material(45.0, 7850.0, 480.0),
}


@dataclass(frozen=True)
class HeatSource:
    x: float
    y: float
    width: float
    height: float
    power: float

    def __post_init__(self):
        if not all(isfinite(v) for v in (self.x, self.y, self.width, self.height, self.power)):
            raise ValueError("Heat-source parameters must be finite.")
        if self.width <= 0 or self.height <= 0 or self.power < 0:
            raise ValueError("Source dimensions must be positive and power nonnegative.")


@dataclass(frozen=True)
class PlateConfig:
    width: float
    height: float
    thickness: float
    material: Material
    rows: int
    columns: int
    initial_temperature: float
    edge_temperature: float

    def __post_init__(self):
        if any(not isfinite(v) or v <= 0 for v in (self.width, self.height, self.thickness)):
            raise ValueError("Plate dimensions must be finite and positive.")
        if any(not isfinite(v) for v in (self.initial_temperature, self.edge_temperature)):
            raise ValueError("Temperatures must be finite.")
        if any(not isinstance(v, int) or isinstance(v, bool) or v < 3 for v in (self.rows, self.columns)):
            raise ValueError("Grid dimensions must be integers of at least three.")

    @property
    def dx(self) -> float:
        return self.width / (self.columns - 1)

    @property
    def dy(self) -> float:
        return self.height / (self.rows - 1)

    def estimated_steps(self, duration: float) -> int:
        if not isfinite(duration) or duration < 0:
            raise ValueError("Duration must be finite and nonnegative.")
        rate = self.material.diffusivity * (1 / self.dx**2 + 1 / self.dy**2)
        return ceil(duration / (0.45 / rate))

    def initial_field(self) -> list[list[float]]:
        field = [[self.edge_temperature] * self.columns for _ in range(self.rows)]
        for y in range(1, self.rows - 1):
            field[y][1:-1] = [self.initial_temperature] * (self.columns - 2)
        return field

    def source_field(self, source: HeatSource) -> list[list[float]]:
        """Distribute total watts over interior control volumes by area overlap."""
        left, right = source.x - source.width / 2, source.x + source.width / 2
        bottom, top = source.y - source.height / 2, source.y + source.height / 2
        tolerance = max(self.width, self.height) * 1e-12
        if (left < self.dx / 2 - tolerance or right > self.width - self.dx / 2 + tolerance
                or bottom < self.dy / 2 - tolerance or top > self.height - self.dy / 2 + tolerance):
            raise ValueError("Keep the source completely inside interior grid control volumes.")
        capacity = self.material.density * self.material.heat_capacity * self.thickness * self.dx * self.dy
        area = source.width * source.height
        rates = [[0.0] * self.columns for _ in range(self.rows)]
        for y in range(1, self.rows - 1):
            overlap_y = max(0, min(top, (y + 0.5) * self.dy) - max(bottom, (y - 0.5) * self.dy))
            for x in range(1, self.columns - 1):
                overlap_x = max(0, min(right, (x + 0.5) * self.dx) - max(left, (x - 0.5) * self.dx))
                rates[y][x] = source.power * overlap_x * overlap_y / (area * capacity)
        return rates

    def simulate(self, source: HeatSource, duration: float, *, snapshot_count: int = 0,
                 backend: str = "python") -> SimulationResult:
        return simulate_plate(
            self.initial_field(), width=self.width, height=self.height,
            diffusivity=self.material.diffusivity, duration=duration,
            source_rate=self.source_field(source), snapshot_count=snapshot_count, backend=backend,
        )
