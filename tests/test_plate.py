import importlib.util
import math
import unittest

from heat_diffusion.plate import HeatSource, MATERIALS, PlateConfig
from heat_diffusion.solver import simulate_plate
from heat_diffusion.web import run_simulation


class PlateTests(unittest.TestCase):
    def setUp(self):
        self.plate = PlateConfig(0.1, 0.08, 0.002, MATERIALS["aluminum"], 21, 21, 25, 25)
        self.source = HeatSource(0.043, 0.037, 0.019, 0.017, 8.0)

    def test_source_power_conservation(self):
        grid = self.plate.source_field(self.source)
        mass_heat_capacity = self.plate.material.density * self.plate.material.heat_capacity * self.plate.thickness * self.plate.dx * self.plate.dy
        self.assertAlmostEqual(sum(map(sum, grid)) * mass_heat_capacity, self.source.power, places=10)
        self.assertTrue(all(value == 0 for value in grid[0] + grid[-1]))
        self.assertTrue(all(row[0] == row[-1] == 0 for row in grid))
        with self.assertRaises(ValueError):
            self.plate.source_field(HeatSource(0.0, 0.04, 0.02, 0.02, 8))

    def test_snapshots_and_thermal_response(self):
        result = self.plate.simulate(self.source, 2.3, snapshot_count=10)
        self.assertEqual(len(result.frames), 10)
        self.assertEqual(result.frames[0].time, 0)
        self.assertAlmostEqual(result.frames[-1].time, 2.3)
        self.assertEqual(result.frames[-1].temperatures, result.temperatures)
        peaks = [max(map(max, f.temperatures)) for f in result.frames]
        self.assertEqual(peaks[0], 25)
        self.assertEqual(peaks, sorted(peaks))
        self.assertGreater(peaks[-1], 25)

    def test_continuous_sine_mode_grid_convergence(self):
        errors = []
        for size in (11, 21, 41):
            initial = [[math.sin(math.pi*x/(size-1))*math.sin(math.pi*y/(size-1))
                        if 0 < x < size-1 and 0 < y < size-1 else 0.0
                        for x in range(size)] for y in range(size)]
            result = simulate_plate(initial, width=1, height=1, diffusivity=0.01, duration=1)
            exact = math.exp(-2 * math.pi**2 * 0.01)
            errors.append(abs(result.temperatures[size//2][size//2] - exact))
        self.assertGreater(errors[0] / errors[1], 2)
        self.assertGreater(errors[1] / errors[2], 2)

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "NumPy not installed")
    def test_numpy_agrees_with_reference(self):
        reference = self.plate.simulate(self.source, 2.3, snapshot_count=10, backend="python")
        optimized = self.plate.simulate(self.source, 2.3, snapshot_count=10, backend="numpy")
        self.assertEqual(reference.steps, optimized.steps)
        for a, b in zip(reference.frames, optimized.frames):
            self.assertEqual(a.time, b.time)
            for row_a, row_b in zip(a.temperatures, b.temperatures):
                for left, right in zip(row_a, row_b):
                    self.assertAlmostEqual(left, right, places=10)

    def test_web_payload(self):
        payload = dict(material="aluminum", resolution=21, width=100, height=80,
                       thickness=2, edge=25, sourceX=.5, sourceY=.5,
                       sourceSize=.20, power=8, duration=1)
        result = run_simulation(payload)
        self.assertEqual(len(result["frames"][-1]["field"]), 21**2)
        self.assertGreater(result["scaleMax"], 25)
        self.assertAlmostEqual(result["frames"][-1]["time"], 1)
        self.assertEqual(result["frames"][0]["prediction"], 25)
        self.assertGreater(result["frames"][-1]["prediction"], 25)
        self.assertEqual(result["frames"][-1]["outsideDomain"], [])
        self.assertEqual(result["report"]["grid"], 41)
        wide = run_simulation({**payload, "width": 180})
        self.assertIn("width", wide["frames"][-1]["outsideDomain"])
        cold = run_simulation({**payload, "power": 0})
        self.assertTrue(all(frame["prediction"] == 25 for frame in cold["frames"]))
        with self.assertRaises(ValueError):
            run_simulation({**payload, "resolution": 100})
        with self.assertRaises(ValueError):
            run_simulation({**payload, "width": 50, "height": 50, "resolution": 81, "duration": 60})


if __name__ == "__main__":
    unittest.main()
