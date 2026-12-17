import math
import unittest

from heat_diffusion.solver import simulate_plate, step_line


class ReferenceSolverTests(unittest.TestCase):
    def test_line_step_matches_hand_calculation(self):
        initial = [20, 20, 100, 20, 20]
        self.assertEqual(step_line(initial, 0.25), [20, 40, 60, 40, 20])
        self.assertEqual(initial, [20, 20, 100, 20, 20])
        with self.assertRaises(ValueError):
            step_line(initial, 0.51)

    def test_uniform_field_and_exact_end_time(self):
        initial = [[25.0] * 8 for _ in range(5)]
        result = simulate_plate(initial, width=0.2, height=0.1, diffusivity=1e-4, duration=3.7)
        self.assertEqual(result.temperatures, initial)
        self.assertAlmostEqual(result.time_step * result.steps, 3.7)
        rx = 1e-4 * result.time_step / (0.2 / 7) ** 2
        ry = 1e-4 * result.time_step / (0.1 / 4) ** 2
        self.assertLessEqual(rx + ry, 0.5)

    def test_hotspot_is_symmetric_and_cools(self):
        initial = [[20.0] * 7 for _ in range(7)]
        initial[3][3] = 100.0
        result = simulate_plate(initial, width=0.06, height=0.06, diffusivity=1e-4, duration=1)
        field = result.temperatures
        self.assertLess(max(map(max, field)), 100.0)
        self.assertGreaterEqual(min(map(min, field)), 20.0)
        for y in range(7):
            for x in range(7):
                self.assertAlmostEqual(field[y][x], field[6-y][x])
                self.assertAlmostEqual(field[y][x], field[y][6-x])
                self.assertAlmostEqual(field[y][x], field[x][y])
        self.assertEqual(initial[3][3], 100.0)

    def test_discrete_sine_mode(self):
        size = 11
        initial = [[0.0] * size for _ in range(size)]
        for y in range(1, size - 1):
            for x in range(1, size - 1):
                initial[y][x] = math.sin(math.pi*x/10) * math.sin(math.pi*y/10)
        result = simulate_plate(initial, width=1, height=1, diffusivity=0.01, duration=1)
        ratio = 0.01 * result.time_step / 0.1**2
        amplification = 1 - 8 * ratio * math.sin(math.pi / 20)**2
        factor = amplification**result.steps
        for y in range(size):
            for x in range(size):
                self.assertAlmostEqual(result.temperatures[y][x], initial[y][x]*factor, places=12)

    def test_source_and_fixed_boundaries(self):
        initial = [[10.0] * 3 for _ in range(3)]
        source = [[0.0] * 3 for _ in range(3)]
        source[1][1] = 4.0
        result = simulate_plate(initial, width=2, height=2, diffusivity=0.1, duration=0.5, source_rate=source)
        self.assertEqual(result.steps, 1)
        self.assertEqual(result.temperatures, [[10, 10, 10], [10, 12, 10], [10, 10, 10]])
        source[0][0] = 1
        with self.assertRaises(ValueError):
            simulate_plate(initial, width=2, height=2, diffusivity=0.1, duration=0.5, source_rate=source)

    def test_zero_duration_and_maximum_step(self):
        initial = [[20] * 3 for _ in range(3)]
        zero = simulate_plate(initial, width=1, height=1, diffusivity=0.01, duration=0)
        self.assertEqual((zero.steps, zero.time_step), (0, 0))
        self.assertEqual(zero.temperatures, initial)
        result = simulate_plate(initial, width=1, height=1, diffusivity=0.01, duration=1, max_time_step=0.1)
        self.assertEqual(result.steps, 10)
        self.assertAlmostEqual(result.time_step, 0.1)


if __name__ == "__main__":
    unittest.main()
