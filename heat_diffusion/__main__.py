"""Run a small, dependency-free plate cooling demonstration."""

from .solver import simulate_plate


def main() -> None:
    initial = [[20.0] * 11 for _ in range(11)]
    initial[5][5] = 100.0
    result = simulate_plate(initial, width=0.1, height=0.1, diffusivity=8e-5, duration=1.0)
    print(f"Simulated {result.steps} steps of {result.time_step:.6f} s")
    print(f"Initial peak: {max(map(max, initial)):.2f} C")
    print(f"Final peak: {max(map(max, result.temperatures)):.2f} C")


if __name__ == "__main__":
    main()
