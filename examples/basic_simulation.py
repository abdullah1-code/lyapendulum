"""Short reference simulation with an energy-drift check."""

import numpy as np

from lyapendulum import PendulumParams, plot_result, simulate


def main():
    params = PendulumParams(m1=1.0, m2=1.0, l1=1.0, l2=1.0)
    state0 = np.array([np.radians(120.0), np.radians(-10.0), 0.0, 0.0])
    result = simulate(state0, params)
    print(f"initial energy: {result.initial_energy:.12f} J")
    print(f"normalised energy drift: {result.normalized_energy_drift:.3e}")
    plot_result(result)


if __name__ == "__main__":
    main()
