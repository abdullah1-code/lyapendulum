"""Full Lyapunov spectrum for the reference orbit.

The default 2000 s accumulation takes a few minutes. Lower it for a
quick look, and expect finite-time fluctuation to grow accordingly.
"""

import numpy as np

from lyapendulum import PendulumParams, batch_means_standard_errors, lyapunov_spectrum


def main():
    params = PendulumParams(m1=1.0, m2=1.0, l1=1.0, l2=1.0)
    state0 = np.array([np.radians(120.0), np.radians(-10.0), 0.0, 0.0])
    result = lyapunov_spectrum(
        state0,
        params,
        transient_time=50.0,
        accumulation_time=2000.0,
        qr_interval=0.5,
    )
    print("exponents (1/s):", np.round(result.exponents, 6))
    print("pairing residuals:", np.round(result.pairing_residuals, 6))
    print(f"sum-rule residual: {result.sum_rule_residual:.3e}")
    for block_length, errors in batch_means_standard_errors(result).items():
        print(f"block {block_length:>3} s  SE:", np.round(errors, 6))


if __name__ == "__main__":
    main()
