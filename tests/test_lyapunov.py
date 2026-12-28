import numpy as np

from lyapendulum import lyapunov_spectrum
from lyapendulum.lyapunov import _qr_spectrum


def test_linear_system_known_spectrum():
    result = _qr_spectrum(
        lambda x: np.array([0.5 * x[0], -1.0 * x[1]]),
        lambda x: np.diag([0.5, -1.0]),
        np.array([1.0, 1.0]),
        transient_time=0.0,
        accumulation_time=20.0,
        qr_interval=0.5,
        rtol=1e-11,
        atol=1e-13,
    )
    assert np.allclose(result["exponents"], [0.5, -1.0], atol=1e-10)


def test_lorenz_spectrum_and_sum_rule():
    sigma, rho, beta = 10.0, 28.0, 8.0 / 3.0

    def rhs(x):
        return np.array(
            [sigma * (x[1] - x[0]), x[0] * (rho - x[2]) - x[1], x[0] * x[1] - beta * x[2]]
        )

    def jac(x):
        return np.array(
            [[-sigma, sigma, 0.0], [rho - x[2], -1.0, -x[0]], [x[1], x[0], -beta]]
        )

    result = _qr_spectrum(
        rhs,
        jac,
        np.array([1.0, 1.0, 1.0]),
        transient_time=20.0,
        accumulation_time=200.0,
        qr_interval=0.25,
        rtol=1e-11,
        atol=1e-13,
    )
    exponents = result["exponents"]
    assert abs(exponents[0] - 0.9056) < 0.03
    assert abs(exponents[1]) < 0.03
    assert abs(exponents.sum() + (sigma + beta + 1.0)) < 1e-6


def test_pendulum_short_spectrum_structure(params):
    state0 = np.array([np.radians(120.0), np.radians(-10.0), 0.0, 0.0])
    result = lyapunov_spectrum(
        state0, params, transient_time=50.0, accumulation_time=200.0, qr_interval=0.5
    )
    exponents = result.exponents
    assert exponents[0] > 0.3
    assert exponents[0] >= exponents[1] >= exponents[2] >= exponents[3]
    assert abs(result.sum_rule_residual) < 1e-6
    assert np.all(np.abs(result.pairing_residuals) < 0.05)
    assert len(result.energies) == len(result.energy_times)


def test_initial_frame_validation(params):
    import pytest

    state0 = np.array([np.radians(120.0), np.radians(-10.0), 0.0, 0.0])
    bad_frame = np.eye(4, dtype=complex)
    with pytest.raises(TypeError):
        lyapunov_spectrum(
            state0, params, accumulation_time=1.0, initial_frame=bad_frame
        )


def test_fast_rhs_jacobian_matches_reference(params, rng):
    from lyapendulum import PendulumParams, jacobian, rhs
    from lyapendulum.lyapunov import _fast_physical_rhs_jacobian
    from tests.conftest import random_states

    for p in [params, PendulumParams(m1=1.3, m2=0.7, l1=1.1, l2=0.9)]:
        for state in random_states(rng, count=100):
            derivative, matrix = _fast_physical_rhs_jacobian(state, p)
            assert np.max(np.abs(np.array(derivative) - rhs(0.0, state, p))) < 1e-12
            assert np.max(np.abs(np.array(matrix) - jacobian(state, p))) < 1e-12


def test_coordinate_systems_agree(params, rng):
    from lyapendulum.lyapunov import _coordinate_system
    from tests.conftest import random_states

    systems = {name: _coordinate_system(name, params)
               for name in ("physical", "scaled", "canonical")}
    for state in random_states(rng, count=20):
        for to_coords, coord_rhs, coord_jac, to_physical in systems.values():
            x = to_coords(state)
            assert np.allclose(to_physical(x), state, atol=1e-12)
            # Angle rates are the angular velocities in every formulation.
            assert np.allclose(coord_rhs(x)[:2], state[2:], atol=1e-12)
        # Scaled coordinates are a constant linear map, so the Jacobian
        # is similar to the physical one and keeps its eigenvalues.
        # (Canonical coordinates are nonlinear, so this need not hold
        # away from equilibrium.)
        physical = systems["physical"]
        scaled = systems["scaled"]
        eig_physical = np.linalg.eigvals(physical[2](state))
        eig_scaled = np.linalg.eigvals(scaled[2](scaled[0](state)))
        for value in eig_physical:
            assert np.min(np.abs(eig_scaled - value)) < 1e-10
