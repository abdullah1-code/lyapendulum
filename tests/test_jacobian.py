import numpy as np

from lyapendulum import PendulumParams, jacobian, normal_mode_frequencies
from lyapendulum.jacobian import _complex_step_jacobian as complex_step_jacobian

from tests.conftest import random_states


def test_jacobian_against_complex_step(params, rng):
    parameter_sets = [params, PendulumParams(m1=1.3, m2=0.7, l1=1.1, l2=0.9)]
    for p in parameter_sets:
        for state in random_states(rng):
            error = np.max(np.abs(jacobian(state, p) - complex_step_jacobian(state, p)))
            assert error < 1e-12


def test_jacobian_special_configurations(params):
    states = [
        np.array([0.4, 0.4, 0.0, 0.0]),
        np.array([0.4, 0.4, 1.2, -0.7]),
        np.array([0.4, 0.4 - np.pi, 0.0, 0.0]),
        np.array([0.4, 0.4 - np.pi, -0.9, 1.5]),
        np.zeros(4),
    ]
    for state in states:
        error = np.max(np.abs(jacobian(state, params) - complex_step_jacobian(state, params)))
        assert error < 1e-12


def test_normal_modes(params):
    frequencies = normal_mode_frequencies(params)
    expected = np.sqrt(np.array([2 - np.sqrt(2), 2 + np.sqrt(2)]) * params.g / params.l1)
    assert np.allclose(frequencies, expected, rtol=1e-12)

    eigenvalues = np.linalg.eigvals(jacobian(np.zeros(4), params))
    assert np.allclose(eigenvalues.real, 0.0, atol=1e-12)
    assert np.allclose(
        np.sort(eigenvalues.imag),
        [-frequencies[1], -frequencies[0], frequencies[0], frequencies[1]],
        rtol=1e-10,
        atol=1e-12,
    )
