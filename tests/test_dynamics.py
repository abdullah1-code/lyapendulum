import numpy as np
import pytest

from lyapendulum import PendulumParams, kinetic_energy, mass_matrix, rhs, simulate, total_energy
from lyapendulum.dynamics import energy_scale

from tests.conftest import random_states


def test_downward_equilibrium(params):
    assert np.allclose(rhs(0.0, np.zeros(4), params), 0.0, atol=1e-14)
    assert total_energy(np.zeros(4), params) == pytest.approx(-energy_scale(params))


def test_kinetic_energy_matches_mass_matrix(params, rng):
    for state in random_states(rng):
        matrix = mass_matrix(state[:2], params)
        assert kinetic_energy(state, params) == pytest.approx(
            0.5 * state[2:] @ matrix @ state[2:], rel=1e-12
        )


def test_mass_matrix_determinant(params, rng):
    for angles in rng.uniform(-np.pi, np.pi, size=(100, 2)):
        delta = angles[0] - angles[1]
        expected = params.m2 * params.l1**2 * params.l2**2 * (
            params.m1 + params.m2 * np.sin(delta) ** 2
        )
        matrix = mass_matrix(angles, params)
        assert np.linalg.det(matrix) == pytest.approx(expected, rel=1e-12)
        assert np.all(np.linalg.eigvalsh(matrix) > 0)


def test_energy_gradient_is_orthogonal_to_rhs(params, rng):
    # dE/dt = grad(E) . f(y) must vanish for the exact equations.
    for state in random_states(rng, 20):
        gradient = np.empty(4)
        for i in range(4):
            perturbed = np.array(state, dtype=complex)
            perturbed[i] += 1j * 1e-30
            gradient[i] = np.imag(total_energy(perturbed, params)) / 1e-30
        assert abs(gradient @ rhs(0.0, state, params)) < 1e-10


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(m1=0.0, m2=1.0, l1=1.0, l2=1.0),
        dict(m1=1.0, m2=-1.0, l1=1.0, l2=1.0),
        dict(m1=np.nan, m2=1.0, l1=1.0, l2=1.0),
    ],
)
def test_invalid_parameters(kwargs):
    with pytest.raises(ValueError):
        PendulumParams(**kwargs)


def test_bool_and_string_parameters_rejected():
    with pytest.raises(TypeError):
        PendulumParams(m1=True, m2=1.0, l1=1.0, l2=1.0)
    with pytest.raises(TypeError):
        PendulumParams(m1="1.0", m2=1.0, l1=1.0, l2=1.0)


def test_reference_simulation_energy(params):
    state0 = np.array([np.radians(120.0), np.radians(-10.0), 0.0, 0.0])
    result = simulate(state0, params)
    assert result.initial_energy == pytest.approx(0.149035942950, abs=1e-12)
    assert result.normalized_energy_drift < 1e-8
