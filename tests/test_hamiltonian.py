import numpy as np

from lyapendulum import (
    canonical_jacobian,
    canonical_rhs,
    from_canonical,
    hamiltonian,
    to_canonical,
    total_energy,
)

from tests.conftest import random_states

OMEGA = np.array(
    [
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
        [-1.0, 0.0, 0.0, 0.0],
        [0.0, -1.0, 0.0, 0.0],
    ]
)


def test_canonical_round_trip_and_energy(params, rng):
    for state in random_states(rng):
        canonical = to_canonical(state, params)
        assert np.allclose(from_canonical(canonical, params), state, atol=1e-12)
        assert abs(hamiltonian(canonical, params) - total_energy(state, params)) < 1e-12


def test_symplectic_structure(params, rng):
    for state in random_states(rng):
        matrix = canonical_jacobian(to_canonical(state, params), params)
        assert np.max(np.abs(matrix.T @ OMEGA + OMEGA @ matrix)) < 1e-12
        assert abs(np.trace(matrix)) < 1e-12


def test_canonical_jacobian_against_complex_step(params, rng):
    for state in random_states(rng, 20):
        canonical = to_canonical(state, params)
        numerical = np.empty((4, 4))
        for i in range(4):
            perturbed = np.array(canonical, dtype=complex)
            perturbed[i] += 1j * 1e-30
            numerical[:, i] = np.imag(canonical_rhs(0.0, perturbed, params)) / 1e-30
        assert np.max(np.abs(canonical_jacobian(canonical, params) - numerical)) < 1e-12
