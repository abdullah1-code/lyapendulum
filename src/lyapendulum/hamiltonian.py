"""Canonical coordinates (q, p) and scaled coordinates.

p = M(q) omega and H(q, p) = 1/2 p^T M(q)^-1 p + V(q). The p_dot
equations come from -dH/dq at fixed p, which makes this an independent
formulation rather than the physical equations with new names.
"""

from __future__ import annotations

import math

import numpy as np

from .dynamics import _mass_matrix, _potential_energy
from .jacobian import _jacobian
from .params import _check_params, validate_state


def to_canonical(state, params):
    """Convert (theta1, theta2, omega1, omega2) to (q1, q2, p1, p2)."""
    _check_params(params)
    state = validate_state(state)
    momentum = _mass_matrix(state[:2], params) @ state[2:]
    return np.array([state[0], state[1], momentum[0], momentum[1]])


def from_canonical(canonical_state, params):
    """Convert (q1, q2, p1, p2) back to angles and angular velocities."""
    _check_params(params)
    canonical_state = validate_state(canonical_state)
    omega = np.linalg.solve(
        _mass_matrix(canonical_state[:2], params), canonical_state[2:]
    )
    return np.array(
        [canonical_state[0], canonical_state[1], omega[0], omega[1]]
    )


def hamiltonian(canonical_state, params):
    _check_params(params)
    canonical_state = validate_state(canonical_state)
    omega = np.linalg.solve(
        _mass_matrix(canonical_state[:2], params), canonical_state[2:]
    )
    kinetic = 0.5 * canonical_state[2:] @ omega
    potential = _potential_energy(
        np.array([canonical_state[0], canonical_state[1], 0.0, 0.0]),
        params,
    )
    return kinetic + potential


def _canonical_rhs(canonical_state, p):
    theta1, theta2 = canonical_state[:2]
    omega = np.linalg.solve(
        _mass_matrix(canonical_state[:2], p), canonical_state[2:]
    )
    omega1, omega2 = omega
    coupling = (
        p.m2 * p.l1 * p.l2 * np.sin(theta1 - theta2) * omega1 * omega2
    )
    pdot1 = -coupling - (p.m1 + p.m2) * p.g * p.l1 * np.sin(theta1)
    pdot2 = coupling - p.m2 * p.g * p.l2 * np.sin(theta2)
    return np.array([omega1, omega2, pdot1, pdot2])


def canonical_rhs(t, canonical_state, params):
    """Hamilton's equations. Autonomous, so t is unused."""
    _check_params(params)
    return _canonical_rhs(validate_state(canonical_state), params)


def _canonical_jacobian(canonical_state, p):
    theta1, theta2 = canonical_state[:2]
    matrix = _mass_matrix(canonical_state[:2], p)
    determinant = matrix[0, 0] * matrix[1, 1] - matrix[0, 1] * matrix[1, 0]
    matrix_inv = (
        np.array([[matrix[1, 1], -matrix[0, 1]], [-matrix[1, 0], matrix[0, 0]]])
        / determinant
    )
    omega = matrix_inv @ canonical_state[2:]
    omega1, omega2 = omega

    delta = theta1 - theta2
    sin_delta = np.sin(delta)
    cos_delta = np.cos(delta)
    k = p.m2 * p.l1 * p.l2

    dM_dtheta1 = np.array([[0.0, -k * sin_delta], [-k * sin_delta, 0.0]])
    dM_dtheta2 = -dM_dtheta1

    # omega = M(q)^-1 p, so d(omega)/dq = -M^-1 (dM/dq) omega and
    # d(omega)/dp = M^-1.
    domega_dq = np.column_stack(
        [
            -matrix_inv @ (dM_dtheta1 @ omega),
            -matrix_inv @ (dM_dtheta2 @ omega),
        ]
    )

    # Derivatives of p_dot at fixed omega, then at fixed q.
    dpdot_dq_fixed_omega = np.array(
        [
            [
                -k * cos_delta * omega1 * omega2
                - (p.m1 + p.m2) * p.g * p.l1 * np.cos(theta1),
                k * cos_delta * omega1 * omega2,
            ],
            [
                k * cos_delta * omega1 * omega2,
                -k * cos_delta * omega1 * omega2
                - p.m2 * p.g * p.l2 * np.cos(theta2),
            ],
        ]
    )
    dpdot_domega = np.array(
        [
            [-k * sin_delta * omega2, -k * sin_delta * omega1],
            [k * sin_delta * omega2, k * sin_delta * omega1],
        ]
    )

    result = np.zeros((4, 4), dtype=np.result_type(canonical_state, np.float64))
    result[:2, :2] = domega_dq
    result[:2, 2:] = matrix_inv
    result[2:, :2] = dpdot_dq_fixed_omega + dpdot_domega @ domega_dq
    result[2:, 2:] = dpdot_domega @ matrix_inv
    return result


def canonical_jacobian(canonical_state, params):
    _check_params(params)
    return _canonical_jacobian(validate_state(canonical_state), params)


def characteristic_time(params):
    _check_params(params)
    return math.sqrt((params.l1 + params.l2) / params.g)


def to_scaled_state(state, params):
    _check_params(params)
    state = validate_state(state)
    tau = characteristic_time(params)
    return np.array([state[0], state[1], tau * state[2], tau * state[3]])


def from_scaled_state(scaled_state, params):
    _check_params(params)
    scaled_state = validate_state(scaled_state)
    tau = characteristic_time(params)
    return np.array(
        [scaled_state[0], scaled_state[1], scaled_state[2] / tau, scaled_state[3] / tau]
    )


def scaled_jacobian(state, params):
    """Jacobian in scaled coordinates: D J D^-1, D = diag(1, 1, tau, tau)."""
    _check_params(params)
    state = validate_state(state)
    tau = characteristic_time(params)
    scales = np.array([1.0, 1.0, tau, tau])
    return _jacobian(state, params) * scales[:, None] / scales[None, :]
