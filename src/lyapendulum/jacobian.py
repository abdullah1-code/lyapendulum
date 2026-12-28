"""Analytic Jacobian of the equations of motion.

Differentiating M(q) alpha = F(q, omega) gives M d(alpha) = dF - dM alpha,
so the lower half of J comes from linear solves with the same M instead
of differentiating expanded acceleration formulas by hand.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import eigh

from .dynamics import _accelerations, _mass_matrix, rhs
from .params import _check_params, validate_state


def _jacobian(state, p):
    theta1, theta2, omega1, omega2 = state
    delta = theta1 - theta2
    sin_delta = np.sin(delta)
    cos_delta = np.cos(delta)
    k = p.m2 * p.l1 * p.l2

    matrix = _mass_matrix(state[:2], p)
    alpha = _accelerations(state, p)

    # dM/dtheta1 and dM/dtheta2. M does not depend on the omegas.
    dM_dtheta1 = np.array([[0.0, -k * sin_delta], [-k * sin_delta, 0.0]])
    dM_dtheta2 = -dM_dtheta1

    dF_dtheta1 = np.array(
        [
            -k * cos_delta * omega2**2
            - (p.m1 + p.m2) * p.g * p.l1 * np.cos(theta1),
            k * cos_delta * omega1**2,
        ]
    )
    dF_dtheta2 = np.array(
        [
            k * cos_delta * omega2**2,
            -k * cos_delta * omega1**2
            - p.m2 * p.g * p.l2 * np.cos(theta2),
        ]
    )
    dF_domega1 = np.array([0.0, 2.0 * k * sin_delta * omega1])
    dF_domega2 = np.array([-2.0 * k * sin_delta * omega2, 0.0])

    rhs_columns = np.column_stack(
        [
            dF_dtheta1 - dM_dtheta1 @ alpha,
            dF_dtheta2 - dM_dtheta2 @ alpha,
            dF_domega1,
            dF_domega2,
        ]
    )
    dalpha = np.linalg.solve(matrix, rhs_columns)

    jacobian_matrix = np.zeros((4, 4), dtype=np.result_type(state, np.float64))
    jacobian_matrix[0, 2] = 1.0
    jacobian_matrix[1, 3] = 1.0
    jacobian_matrix[2:, :] = dalpha
    return jacobian_matrix


def jacobian(state, params):
    """Return J = df/dy at the given state."""
    _check_params(params)
    return _jacobian(validate_state(state), params)


def tangent_rhs(state, tangent, params):
    """Derivative of a small perturbation: delta_dot = J(y) delta."""
    _check_params(params)
    state = validate_state(state)
    tangent = validate_state(tangent)
    return _jacobian(state, params) @ tangent


def _complex_step_jacobian(state, params):
    # Only used to check the analytic Jacobian. h can be tiny because the
    # complex-step trick has no subtraction cancellation.
    result = np.empty((4, 4))
    h = 1e-30
    for i in range(4):
        perturbed = np.array(state, dtype=complex)
        perturbed[i] += 1j * h
        result[:, i] = np.imag(rhs(0.0, perturbed, params)) / h
    return result


def _central_difference_jacobian(state, params, h=1e-6):
    # Less accurate than complex-step, but a genuinely different check.
    result = np.empty((4, 4))
    for i in range(4):
        step = np.zeros(4)
        step[i] = h
        result[:, i] = (
            rhs(0.0, state + step, params)
            - rhs(0.0, state - step, params)
        ) / (2 * h)
    return result


def normal_mode_frequencies(params):
    """Small-oscillation frequencies about the downward equilibrium.

    Linearising gives theta'' = -M(0)^-1 K theta, where
    K = diag((m1+m2) g l1, m2 g l2). The squared frequencies are the
    eigenvalues of M(0)^-1 K.
    """
    _check_params(params)
    matrix = _mass_matrix(np.zeros(2), params)
    stiffness = np.diag(
        [
            (params.m1 + params.m2) * params.g * params.l1,
            params.m2 * params.g * params.l2,
        ]
    )
    # K and M(0) are both symmetric positive definite, so this is a
    # generalised symmetric eigenproblem. eigh uses that structure and
    # returns real values directly; no imaginary part is thrown away.
    squared = eigh(stiffness, matrix, eigvals_only=True)
    return np.sqrt(squared)
