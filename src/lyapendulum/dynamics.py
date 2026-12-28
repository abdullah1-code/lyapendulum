"""Equations of motion, energy, and short simulations.

Angles are measured from the downward vertical and the state is
(theta1, theta2, omega1, omega2). The equations are kept in mass-matrix
form M(q) alpha = F(q, omega); M is needed again for the Jacobian and
the canonical momenta, so there is no reason to expand it away.
"""

from __future__ import annotations

import math
import numbers
from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp

from .params import PendulumParams, _check_params, _positive_finite, _validate_angles, validate_state


def _mass_matrix(angles, p):
    theta1, theta2 = angles
    coupling = p.m2 * p.l1 * p.l2 * np.cos(theta1 - theta2)
    return np.array(
        [
            [(p.m1 + p.m2) * p.l1**2, coupling],
            [coupling, p.m2 * p.l2**2],
        ]
    )


def mass_matrix(angles, params):
    _check_params(params)
    return _mass_matrix(_validate_angles(angles), params)


def _forcing(state, p):
    theta1, theta2, omega1, omega2 = state
    coupling = p.m2 * p.l1 * p.l2 * np.sin(theta1 - theta2)
    return np.array(
        [
            -coupling * omega2**2
            - (p.m1 + p.m2) * p.g * p.l1 * np.sin(theta1),
            coupling * omega1**2 - p.m2 * p.g * p.l2 * np.sin(theta2),
        ]
    )


def forcing_vector(state, params):
    _check_params(params)
    return _forcing(validate_state(state), params)


def _accelerations(state, p):
    return np.linalg.solve(_mass_matrix(state[:2], p), _forcing(state, p))


def accelerations(state, params):
    _check_params(params)
    return _accelerations(validate_state(state), params)


def _rhs(state, p):
    alpha1, alpha2 = _accelerations(state, p)
    return np.array([state[2], state[3], alpha1, alpha2])


def rhs(t, state, params):
    """Right-hand side for solve_ivp. The system itself is autonomous."""
    _check_params(params)
    return _rhs(validate_state(state), params)


def _kinetic_energy(state, p):
    theta1, theta2, omega1, omega2 = state
    return (
        0.5 * (p.m1 + p.m2) * p.l1**2 * omega1**2
        + 0.5 * p.m2 * p.l2**2 * omega2**2
        + p.m2 * p.l1 * p.l2 * omega1 * omega2 * np.cos(theta1 - theta2)
    )


def _potential_energy(state, p):
    theta1, theta2 = state[:2]
    return (
        -(p.m1 + p.m2) * p.g * p.l1 * np.cos(theta1)
        - p.m2 * p.g * p.l2 * np.cos(theta2)
    )


def kinetic_energy(state, params):
    _check_params(params)
    return _kinetic_energy(validate_state(state), params)


def potential_energy(state, params):
    _check_params(params)
    return _potential_energy(validate_state(state), params)


def total_energy(state, params):
    _check_params(params)
    state = validate_state(state)
    return _kinetic_energy(state, params) + _potential_energy(state, params)


def energy_scale(params):
    """A rough gravitational energy scale, used only to normalise drift."""
    _check_params(params)
    return (params.m1 + params.m2) * params.g * params.l1 + (
        params.m2 * params.g * params.l2
    )


@dataclass(frozen=True)
class SimulationResult:
    solver: object
    sample_times: np.ndarray
    states: np.ndarray
    energies: np.ndarray
    initial_energy: float
    final_energy: float
    sampled_max_energy_drift: float
    energy_scale: float
    normalized_energy_drift: float


def simulate(
    state0,
    params,
    *,
    t_start=0.0,
    t_end=20.0,
    rtol=1e-10,
    atol=1e-12,
    sample_points=4001,
):
    """Integrate once and sample the energy on a dense time grid.

    DOP853 is accurate here, but it is not symplectic. The energy drift is
    therefore reported instead of being assumed away.
    """
    _check_params(params)
    state0 = validate_state(state0, allow_complex=False).astype(float)

    if isinstance(t_start, (bool, np.bool_)) or not isinstance(t_start, numbers.Real):
        raise TypeError("t_start must be a real number")
    if isinstance(t_end, (bool, np.bool_)) or not isinstance(t_end, numbers.Real):
        raise TypeError("t_end must be a real number")
    t_start, t_end = float(t_start), float(t_end)
    if not (math.isfinite(t_start) and math.isfinite(t_end)):
        raise ValueError("t_start and t_end must be finite")
    if t_end <= t_start:
        raise ValueError("t_end must be greater than t_start")

    rtol = _positive_finite("rtol", rtol)
    atol = _positive_finite("atol", atol)

    if isinstance(sample_points, (bool, np.bool_)) or not isinstance(
        sample_points, numbers.Integral
    ):
        raise TypeError("sample_points must be an integer")
    if sample_points < 2:
        raise ValueError("sample_points must be at least 2")

    # Validate once, then use the unchecked RHS inside the solver. Doing
    # the full input checks on every solver evaluation adds nothing here
    # and will matter once the runs get long.
    solution = solve_ivp(
        lambda t, y: _rhs(y, params),
        (t_start, t_end),
        state0,
        method="DOP853",
        rtol=rtol,
        atol=atol,
        dense_output=True,
    )
    if not solution.success:
        raise RuntimeError(f"integration failed: {solution.message}")
    if solution.sol is None:
        raise RuntimeError("solver did not return dense output")

    sample_times = np.linspace(t_start, t_end, int(sample_points))
    states = solution.sol(sample_times).T
    energies = np.array(
        [_kinetic_energy(s, params) + _potential_energy(s, params) for s in states]
    )

    # This is the largest drift on the sampled grid, not a proof about
    # every instant between samples.
    sampled_max_drift = float(np.max(np.abs(energies - energies[0])))
    scale = energy_scale(params)

    return SimulationResult(
        solver=solution,
        sample_times=sample_times,
        states=states,
        energies=energies,
        initial_energy=float(energies[0]),
        final_energy=float(energies[-1]),
        sampled_max_energy_drift=sampled_max_drift,
        energy_scale=scale,
        normalized_energy_drift=sampled_max_drift / scale,
    )


def plot_result(result, *, show=True):
    # Imported here so plain computation does not need matplotlib.
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)

    axes[0].plot(
        result.sample_times,
        np.degrees(result.states[:, 0]),
        label=r"$\theta_1$",
    )
    axes[0].plot(
        result.sample_times,
        np.degrees(result.states[:, 1]),
        label=r"$\theta_2$",
    )
    axes[0].set_ylabel("angle (degrees)")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(result.sample_times, result.energies - result.initial_energy)
    axes[1].set_xlabel("time (s)")
    axes[1].set_ylabel("energy drift (J)")
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    if show:
        plt.show()
    return fig, axes
