"""Full Lyapunov spectrum by the Benettin QR method.

Evolve the state with a tangent frame W' = J W, QR-factorise the frame
every interval, and accumulate log|diag(R)|. No sorting inside the loop
and no forced pairing: residuals are reported as diagnostics.

Benettin et al. (1980); Geist, Parlitz & Lauterborn (1990);
Christiansen & Rugh (1997); Skokos (2010).
"""

from __future__ import annotations

import math
import numbers
from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp

from .dynamics import _mass_matrix, _rhs, total_energy
from .hamiltonian import (
    _canonical_jacobian,
    _canonical_rhs,
    characteristic_time,
    from_canonical,
    to_canonical,
)
from .jacobian import _jacobian
from .params import _check_params, _positive_finite, validate_state


@dataclass(frozen=True)
class LyapunovResult:
    exponents: np.ndarray
    log_growth: np.ndarray          # one row per QR interval
    interval_times: np.ndarray
    energies: np.ndarray
    energy_times: np.ndarray
    coordinates: str
    qr_interval: float
    transient_time: float
    accumulation_time: float
    accumulation_start_state: np.ndarray
    final_state: np.ndarray
    sum_rule_residual: float
    pairing_residuals: np.ndarray
    max_energy_drift: float
    max_orthonormality_error: float
    function_evaluations: int


def _qr_spectrum(rhs, jacobian, x0, *, transient_time, accumulation_time,
                 qr_interval, rtol, atol, initial_frame=None,
                 wrap_angles=False, energy_of=None, augmented_rhs=None):
    """Generic Benettin QR loop. Returns raw accumulated quantities."""
    x = np.array(x0, dtype=float)
    n = len(x)
    if initial_frame is None:
        frame = np.eye(n)
    else:
        frame = np.asarray(initial_frame)
        if frame.shape != (n, n):
            raise ValueError("initial_frame has the wrong shape")
        if frame.dtype.kind not in "iuf":
            raise TypeError("initial_frame must contain real numbers")
        if not np.all(np.isfinite(frame)):
            raise ValueError("initial_frame entries must be finite")
        frame = frame.astype(float)
        if not np.allclose(frame.T @ frame, np.eye(n), atol=1e-12):
            raise ValueError("initial_frame must be orthonormal")

    if augmented_rhs is None:
        def augmented_rhs(t, y):
            state = y[:n]
            tangent = y[n:].reshape((n, n), order="F")
            derivative = jacobian(state) @ tangent
            return np.concatenate([rhs(state), derivative.ravel(order="F")])

    def run_intervals(count, collect):
        nonlocal x, frame
        logs = []
        energies = []
        evaluations = 0
        max_orthonormality = 0.0
        for _ in range(count):
            y0 = np.concatenate([x, frame.ravel(order="F")])
            solution = solve_ivp(
                augmented_rhs,
                (0.0, qr_interval),
                y0,
                method="DOP853",
                rtol=rtol,
                atol=atol,
            )
            if not solution.success:
                raise RuntimeError(f"integration failed: {solution.message}")
            evaluations += solution.nfev
            y = solution.y[:, -1]
            x = y[:n]
            if wrap_angles:
                # Constant 2pi shifts; keeps rtol meaningful on angles
                # over long runs and does not touch the tangent frame.
                x[:2] = (x[:2] + np.pi) % (2 * np.pi) - np.pi
            evolved = y[n:].reshape((n, n), order="F")
            frame, r_factor = np.linalg.qr(evolved)
            max_orthonormality = max(
                max_orthonormality,
                np.max(np.abs(frame.T @ frame - np.eye(n))),
            )
            if collect:
                logs.append(np.log(np.abs(np.diag(r_factor))))
            if energy_of is not None:
                # Energy is recorded for every interval, transient
                # included, even though log growth is only accumulated
                # after the transient.
                energies.append(energy_of(x))
        return logs, energies, evaluations, max_orthonormality

    transient_steps = int(round(transient_time / qr_interval))
    accumulation_steps = int(round(accumulation_time / qr_interval))
    if transient_steps < 0 or accumulation_steps < 1:
        raise ValueError("times must give at least one accumulation interval")
    if not math.isclose(transient_steps * qr_interval, transient_time):
        raise ValueError("transient_time must be a multiple of qr_interval")
    if not math.isclose(accumulation_steps * qr_interval, accumulation_time):
        raise ValueError("accumulation_time must be a multiple of qr_interval")

    _, transient_energies, evals_transient, orth_transient = run_intervals(
        transient_steps, collect=False
    )
    accumulation_start = x.copy()
    logs, accumulation_energies, evals_accumulation, orth_accumulation = (
        run_intervals(accumulation_steps, collect=True)
    )
    energies = transient_energies + accumulation_energies

    log_growth = np.array(logs)
    return {
        "exponents": log_growth.sum(axis=0) / accumulation_time,
        "log_growth": log_growth,
        "energies": np.array(energies),
        "accumulation_start_state": accumulation_start,
        "final_state": x.copy(),
        "max_orthonormality_error": max(orth_transient, orth_accumulation),
        "function_evaluations": evals_transient + evals_accumulation,
    }


def _fast_physical_rhs_jacobian(state, p):
    """Scalar version of _rhs and _jacobian for the long QR runs.

    The readable matrix versions in dynamics.py and
    jacobian.py are the reference. This one exists
    because a 5000 s spectrum needs millions of right-hand-side calls and
    the matrix allocations dominate. The test suite checks that the two agree.
    """
    theta1, theta2, omega1, omega2 = state
    delta = theta1 - theta2
    sin_delta = math.sin(delta)
    cos_delta = math.cos(delta)
    k = p.m2 * p.l1 * p.l2

    a = (p.m1 + p.m2) * p.l1**2
    b = p.m2 * p.l2**2
    coupling = k * cos_delta
    determinant = a * b - coupling**2

    force1 = -k * sin_delta * omega2**2 - (p.m1 + p.m2) * p.g * p.l1 * math.sin(theta1)
    force2 = k * sin_delta * omega1**2 - p.m2 * p.g * p.l2 * math.sin(theta2)
    alpha1 = (b * force1 - coupling * force2) / determinant
    alpha2 = (a * force2 - coupling * force1) / determinant

    # Columns of dF - dM alpha, as in _jacobian.
    columns = (
        (
            -k * cos_delta * omega2**2
            - (p.m1 + p.m2) * p.g * p.l1 * math.cos(theta1)
            + k * sin_delta * alpha2,
            k * cos_delta * omega1**2 + k * sin_delta * alpha1,
        ),
        (
            k * cos_delta * omega2**2 - k * sin_delta * alpha2,
            -k * cos_delta * omega1**2
            - p.m2 * p.g * p.l2 * math.cos(theta2)
            - k * sin_delta * alpha1,
        ),
        (0.0, 2.0 * k * sin_delta * omega1),
        (-2.0 * k * sin_delta * omega2, 0.0),
    )
    dalpha = [
        (
            (b * r1 - coupling * r2) / determinant,
            (a * r2 - coupling * r1) / determinant,
        )
        for r1, r2 in columns
    ]

    derivative = (omega1, omega2, alpha1, alpha2)
    jacobian_matrix = (
        (0.0, 0.0, 1.0, 0.0),
        (0.0, 0.0, 0.0, 1.0),
        tuple(dalpha[j][0] for j in range(4)),
        tuple(dalpha[j][1] for j in range(4)),
    )
    return derivative, jacobian_matrix


def _coordinate_system(coordinates, params):
    """Return (to_coords, rhs, jacobian, to_physical) for one formulation."""
    tau = characteristic_time(params)
    if coordinates == "physical":
        return (
            lambda state: np.array(state, dtype=float),
            lambda x: _rhs(x, params),
            lambda x: _jacobian(x, params),
            lambda x: np.array(x, dtype=float),
        )
    if coordinates == "scaled":
        D = np.diag([1.0, 1.0, tau, tau])
        D_inv = np.linalg.inv(D)
        return (
            lambda state: D @ state,
            lambda z: D @ _rhs(D_inv @ z, params),
            lambda z: D @ _jacobian(D_inv @ z, params) @ D_inv,
            lambda z: D_inv @ z,
        )
    if coordinates == "canonical":
        return (
            lambda state: to_canonical(state, params),
            lambda c: _canonical_rhs(c, params),
            lambda c: _canonical_jacobian(c, params),
            lambda c: from_canonical(c, params),
        )
    raise ValueError(
        "coordinates must be 'physical', 'scaled', or 'canonical'"
    )


def lyapunov_spectrum(
    state0,
    params,
    *,
    coordinates="scaled",
    transient_time=50.0,
    accumulation_time=1000.0,
    qr_interval=0.5,
    rtol=1e-12,
    atol=1e-13,
    initial_frame=None,
):
    """Full Lyapunov spectrum by the Benettin QR method.

    The transient only removes initial-frame alignment bias; there is no
    attractor to relax onto. Sum-rule and pairing residuals are reported,
    never forced to zero. max_energy_drift is sampled at QR interval
    endpoints (transient included), not at every instant in between.
    """
    _check_params(params)
    state0 = validate_state(state0, allow_complex=False).astype(float)
    qr_interval = _positive_finite("qr_interval", qr_interval)
    rtol = _positive_finite("rtol", rtol)
    atol = _positive_finite("atol", atol)
    for name, value in [
        ("transient_time", transient_time),
        ("accumulation_time", accumulation_time),
    ]:
        if isinstance(value, (bool, np.bool_)) or not isinstance(
            value, numbers.Real
        ):
            raise TypeError(f"{name} must be a real number")
        if not math.isfinite(float(value)) or float(value) < 0:
            raise ValueError(f"{name} must be finite and non-negative")

    to_coords, rhs, jac, to_physical = _coordinate_system(
        coordinates, params
    )
    initial_energy = float(total_energy(state0, params))

    fast_augmented = None
    if coordinates in ("physical", "scaled"):
        tau = characteristic_time(params)
        scales = (1.0, 1.0, tau, tau) if coordinates == "scaled" else (1.0,) * 4

        def fast_augmented(t, y):
            physical_state = (
                y[0],
                y[1],
                y[2] / scales[2],
                y[3] / scales[3],
            )
            derivative, matrix = _fast_physical_rhs_jacobian(
                physical_state, params
            )
            result = np.empty(20)
            for i in range(4):
                result[i] = scales[i] * derivative[i]
            # Tangent columns are stored column by column.
            for column in range(4):
                offset = 4 + 4 * column
                w0, w1, w2, w3 = y[offset:offset + 4]
                for row in range(4):
                    result[offset + row] = scales[row] * (
                        matrix[row][0] * w0 / scales[0]
                        + matrix[row][1] * w1 / scales[1]
                        + matrix[row][2] * w2 / scales[2]
                        + matrix[row][3] * w3 / scales[3]
                    )
            return result

    raw = _qr_spectrum(
        rhs,
        jac,
        to_coords(state0),
        transient_time=float(transient_time),
        accumulation_time=float(accumulation_time),
        qr_interval=qr_interval,
        rtol=rtol,
        atol=atol,
        initial_frame=initial_frame,
        wrap_angles=True,
        augmented_rhs=fast_augmented,
        energy_of=lambda x: float(
            total_energy(to_physical(x), params)
        ),
    )

    # Sort once, after accumulation. Sorting inside the QR loop would
    # break column tracking; sorting here just labels the finished
    # spectrum, and log_growth columns are permuted to stay aligned.
    order = np.argsort(raw["exponents"])[::-1]
    exponents = raw["exponents"][order]
    log_growth = raw["log_growth"][:, order]
    start_physical = to_physical(raw["accumulation_start_state"])
    final_physical = to_physical(raw["final_state"])

    if coordinates == "canonical":
        # Divergence is identically zero in canonical coordinates.
        expected_sum = 0.0
    else:
        # sum(lambda) = -(1/T) ln[det M(q_end) / det M(q_start)] over the
        # accumulation interval. Same in scaled coordinates because the
        # scaling is a constant linear map.
        det_start = np.linalg.det(_mass_matrix(start_physical[:2], params))
        det_end = np.linalg.det(_mass_matrix(final_physical[:2], params))
        expected_sum = -math.log(det_end / det_start) / accumulation_time

    return LyapunovResult(
        exponents=exponents,
        log_growth=log_growth,
        interval_times=qr_interval
        * np.arange(1, len(log_growth) + 1),
        energies=raw["energies"],
        energy_times=qr_interval * np.arange(1, len(raw["energies"]) + 1),
        coordinates=coordinates,
        qr_interval=qr_interval,
        transient_time=float(transient_time),
        accumulation_time=float(accumulation_time),
        accumulation_start_state=start_physical,
        final_state=final_physical,
        sum_rule_residual=float(exponents.sum() - expected_sum),
        pairing_residuals=np.array(
            [exponents[0] + exponents[3], exponents[1] + exponents[2]]
        ),
        max_energy_drift=float(
            np.max(np.abs(raw["energies"] - initial_energy))
        ),
        max_orthonormality_error=raw["max_orthonormality_error"],
        function_evaluations=raw["function_evaluations"],
    )
