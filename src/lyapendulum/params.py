"""Parameters and state validation."""

from __future__ import annotations

import math
import numbers
from dataclasses import dataclass

import numpy as np


def _positive_finite(name, value):
    # bool is a subclass of int in Python, so it needs an explicit check.
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
        raise TypeError(f"{name} must be a real number")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    if value <= 0:
        raise ValueError(f"{name} must be positive")
    return value


@dataclass(frozen=True)
class PendulumParams:
    m1: float
    m2: float
    l1: float
    l2: float
    g: float = 9.81

    def __post_init__(self):
        for name in ("m1", "m2", "l1", "l2", "g"):
            object.__setattr__(
                self, name, _positive_finite(name, getattr(self, name))
            )


def _check_params(params):
    if not isinstance(params, PendulumParams):
        raise TypeError("params must be a PendulumParams instance")


def validate_state(state, *, allow_complex=True):
    """Check a state vector without losing complex values.

    Keeping complex states working matters for the complex-step
    Jacobian check.
    """
    if isinstance(state, (list, tuple)) and any(
        isinstance(x, (bool, np.bool_)) for x in state
    ):
        raise TypeError("state entries must not be boolean")

    state = np.asarray(state)
    if state.shape != (4,):
        raise ValueError(f"state must have shape (4,), got {state.shape}")
    if state.dtype.kind not in "iufc":
        raise TypeError("state must contain numbers")
    if not allow_complex and np.iscomplexobj(state):
        raise TypeError("state must be real here")
    if not np.all(np.isfinite(state)):
        raise ValueError("state entries must be finite")
    return state


def _validate_angles(angles):
    if isinstance(angles, (list, tuple)) and any(
        isinstance(x, (bool, np.bool_)) for x in angles
    ):
        raise TypeError("angle entries must not be boolean")

    angles = np.asarray(angles)
    if angles.shape != (2,):
        raise ValueError(f"angles must have shape (2,), got {angles.shape}")
    if angles.dtype.kind not in "iufc":
        raise TypeError("angles must contain numbers")
    if not np.all(np.isfinite(angles)):
        raise ValueError("angle entries must be finite")
    return angles
