import numpy as np
import pytest

from lyapendulum import PendulumParams


@pytest.fixture
def params():
    return PendulumParams(m1=1.0, m2=1.0, l1=1.0, l2=1.0)


@pytest.fixture
def rng():
    return np.random.default_rng(20261226)


def random_states(rng, count=50):
    return np.column_stack(
        [
            rng.uniform(-np.pi, np.pi, count),
            rng.uniform(-np.pi, np.pi, count),
            rng.uniform(-3, 3, count),
            rng.uniform(-3, 3, count),
        ]
    )
