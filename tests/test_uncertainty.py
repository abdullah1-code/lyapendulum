import math

import numpy as np
import pytest

from lyapendulum import (
    autocorrelation,
    batch_means_standard_errors,
    convergence_table,
    diffusion_coefficient,
    half_split_exponents,
    integrated_autocorrelation_time,
    moving_block_bootstrap,
    required_accumulation_time,
)
from lyapendulum.lyapunov import LyapunovResult


@pytest.fixture
def fake_result():
    rng = np.random.default_rng(20261230)
    return LyapunovResult(
        exponents=np.array([0.9, 0.01, -0.01, -0.9]),
        log_growth=rng.normal(size=(400, 4)) * 0.1 + np.array([0.45, 0.0, 0.0, -0.45]),
        interval_times=0.5 * np.arange(1, 401),
        energies=np.zeros(410),
        energy_times=0.5 * np.arange(1, 411),
        coordinates="scaled",
        qr_interval=0.5,
        transient_time=5.0,
        accumulation_time=200.0,
        accumulation_start_state=np.zeros(4),
        final_state=np.zeros(4),
        sum_rule_residual=0.0,
        pairing_residuals=np.zeros(2),
        max_energy_drift=0.0,
        max_orthonormality_error=0.0,
        function_evaluations=0,
    )


def test_ar1_autocorrelation_and_batch_means():
    rng = np.random.default_rng(20261230)
    phi = 0.8
    n = 20000
    innovations = rng.normal(scale=math.sqrt(1 - phi**2), size=n)
    series = np.empty(n)
    series[0] = innovations[0]
    for i in range(1, n):
        series[i] = phi * series[i - 1] + innovations[i]

    assert abs(autocorrelation(series, max_lag=5)[1] - phi) < 0.03
    assert 5 < integrated_autocorrelation_time(series) < 14

    block = 100
    blocks = series[: (n // block) * block].reshape(-1, block).mean(axis=1)
    batch_se = blocks.std(ddof=1) / math.sqrt(len(blocks))
    iid_se = series.std(ddof=1) / math.sqrt(n)
    assert batch_se > 2 * iid_se


def test_uncertainty_functions(fake_result):
    assert set(convergence_table(fake_result, times=(50, 200))) == {50, 200}
    assert batch_means_standard_errors(fake_result, block_lengths=(10, 25))
    boot = moving_block_bootstrap(fake_result, block_length=10, samples=200)
    assert boot["standard_errors"].shape == (4,)
    first, second = half_split_exponents(fake_result)
    assert first.shape == second.shape == (4,)
    assert diffusion_coefficient(fake_result, block_length=10).shape == (4,)
    assert required_accumulation_time(fake_result, 0.01, block_length=10) > 0


def test_uncertainty_input_validation(fake_result):
    with pytest.raises(ValueError):
        convergence_table(fake_result, times=(0,))
    with pytest.raises(ValueError):
        convergence_table(fake_result, times=(33.3,))
    with pytest.raises(ValueError):
        batch_means_standard_errors(fake_result, block_lengths=(0.3,))
    with pytest.raises(ValueError):
        diffusion_coefficient(fake_result, block_length=100.0)
    with pytest.raises(ValueError):
        autocorrelation(np.ones(5), max_lag=5)
    with pytest.raises(ValueError):
        moving_block_bootstrap(fake_result, samples=1)


def test_negative_autocorrelation_gives_tau_below_one():
    rng = np.random.default_rng(7)
    series = rng.normal(size=5000)
    series[1:] -= 0.7 * series[:-1].copy()
    assert autocorrelation(series, max_lag=2)[1] < 0
    assert integrated_autocorrelation_time(series) < 1.0
