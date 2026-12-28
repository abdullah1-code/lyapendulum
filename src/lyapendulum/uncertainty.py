"""Convergence and uncertainty for finite-time exponents.

Neighbouring QR intervals are correlated, so uncertainty is estimated
from blocks of per-interval log-growth vectors (batch means and moving
block bootstrap), never from an iid standard error.
"""

from __future__ import annotations

import math
import numbers

import numpy as np

from .lyapunov import lyapunov_spectrum
from .params import _check_params, _positive_finite


def _block_steps(result, block_length):
    if isinstance(block_length, (bool, np.bool_)) or not isinstance(
        block_length, numbers.Real
    ):
        raise TypeError("block_length must be a real number")
    if not math.isfinite(float(block_length)) or float(block_length) <= 0:
        raise ValueError("block_length must be positive")
    steps = float(block_length) / result.qr_interval
    if not math.isclose(steps, round(steps)) or round(steps) < 1:
        raise ValueError(
            "block_length must be a positive multiple of qr_interval"
        )
    return int(round(steps))


def batch_means_standard_errors(result, block_lengths=None):
    """Standard errors from contiguous blocks of per-interval log growth.

    Adjacent intervals are correlated, so a naive iid standard error would
    be far too small. Several block lengths are returned; the estimate to
    quote is where the values level off, with enough blocks left.
    """
    if block_lengths is None:
        # Default lengths are multiples of the QR interval so unusual
        # intervals (0.3 s, say) still get a sensible ladder. Explicit
        # lengths are validated strictly by _block_steps.
        block_lengths = tuple(
            steps * result.qr_interval for steps in (10, 20, 40, 100, 200, 400)
        )
    estimates = {}
    for block_length in block_lengths:
        block_steps = _block_steps(result, block_length)
        n_blocks = len(result.log_growth) // block_steps
        if n_blocks < 8:
            continue
        trimmed = result.log_growth[: n_blocks * block_steps]
        blocks = trimmed.reshape(n_blocks, block_steps, 4).sum(axis=1)
        block_exponents = blocks / (block_steps * result.qr_interval)
        estimates[block_length] = (
            block_exponents.std(axis=0, ddof=1) / math.sqrt(n_blocks)
        )
    return estimates


def running_exponents(result):
    """Cumulative exponent estimates at each QR interval."""
    cumulative = np.cumsum(result.log_growth, axis=0)
    return cumulative / result.interval_times[:, None]


def convergence_table(result, times=(200, 500, 1000, 2000)):
    """Running exponents at selected accumulation times.

    These come from one long run, so they show how the estimate settles
    along this trajectory. They are not independent runs.
    """
    running = running_exponents(result)
    table = {}
    for T in times:
        if isinstance(T, (bool, np.bool_)) or not isinstance(T, numbers.Real):
            raise TypeError("convergence times must be real numbers")
        if not math.isfinite(float(T)) or float(T) <= 0:
            raise ValueError("convergence times must be positive")
        if T > result.accumulation_time:
            raise ValueError("convergence time exceeds accumulation time")
        steps = float(T) / result.qr_interval
        if not math.isclose(steps, round(steps)):
            raise ValueError(
                "convergence times must be multiples of qr_interval"
            )
        table[T] = running[int(round(steps)) - 1]
    return table


def autocorrelation(series, max_lag=40):
    """Autocorrelation of a 1D series up to max_lag intervals."""
    series = np.asarray(series, dtype=float)
    if series.ndim != 1 or len(series) < 2:
        raise ValueError("series must be one-dimensional with length >= 2")
    if isinstance(max_lag, (bool, np.bool_)) or not isinstance(
        max_lag, numbers.Integral
    ):
        raise TypeError("max_lag must be an integer")
    if max_lag < 0 or max_lag >= len(series):
        raise ValueError("max_lag must be smaller than the series length")
    centred = series - series.mean()
    denominator = centred @ centred
    if denominator == 0:
        raise ValueError("series is constant")
    return np.array(
        [
            centred[: len(series) - lag] @ centred[lag:] / denominator
            for lag in range(max_lag + 1)
        ]
    )


def integrated_autocorrelation_time(series, max_lag=200):
    """Rough correlation time in intervals, from the autocorrelation sum.

    tau_int = 1 + 2 * sum(rho_k), truncated at the first non-positive
    lag. Negative lag-1 correlation is kept rather than truncated away:
    it gives tau_int < 1, meaning neighbouring intervals partly cancel
    and the mean converges faster than independent samples would. This
    is a diagnostic for choosing block lengths, not a precise quantity.
    """
    rho = autocorrelation(series, max_lag=max_lag)
    total = 1.0
    for value in rho[1:]:
        total += 2.0 * value
        if value <= 0:
            break
    # A strongly antithetic series can push the sum below zero;
    # floor it at one sample rather than reporting exactly zero.
    return max(total, 1.0 / len(series))


def moving_block_bootstrap(result, *, block_length=50.0, samples=2000,
                           seed=20261226):
    """Bootstrap standard errors resampling whole log-growth vectors.

    Blocks of consecutive intervals are resampled so temporal correlation
    and cross-correlation between exponents survive. Returns the standard
    deviation of bootstrap exponent estimates and their 2.5/97.5
    percentiles.
    """
    if isinstance(samples, (bool, np.bool_)) or not isinstance(
        samples, numbers.Integral
    ):
        raise TypeError("samples must be an integer")
    if samples < 2:
        raise ValueError("samples must be at least 2")
    block_steps = _block_steps(result, block_length)
    n_intervals = len(result.log_growth)
    if block_steps > n_intervals:
        raise ValueError("block_length is outside the accumulated series")

    rng = np.random.default_rng(seed)
    n_blocks = int(math.ceil(n_intervals / block_steps))
    starts = rng.integers(
        0, n_intervals - block_steps + 1, size=(samples, n_blocks)
    )
    # Block sums from a cumulative sum. Gathering every resampled
    # interval instead would allocate samples x n_intervals x 4 floats,
    # which is gigabytes for the long runs this is meant to analyse.
    cumulative = np.vstack(
        [np.zeros((1, result.log_growth.shape[1])), np.cumsum(result.log_growth, axis=0)]
    )
    block_sums = cumulative[starts + block_steps] - cumulative[starts]
    bootstrap_sums = block_sums.sum(axis=1)
    # The last block overshoots when n_intervals is not a multiple of
    # block_steps; trim the excess intervals from that block only.
    excess = n_blocks * block_steps - n_intervals
    if excess:
        last_starts = starts[:, -1]
        excess_sums = (
            cumulative[last_starts + block_steps]
            - cumulative[last_starts + block_steps - excess]
        )
        bootstrap_sums = bootstrap_sums - excess_sums
    bootstrap_exponents = bootstrap_sums / result.accumulation_time
    return {
        "standard_errors": bootstrap_exponents.std(axis=0, ddof=1),
        "percentiles": np.percentile(
            bootstrap_exponents, [2.5, 97.5], axis=0
        ),
        "block_length": block_length,
        "samples": samples,
    }


def half_split_exponents(result):
    """Exponents from the first and second halves of accumulation.

    A crude stationarity check: a large difference compared with the
    batch-means error suggests stickiness or a component change rather
    than ordinary fluctuation.
    """
    if len(result.log_growth) < 2:
        raise ValueError("need at least two QR intervals to split")
    half = len(result.log_growth) // 2
    first = result.log_growth[:half].sum(axis=0) / (
        half * result.qr_interval
    )
    second = result.log_growth[half:].sum(axis=0) / (
        (len(result.log_growth) - half) * result.qr_interval
    )
    return first, second


def diffusion_coefficient(result, block_length=100.0):
    """D in Var(lambda_hat) ~ D / T, estimated from batch means.

    This scaling is meant for the non-zero exponents. The two middle
    exponents of a Hamiltonian system also carry a log(T)/T finite-time
    bias and strong negative interval correlation, so their D values
    depend on block length and should not be extrapolated the same way.
    """
    estimates = batch_means_standard_errors(
        result, block_lengths=(block_length,)
    )
    if block_length not in estimates:
        raise ValueError(
            "not enough blocks for this block_length; "
            "use a shorter block or a longer accumulation"
        )
    return estimates[block_length] ** 2 * result.accumulation_time


def required_accumulation_time(result, target_standard_error,
                               block_length=100.0):
    """Accumulation time for a target SE on lambda_1, from D / eps^2."""
    target = _positive_finite(
        "target_standard_error", target_standard_error
    )
    D = diffusion_coefficient(result, block_length=block_length)
    return float(D[0] / target**2)


def run_convergence_study(params, *, state0=None, accumulation_time=2000.0,
                          sensitivity_time=500.0):
    """Time convergence, QR interval, and coordinate sensitivity.

    The long scaled run gives the convergence table and uncertainty
    analysis. Sensitivity runs are shorter and are compared through
    pairing/sum residuals as well as exponent values, because finite-time
    fluctuation dominates value differences at 500 s.
    """
    _check_params(params)
    if state0 is None:
        state0 = np.array([np.radians(120.0), np.radians(-10.0), 0.0, 0.0])
    state0 = np.asarray(state0, dtype=float)

    result = lyapunov_spectrum(
        state0, params, coordinates="scaled",
        transient_time=50.0, accumulation_time=accumulation_time,
        qr_interval=0.5, rtol=1e-12, atol=1e-13,
    )
    print("exponents (1/s):", np.round(result.exponents, 6))
    print("pairing residuals:", np.round(result.pairing_residuals, 6))
    print(f"sum-rule residual: {result.sum_rule_residual:.3e}")
    print(f"max sampled energy drift: {result.max_energy_drift:.3e} J")

    print("\nconvergence along the run:")
    times = tuple(
        T for T in (200, 500, 1000, 2000) if T <= accumulation_time
    )
    for T, values in convergence_table(result, times=times).items():
        print(f"T = {T:>4} s:", np.round(values, 6))

    print("\nbatch-means standard errors:")
    for block_length, errors in batch_means_standard_errors(result).items():
        print(f"block {block_length:>3} s  SE:", np.round(errors, 6))

    print("\nmoving-block bootstrap:")
    for block_length in (20, 50, 100):
        if block_length > accumulation_time:
            continue
        boot = moving_block_bootstrap(result, block_length=block_length)
        print(
            f"block {block_length:>3} s  SE:",
            np.round(boot["standard_errors"], 6),
            " lambda_1 95% interval:",
            np.round(boot["percentiles"][:, 0], 6),
        )

    first, second = half_split_exponents(result)
    print("\nfirst half: ", np.round(first, 6))
    print("second half:", np.round(second, 6))
    print("difference: ", np.round(second - first, 6))

    print("\nlocal-growth autocorrelation (lag 1, integrated time):")
    for i in range(4):
        local = result.log_growth[:, i] / result.qr_interval
        rho = autocorrelation(local, max_lag=min(20, len(local) - 1))
        tau_int = integrated_autocorrelation_time(
            local, max_lag=min(200, len(local) - 1)
        )
        print(
            f"lambda_{i + 1}: rho1 = {rho[1]:.3f}, "
            f"tau_int = {tau_int:.1f} intervals "
            f"({tau_int * result.qr_interval:.1f} s)"
        )

    # Batch means needs at least eight blocks, so the block length for
    # D has to shrink on short runs instead of assuming 100 s blocks.
    diffusion_steps = max(
        1, int(min(100.0, accumulation_time / 8) / result.qr_interval)
    )
    diffusion_block = diffusion_steps * result.qr_interval
    print("\ndiffusion coefficients D:",
          np.round(
              diffusion_coefficient(result, block_length=diffusion_block), 6
          ))
    for target in (0.01, 0.005, 0.002):
        print(
            f"accumulation for SE {target}: "
            f"{required_accumulation_time(result, target, block_length=diffusion_block):,.0f} s"
        )

    print("\nsensitivity checks:")
    checks = [
        ("qr_interval=0.25", dict(qr_interval=0.25)),
        ("qr_interval=1.0", dict(qr_interval=1.0)),
        ("physical coords", dict(coordinates="physical")),
        ("canonical coords", dict(coordinates="canonical")),
    ]
    for name, kwargs in checks:
        check = lyapunov_spectrum(
            state0, params,
            transient_time=50.0,
            accumulation_time=sensitivity_time,
            qr_interval=kwargs.get("qr_interval", 0.5),
            **{k: v for k, v in kwargs.items() if k != "qr_interval"},
        )
        print(
            f"{name:>18}: lambda = {np.round(check.exponents, 6)}  "
            f"pairing = {np.round(check.pairing_residuals, 6)}  "
            f"sum residual = {check.sum_rule_residual:.2e}"
        )
    return result
