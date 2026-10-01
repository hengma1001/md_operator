"""Integrated autocorrelation time, and the length trap it hides.

The point of these tests is not that the estimator is accurate -- tau_int is a
biased quantity and everyone knows it -- but that it *reports* when it cannot
be trusted, because the project already published a 27x speed-up that was
entirely an artifact of comparing series of different lengths.
"""

from __future__ import annotations

import numpy as np
import pytest

from md_operator.kinetics import integrated_autocorrelation_time, matched_length_tau


def _ar1(n, rho, seed=0):
    """AR(1) series; its true tau_int is (1/2)(1 + rho) / (1 - rho)."""
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, 1.0, n)
    x = np.empty(n)
    # start in the stationary distribution so there is no burn-in transient
    x[0] = noise[0] / np.sqrt(1.0 - rho**2)
    for i in range(1, n):
        x[i] = rho * x[i - 1] + noise[i]
    return x


def _true_tau(rho):
    return 0.5 * (1.0 + rho) / (1.0 - rho)


def test_white_noise_has_tau_one_half():
    est = integrated_autocorrelation_time(np.random.default_rng(0).normal(size=20000))
    assert est.converged
    assert abs(est.tau - 0.5) < 0.15


@pytest.mark.parametrize("rho", [0.5, 0.8, 0.95])
def test_recovers_ar1_tau_when_the_series_is_long_enough(rho):
    est = integrated_autocorrelation_time(_ar1(400000, rho))
    assert est.converged
    assert est.tau == pytest.approx(_true_tau(rho), rel=0.2)


def test_a_short_series_understates_tau_while_still_looking_converged():
    """The exact failure behind the 27x, including why the flag did not catch it.

    A 400-point series with a true tau of ~100 reports ~40 *and* satisfies
    Sokal's windowing criterion. So ``converged`` is not the guard -- the guard
    is ``ratio_to_series``, tau as a fraction of the series it came from.
    """
    rho = 0.99
    long = integrated_autocorrelation_time(_ar1(400000, rho))
    short = integrated_autocorrelation_time(_ar1(400, rho))

    assert long.tau == pytest.approx(_true_tau(rho), rel=0.25)
    assert short.tau < 0.6 * long.tau, "short series should understate tau"
    assert short.converged, "documents that the flag alone does not protect you"
    assert short.ratio_to_series > 1 / 50, "this is what should have raised the alarm"
    assert long.ratio_to_series < 1 / 50


def test_matched_length_slicing_reproduces_the_short_series_answer():
    """Slicing a long series to the short one's length is the honest comparison.

    This is what turned the 27x into nothing: MD sliced to the emulator's chain
    length gives the emulator's tau, not its own full-length tau.
    """
    rho = 0.99
    long = _ar1(200000, rho)
    full = integrated_autocorrelation_time(long)
    sliced = matched_length_tau(long, window=400)

    assert full.tau > 3 * sliced["tau_mean"]
    assert sliced["n_slices"] == 500
    short = integrated_autocorrelation_time(_ar1(400, rho, seed=1))
    assert sliced["tau_mean"] == pytest.approx(short.tau, rel=0.6)


def test_matched_length_tau_grows_monotonically_with_the_window():
    rho = 0.99
    long = _ar1(200000, rho)
    means = [matched_length_tau(long, window=w)["tau_mean"] for w in (250, 1000, 4000, 16000)]
    assert means == sorted(means), f"tau should grow with window length, got {means}"


def test_rejects_series_it_cannot_estimate():
    with pytest.raises(ValueError, match="too short"):
        integrated_autocorrelation_time([1.0, 2.0])
    with pytest.raises(ValueError, match="1-D"):
        integrated_autocorrelation_time(np.zeros((4, 4)))
    with pytest.raises(ValueError, match="exceeds"):
        matched_length_tau(np.zeros(10), window=50)
