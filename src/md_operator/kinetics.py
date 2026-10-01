"""Decorrelation times, and why they must be compared at matched length.

The integrated autocorrelation time is the natural currency for "how many
independent samples did I get", and it is the single easiest number on this
project to get wrong. A windowed estimator cannot report a ``tau`` larger than
a modest fraction of the series it is given, so two series of different lengths
are not comparable however carefully each one is estimated.

This bit hard. An emulator ``tau_int`` of 66 ns measured on 1.5 us chains was
compared against an MD ``tau_int`` of 1,775 ns measured on 22.3 us, and the
ratio was reported as a 27x decorrelation speed-up. Re-estimating MD on 1.5 us
slices of the *same* trajectory gives 36 ns -- the entire effect was the length
mismatch. Hence :func:`integrated_autocorrelation_time` returns the window it
chose and whether that window closed, and :func:`matched_length_tau` exists so
the comparison is hard to do wrongly.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["TauEstimate", "integrated_autocorrelation_time", "matched_length_tau"]


@dataclass(frozen=True)
class TauEstimate:
    """``tau`` in units of the sample spacing, plus the evidence to trust it.

    ``converged`` is the only field that licenses quoting ``tau``. When the
    automatic window never satisfies Sokal's criterion the series is too short
    for its own autocorrelation and the estimate is a lower bound, not a
    measurement.
    """

    tau: float
    window: int
    n_samples: int
    converged: bool

    @property
    def ratio_to_series(self) -> float:
        """``tau`` as a fraction of the series length. Above ~1/50, distrust it."""
        return self.tau / max(self.n_samples, 1)


def integrated_autocorrelation_time(series, *, c: float = 5.0) -> TauEstimate:
    """Sokal's automatically-windowed ``tau_int``, in units of sample spacing.

    ``tau_int = 1/2 + sum_{t>=1} rho(t)``, truncated at the smallest window
    ``W`` with ``W >= c * tau_int(W)``. Note the convention: some codes report
    ``1 + 2*sum rho``, which is twice this. Compare like with like.
    """
    s = np.asarray(series, dtype=np.float64)
    if s.ndim != 1:
        raise ValueError(f"expected a 1-D series, got shape {s.shape}")
    n = s.size
    if n < 4:
        raise ValueError(f"series of length {n} is too short to estimate tau")
    s = s - s.mean()

    # autocovariance by FFT, zero-padded to avoid circular wraparound
    f = np.fft.rfft(s, 2 * n)
    acf = np.fft.irfft(f * np.conjugate(f))[:n].real
    if acf[0] <= 0:
        return TauEstimate(tau=float("nan"), window=0, n_samples=n, converged=False)
    acf /= acf[0]

    running = 1.0 + 2.0 * np.cumsum(acf[1:])  # = 2 * tau_int(W) for W = 1, 2, ...
    for w in range(1, n):
        if w >= c * running[w - 1] / 2.0:
            return TauEstimate(tau=float(running[w - 1]) / 2.0, window=w, n_samples=n, converged=True)
    return TauEstimate(tau=float(running[-1]) / 2.0, window=n - 1, n_samples=n, converged=False)


def matched_length_tau(series, *, window: int, c: float = 5.0) -> dict:
    """Estimate ``tau`` on consecutive non-overlapping slices of ``window`` points.

    Use this to put a long reference series on the same footing as short ones:
    slice the long one to the short one's length and estimate the same way.
    Returns the mean over slices, their range, and how many failed to converge.
    """
    s = np.asarray(series, dtype=np.float64).ravel()
    if window < 4:
        raise ValueError(f"window of {window} points is too short to estimate tau")
    if window > s.size:
        raise ValueError(f"window of {window} points exceeds the {s.size}-point series")

    taus, unconverged = [], 0
    for lo in range(0, s.size - window + 1, window):
        est = integrated_autocorrelation_time(s[lo : lo + window], c=c)
        if np.isnan(est.tau):
            continue
        taus.append(est.tau)
        unconverged += int(not est.converged)

    arr = np.asarray(taus)
    return {
        "tau_mean": float(arr.mean()) if arr.size else float("nan"),
        "tau_min": float(arr.min()) if arr.size else float("nan"),
        "tau_max": float(arr.max()) if arr.size else float("nan"),
        "n_slices": int(arr.size),
        "n_unconverged": int(unconverged),
        "window": int(window),
    }
