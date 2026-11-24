"""Spectral operations along the time axis.

``SpectralIntegrator`` reproduces ``fIntegral`` of the C++ code: the vector
potential A = -int E dt is obtained in the Fourier domain with a filter that
suppresses the zero and very low frequencies (otherwise the integral of a
finite window accumulates a secular drift that destroys the scheme).
"""
from __future__ import annotations

import numpy as np
import scipy.fft as sfft

from .grid import TimeGrid


def edge_window(n: int, ramp: int) -> np.ndarray:
    """sin^2 ramps over the first and last ``ramp`` samples, ones in between."""
    w = np.ones(n)
    if ramp <= 0:
        return w
    if 2 * ramp > n:
        raise ValueError("edge ramps overlap: grid too short")
    i = np.arange(ramp)
    w[:ramp] = np.sin(np.pi * i / (2.0 * ramp)) ** 2
    # sin^2(pi*(i-n)/(2*ramp)) for i in [n-ramp, n), as in fIntegral.cpp
    w[n - ramp:] = np.sin(np.pi * (n - np.arange(n - ramp, n)) / (2.0 * ramp)) ** 2
    return w


def integration_kernel(omega: np.ndarray, omega0: float, cutoff: float = 0.25, order: int = 16) -> np.ndarray:
    """Filtered 1/omega: omega^(order-1) / (omega^order + (cutoff*omega0)^order).

    Evaluated in the overflow-safe form (1/omega) / (1 + (wc/omega)^order); the
    value at omega = 0 is 0.
    """
    omega = np.asarray(omega, dtype=float)
    wc = cutoff * omega0
    out = np.zeros_like(omega)
    nz = omega != 0
    with np.errstate(over="ignore"):
        out[nz] = 1.0 / (omega[nz] * (1.0 + (wc / omega[nz]) ** order))
    return out


def highpass(omega: np.ndarray, corner: float, order: int = 16) -> np.ndarray:
    """omega^order / (omega^order + corner^order) (``mask`` in Levinshtein.cpp)."""
    omega = np.abs(np.asarray(omega, dtype=float))
    out = np.zeros_like(omega)
    nz = omega != 0
    with np.errstate(over="ignore"):
        out[nz] = 1.0 / (1.0 + (corner / omega[nz]) ** order)
    return out


class SpectralIntegrator:
    """Vector potential A = -int E dt along the last axis of a field array.

    Parameters
    ----------
    time:
        Time grid.
    cutoff, order:
        Low-frequency filter ``omega^(order-1)/(omega^order + (cutoff*omega0)^order)``.
        The C++ default is cutoff = 1/4, order = 16.
    edge_ramp_periods:
        Width of the sin^2 window applied to the field before and to the
        potential after the transform (one period in the C++ code).
    workers:
        Threads used by ``scipy.fft``.
    """

    def __init__(self, time: TimeGrid, cutoff: float = 0.25, order: int = 16,
                 edge_ramp_periods: float = 1.0, workers: int | None = None):
        self.time = time
        self.cutoff = cutoff
        self.order = order
        self.workers = workers
        ramp = int(round(edge_ramp_periods * time.points_per_period))
        self.window = edge_window(time.nt, ramp)
        # -i * K(omega): integration in the Fourier domain (numpy sign convention)
        self._kernel = -1j * integration_kernel(time.angular_frequencies, time.omega, cutoff, order)

    def vector_potential(self, E: np.ndarray) -> np.ndarray:
        spec = sfft.rfft(E * self.window, axis=-1, workers=self.workers)
        spec *= self._kernel
        integral = sfft.irfft(spec, n=self.time.nt, axis=-1, workers=self.workers)
        integral *= -self.window
        return integral


def time_derivative(x: np.ndarray, time: TimeGrid, filt: np.ndarray | None = None,
                    workers: int | None = None) -> np.ndarray:
    """Spectral d/dt along the last axis, optionally multiplied by a filter."""
    spec = sfft.rfft(x, axis=-1, workers=workers)
    factor = 1j * time.angular_frequencies
    if filt is not None:
        factor = factor * filt
    spec *= factor
    return sfft.irfft(spec, n=time.nt, axis=-1, workers=workers)


def spectral_filter(x: np.ndarray, time: TimeGrid, filt: np.ndarray, workers: int | None = None) -> np.ndarray:
    """Multiply the spectrum of ``x`` (last axis) by a real filter."""
    spec = sfft.rfft(x, axis=-1, workers=workers)
    spec *= filt
    return sfft.irfft(spec, n=time.nt, axis=-1, workers=workers)
