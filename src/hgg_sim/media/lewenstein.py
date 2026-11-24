"""Strong-field approximation (Lewenstein model) of the atomic response.

Port of ``levGas`` / ``lewenstein()`` from the C++ code.  The double sum over
the recombination time t_n and the excursion time t_n - t_{n-k} (k <= window)
is O(nt * window); it runs in a numba kernel parallelised over t_n, which
replaces the 10 pthreads and the global arrays of the original.

Per transverse point:

1. ground-state amplitude g(t) from a tunnelling (ADK-like) rate;
2. dipole moment P(t) (SFA integral with the saddle-point momentum);
3. P is smoothed with sin^2 ramps over the first/last ``edge_ramp_periods``;
4. dP/dt = d/dt P (high-pass above ``dipole_highpass`` harmonics)
           - (preionization + 1 - g^2) * A (low-pass below ``plasma_lowpass``)

The second term is the current of free electrons: ``preionization`` electrons
per atom were already free (1 in the last C++ version, "Plasma 1e") plus the
ones released by the pulse.
"""
from __future__ import annotations

import math

import numpy as np
from numba import njit, prange

from ..registry import MEDIA
from ..spectral import highpass, spectral_filter, time_derivative
from .base import PointwiseMedium


def ground_state_amplitude(E: np.ndarray, dt: float, ip: float = 0.5, charge: float = 1.0,
                           cl2: float = 2.0) -> np.ndarray:
    """g(t_n) = prod_{m<n} exp(-w(|E(t_m)|) dt), g(0) = 1 (``int_g_Re``)."""
    ip2 = 2.0 * ip
    kappa = math.sqrt(ip2)
    ae = np.abs(E[:-1])
    rate = (0.5 * cl2 * (2.0 * ip2 / (ae + 1e-9)) ** (2.0 * charge / kappa - 1.0)
            * np.exp(-6.0 * charge**2 * ae / (ip * kappa * ip2) - 2.0 * ip2 * kappa / (3.0 * ae + 1e-9)))
    g = np.empty_like(E)
    g[0] = 1.0
    np.cumprod(np.exp(-rate * dt), out=g[1:])
    return g


@njit(parallel=True, cache=True)
def _dipole_kernel(A, E, g, dt, ip, window, phi, c1):  # pragma: no cover - compiled
    n = A.size
    a2 = np.empty(n)
    a2[0] = 0.0
    for i in range(1, n):
        a2[i] = A[i] * A[i] * 0.25
    ip2 = 2.0 * ip
    P = np.zeros(n)
    for ni in prange(1, n):
        m = ni if ni < window else window
        p_sum = 0.0
        s2 = 0.0
        acc = 0.0
        a_ni = A[ni]
        g_ni = g[ni]
        for k in range(1, m + 1):
            p_sum += (A[ni - k + 1] + A[ni - k]) * 0.5
            s2 += a2[ni - k + 1] + a2[ni - k]
            px = p_sum / k
            sd = s2 + (ip - 0.5 * px * px) * k
            px1 = px - a_ni
            px2 = px - A[ni - k]
            tmp = (px1 * px1 + ip2) * (px2 * px2 + ip2) * math.sqrt(k)
            tmp = px2 / (tmp * tmp * tmp) * E[ni - k] * math.cos(sd * dt + phi) * g_ni * g[ni - k]
            acc += px1 * tmp
        P[ni] = acc * c1
    return P


def lewenstein_dipole(A: np.ndarray, E: np.ndarray, g: np.ndarray, dt: float, ip: float = 0.5,
                      window: int = 1, phase: float = 0.25 * math.pi, prefactor: float = 4096.0) -> np.ndarray:
    """SFA dipole moment along the polarisation (``lewenstein_thread``)."""
    c1 = prefactor * math.sqrt(ip**5 / (math.pi * dt))
    return _dipole_kernel(np.ascontiguousarray(A, dtype=np.float64),
                          np.ascontiguousarray(E, dtype=np.float64),
                          np.ascontiguousarray(g, dtype=np.float64),
                          float(dt), float(ip), int(window), float(phase), float(c1))


def symmetric_ramp(n: int, ramp: int) -> np.ndarray:
    """w[i] = w[n-1-i] = sin^2(pi i / (2 ramp)) for i < ramp, 1 inside."""
    w = np.ones(n)
    s = np.sin(0.5 * np.pi * np.arange(ramp) / ramp) ** 2
    w[:ramp] *= s
    w[n - ramp:] *= s[::-1]
    return w


@MEDIA.register("lewenstein")
class LewensteinMedium(PointwiseMedium):
    diagnostic_names = ("dipole", "ionization")

    def __init__(self, time, units, ip: float = 0.5, charge: float = 1.0, cl2: float = 2.0,
                 phase: float = 0.25 * math.pi, prefactor: float = 4096.0,
                 excursion_periods: float = 1.0, preionization: float = 1.0,
                 dipole_highpass: float = 15.0, plasma_lowpass: float = 4.0,
                 edge_ramp_periods: float = 1.0):
        super().__init__(time, units)
        self.ip = ip
        self.charge = charge
        self.cl2 = cl2
        self.phase = phase
        self.prefactor = prefactor
        self.excursion_periods = excursion_periods
        self.preionization = preionization
        self.dipole_highpass = dipole_highpass
        self.plasma_lowpass = plasma_lowpass
        self.edge_ramp_periods = edge_ramp_periods

        pp = time.points_per_period
        self.window = int(round(excursion_periods * pp))
        w = time.angular_frequencies
        self._dipole_filter = highpass(w, dipole_highpass * time.omega)
        self._plasma_filter = 1.0 - highpass(w, plasma_lowpass * time.omega)
        self._ramp = symmetric_ramp(time.nt, int(round(edge_ramp_periods * pp)))

    def point_response(self, a, e):
        dt = self.time.dt
        g = ground_state_amplitude(e, dt, self.ip, self.charge, self.cl2)
        P = lewenstein_dipole(a, e, g, dt, self.ip, self.window, self.phase, self.prefactor)
        P *= self._ramp
        free = (self.preionization + 1.0 - g * g) * a
        dpdt = (time_derivative(P, self.time, self._dipole_filter)
                - spectral_filter(free, self.time, self._plasma_filter))
        dpdt *= self._ramp
        return dpdt, {"dipole": P, "ionization": 1.0 - g * g}

    def describe(self):
        return {**super().describe(), "ip": self.ip, "charge": self.charge, "cl2": self.cl2,
                "excursion_window_points": self.window, "preionization": self.preionization,
                "dipole_highpass_harmonic": self.dipole_highpass,
                "plasma_lowpass_harmonic": self.plasma_lowpass}
