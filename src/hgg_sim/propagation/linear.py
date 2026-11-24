"""Exact propagator of the vacuum (diffraction) part of the equation.

With A^(w) = i K(w) E^(w) (the filtered spectral integral, edge windows
ignored) and the transverse Laplacian diagonalised, L v_j = lambda_j v_j,

    dE/dz = -1/2 Laplacian_perp A   ->   d c_j(w)/dz = -i/2 K(w) lambda_j c_j(w),

so a step h is a pure phase exp(-i/2 K lambda h) per (mode, frequency).  The
explicit schemes are limited by the largest |K lambda| ~ (pi/dr)^2 / omega_cutoff,
i.e. dz ~ dr^2 (the "stability condition" of the work notes); integrating this
part exactly removes that limit and leaves only the medium response to the
marching scheme.
"""
from __future__ import annotations

import numpy as np
import scipy.fft as sfft

from ..geometry.base import TransverseGeometry
from ..spectral import SpectralIntegrator, integration_kernel


class LinearPropagator:
    def __init__(self, geometry: TransverseGeometry, integrator: SpectralIntegrator):
        self.geometry = geometry
        self.time = integrator.time
        self.workers = integrator.workers
        self.basis = geometry.laplacian_eigenbasis()
        self.kernel = integration_kernel(self.time.angular_frequencies, self.time.omega,
                                         integrator.cutoff, integrator.order)
        lam = np.asarray(self.basis.eigenvalues, dtype=float)
        self._rate = -0.5 * lam[..., None] * self.kernel  # phase per unit z
        self._phases: dict[float, np.ndarray] = {}

    def _phase(self, h: float) -> np.ndarray:
        if h not in self._phases:
            if len(self._phases) > 8:
                self._phases.clear()
            self._phases[h] = np.exp(1j * self._rate * h)
        return self._phases[h]

    def apply(self, E: np.ndarray, h: float) -> np.ndarray:
        """exp(h L_vacuum) E."""
        spec = sfft.rfft(E, axis=-1, workers=self.workers)
        c = self.basis.forward(spec)
        c *= self._phase(h)
        spec = self.basis.inverse(c)
        return sfft.irfft(spec, n=self.time.nt, axis=-1, workers=self.workers)
