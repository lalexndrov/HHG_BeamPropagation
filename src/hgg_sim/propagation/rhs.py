"""Right-hand side of the propagation equation dE/dz = -1/2 (dP/dt + Laplacian_perp A)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np

from ..geometry.base import TransverseGeometry
from ..media.base import Medium, MediumResponse
from ..parallel import Executor, SerialExecutor
from ..spectral import SpectralIntegrator


class DensityProfile:
    """Gas density along z relative to the reference density (piecewise linear)."""

    def __init__(self, z: Sequence[float] | None = None, density: Sequence[float] | float = 1.0):
        if z is None:
            self.z = None
            self.value = float(density)
        else:
            self.z = np.asarray(z, dtype=float)
            self.value = np.asarray(density, dtype=float)
            if self.z.shape != self.value.shape or np.any(np.diff(self.z) <= 0):
                raise ValueError("density profile needs increasing z and matching values")

    def __call__(self, z: float) -> float:
        if self.z is None:
            return self.value
        return float(np.interp(z, self.z, self.value))


@dataclass
class RHSResult:
    dEdz: np.ndarray
    A: np.ndarray
    diagnostics: dict[str, np.ndarray] = field(default_factory=dict)


class PropagationRHS:
    """dE/dz for a field of shape ``(*geometry.shape, nt)``.

    With ``diffraction=False`` only the medium term is returned; the
    integrating-factor schemes treat the Laplacian exactly (see linear.py).
    """

    def __init__(self, geometry: TransverseGeometry, integrator: SpectralIntegrator,
                 medium: Medium | None = None, executor: Executor | None = None,
                 density: Callable[[float], float] | None = None, diffraction: bool = True):
        self.geometry = geometry
        self.diffraction = diffraction
        self.integrator = integrator
        self.medium = medium
        if medium is not None and executor is None:
            executor = SerialExecutor(medium)
        self.executor = executor
        self.density = density or DensityProfile()
        self.n_calls = 0

    def medium_response(self, A: np.ndarray, E: np.ndarray) -> MediumResponse:
        if not self.medium.local:
            return self.medium.response(A, E)
        n, nt = self.geometry.n_points, A.shape[-1]
        resp = self.executor.response(A.reshape(n, nt), E.reshape(n, nt))
        return resp.reshape(A.shape)

    def __call__(self, E: np.ndarray, z: float) -> RHSResult:
        self.n_calls += 1
        A = self.integrator.vector_potential(E)
        rhs = self.geometry.laplacian(A) if self.diffraction else np.zeros_like(E)
        diagnostics: dict[str, np.ndarray] = {}
        rho = self.density(z)
        if self.medium is not None and rho != 0.0:
            resp = self.medium_response(A, E)
            rhs += rho * resp.dpdt
            diagnostics = resp.diagnostics
        rhs *= -0.5
        return RHSResult(rhs, A, diagnostics)
