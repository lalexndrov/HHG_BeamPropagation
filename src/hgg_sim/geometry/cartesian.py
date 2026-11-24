"""Cartesian transverse grid in one (slab) or two dimensions.

Arbitrary (non axially symmetric) beam fronts.  The Laplacian is spectral with
periodic boundaries, so the box has to be large enough for the beam not to
reach its edges.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import scipy.fft as sfft

from ..registry import GEOMETRIES
from .base import LaplacianEigenbasis, TransverseGeometry


@GEOMETRIES.register("cartesian")
class CartesianGeometry(TransverseGeometry):
    def __init__(self, shape: Sequence[int], spacing: Sequence[float] | float,
                 workers: int | None = None):
        shape = tuple(int(n) for n in shape)
        if not 1 <= len(shape) <= 2:
            raise ValueError("cartesian geometry supports 1 or 2 transverse dimensions")
        if np.ndim(spacing) == 0:
            spacing = (float(spacing),) * len(shape)
        spacing = tuple(float(d) for d in spacing)
        if len(spacing) != len(shape):
            raise ValueError("spacing must have one entry per transverse dimension")
        self._shape = shape
        self.spacing = spacing
        self.workers = workers
        self.ndim = len(shape)
        self._axes = tuple(range(self.ndim))

        self.axes_coords = [(np.arange(n) - (n - 1) / 2.0) * d for n, d in zip(shape, spacing)]
        self._mesh = np.meshgrid(*self.axes_coords, indexing="ij")

        # -|k|^2 on the rfftn layout (rfft along the last transverse axis)
        ks = [2.0 * np.pi * np.fft.fftfreq(n, d=d) for n, d in zip(shape[:-1], spacing[:-1])]
        ks.append(2.0 * np.pi * np.fft.rfftfreq(shape[-1], d=spacing[-1]))
        kmesh = np.meshgrid(*ks, indexing="ij")
        self._mk2 = -sum(k**2 for k in kmesh)[..., None]

    @property
    def shape(self) -> tuple[int, ...]:
        return self._shape

    def coordinates(self) -> tuple[np.ndarray, ...]:
        return tuple(self._mesh)

    def radius(self) -> np.ndarray:
        return np.sqrt(sum(c**2 for c in self._mesh))

    def cell_weights(self) -> np.ndarray:
        return np.full(self._shape, float(np.prod(self.spacing)))

    def laplacian(self, A: np.ndarray) -> np.ndarray:
        spec = sfft.rfftn(A, axes=self._axes, workers=self.workers)
        spec *= self._mk2.reshape(self._mk2.shape[:-1] + (1,) * (A.ndim - self.ndim))
        return sfft.irfftn(spec, s=self._shape, axes=self._axes, workers=self.workers)

    def laplacian_eigenbasis(self) -> LaplacianEigenbasis:
        return _FourierEigenbasis(self)

    def describe(self) -> dict:
        return {**super().describe(), "spacing": list(self.spacing)}


class _FourierEigenbasis(LaplacianEigenbasis):
    """Plane waves: the periodic spectral Laplacian is diagonal after an FFT."""

    def __init__(self, geom: CartesianGeometry):
        self.axes = geom._axes
        self.workers = geom.workers
        ks = [2.0 * np.pi * np.fft.fftfreq(n, d=d) for n, d in zip(geom.shape, geom.spacing)]
        self.eigenvalues = -sum(k**2 for k in np.meshgrid(*ks, indexing="ij"))

    def forward(self, x):
        return sfft.fftn(x, axes=self.axes, workers=self.workers)

    def inverse(self, c):
        return sfft.ifftn(c, axes=self.axes, workers=self.workers)
