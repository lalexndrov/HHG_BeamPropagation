"""Plane wave: a single transverse point without diffraction (RN = 1 in C++)."""
from __future__ import annotations

import numpy as np

from ..registry import GEOMETRIES
from .base import TransverseGeometry


@GEOMETRIES.register("planar")
class PlanarGeometry(TransverseGeometry):
    @property
    def shape(self) -> tuple[int, ...]:
        return (1,)

    def coordinates(self) -> tuple[np.ndarray, ...]:
        return (np.zeros(1),)

    def radius(self) -> np.ndarray:
        return np.zeros(1)

    def cell_weights(self) -> np.ndarray:
        return np.ones(1)

    def laplacian(self, A: np.ndarray) -> np.ndarray:
        return np.zeros_like(A)
