"""Transverse geometry: discretisation of the beam cross-section.

A field is stored as an array of shape ``(*geometry.shape, nt)``: the leading
axes enumerate transverse points, the last axis is time.  The geometry knows
how to apply the transverse Laplacian and how to integrate over the
cross-section; everything else in the code is geometry-agnostic.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class TransverseGeometry(ABC):
    registry_name: str = "?"

    @property
    @abstractmethod
    def shape(self) -> tuple[int, ...]:
        """Shape of the transverse grid."""

    @property
    def n_points(self) -> int:
        return int(np.prod(self.shape))

    @abstractmethod
    def coordinates(self) -> tuple[np.ndarray, ...]:
        """Coordinate arrays (dimensionless), each broadcastable to ``shape``."""

    @abstractmethod
    def radius(self) -> np.ndarray:
        """Distance from the beam axis for every transverse point (``shape``)."""

    @abstractmethod
    def cell_weights(self) -> np.ndarray:
        """Integration weights of the cross-section (``shape``)."""

    @abstractmethod
    def laplacian(self, A: np.ndarray) -> np.ndarray:
        """Transverse Laplacian of ``A`` with shape ``(*shape, nt)``."""

    def integrate(self, density: np.ndarray) -> float:
        """Integral over the cross-section of a quantity of shape ``shape``."""
        return float(np.sum(density * self.cell_weights()))

    def laplacian_eigenbasis(self) -> "LaplacianEigenbasis":
        """Eigen-decomposition of the discrete transverse Laplacian.

        Generic version: dense diagonalisation of the matrix obtained by
        applying ``laplacian`` to unit vectors (fine for a few thousand points);
        geometries with a fast transform override it.
        """
        n = self.n_points
        L = self.laplacian(np.eye(n).reshape(self.shape + (n,))).reshape(n, n)
        lam, V = np.linalg.eig(L)
        if np.max(np.abs(lam.imag)) > 1e-8 * max(1.0, np.max(np.abs(lam.real))):
            raise ValueError("transverse Laplacian is not diagonalisable with a real spectrum")
        order = np.argsort(-lam.real)
        lam, V = lam.real[order], V[:, order]
        return DenseEigenbasis(self.shape, V, np.linalg.inv(V), lam)

    def describe(self) -> dict:
        return {"type": self.registry_name, "shape": list(self.shape)}


class LaplacianEigenbasis(ABC):
    """forward(x): coefficients in the eigenbasis (transverse axes of x, trailing axis kept);
    inverse: back to the grid; eigenvalues: broadcastable to forward(x)[..., 0]."""

    eigenvalues: np.ndarray

    @abstractmethod
    def forward(self, x: np.ndarray) -> np.ndarray: ...

    @abstractmethod
    def inverse(self, c: np.ndarray) -> np.ndarray: ...


class DenseEigenbasis(LaplacianEigenbasis):
    def __init__(self, shape, V, V_inv, eigenvalues):
        self.shape = tuple(shape)
        self.V, self.V_inv = V, V_inv
        self.eigenvalues = eigenvalues

    def forward(self, x):
        n = self.V.shape[0]
        return (self.V_inv @ x.reshape(n, -1)).reshape((n,) + x.shape[len(self.shape):])

    def inverse(self, c):
        n = self.V.shape[0]
        return (self.V @ c.reshape(n, -1)).reshape(self.shape + c.shape[1:])
