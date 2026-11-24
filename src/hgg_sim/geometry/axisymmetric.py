"""Axially symmetric beam on a cell-centred radial grid r_i = (i + 1/2) dr.

The Laplacian d2A/dr2 + (1/r) dA/dr is evaluated spectrally on the even
extension A(-r) = A(r), like ``trLaplacian`` in the C++ code.  The FFT of that
half-sample-symmetric extension of length 2*nr is a DCT-II of length nr (its
Nyquist bin vanishes), so the same derivatives are obtained with a DCT/IDCT
pair and an IDST of half the length, for all time samples at once.
"""
from __future__ import annotations

import numpy as np
import scipy.fft as sfft

from ..registry import GEOMETRIES
from .base import TransverseGeometry


@GEOMETRIES.register("axisymmetric")
class AxisymmetricGeometry(TransverseGeometry):
    def __init__(self, nr: int, dr: float, workers: int | None = None):
        if nr < 1 or dr <= 0:
            raise ValueError("axisymmetric grid needs nr >= 1 and dr > 0")
        self.nr = int(nr)
        self.dr = float(dr)
        self.workers = workers
        self.r = (np.arange(self.nr) + 0.5) * self.dr
        k = np.pi * np.arange(self.nr) / (self.nr * self.dr)  # cos(k_m r_n) basis of the DCT-II
        self._k = k
        self._mk2 = -(k**2)
        self._inv_r = 1.0 / self.r

    @property
    def shape(self) -> tuple[int, ...]:
        return (self.nr,)

    def coordinates(self) -> tuple[np.ndarray, ...]:
        return (self.r,)

    def radius(self) -> np.ndarray:
        return self.r

    def cell_weights(self) -> np.ndarray:
        return 2.0 * np.pi * self.r * self.dr

    def laplacian(self, A: np.ndarray) -> np.ndarray:
        shape = (-1,) + (1,) * (A.ndim - 1)
        X = sfft.dct(A, type=2, axis=0, workers=self.workers)
        d2 = sfft.idct(X * self._mk2.reshape(shape), type=2, axis=0, workers=self.workers)
        # d/dr of sum X_m cos(k_m r) = -sum k_m X_m sin(k_m r): a DST-II series shifted by one
        v = np.empty_like(X)
        v[:-1] = X[1:] * (-self._k[1:]).reshape(shape)
        v[-1] = 0.0
        d1 = sfft.idst(v, type=2, axis=0, workers=self.workers)
        d1 *= self._inv_r.reshape(shape)
        d1 += d2
        return d1

    def describe(self) -> dict:
        return {**super().describe(), "nr": self.nr, "dr": self.dr}
