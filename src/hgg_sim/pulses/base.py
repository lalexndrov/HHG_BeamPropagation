"""Initial field E(r_perp, t) at z = 0."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Sequence

import numpy as np

from ..geometry.base import TransverseGeometry
from ..grid import TimeGrid
from ..units import Units


class Pulse(ABC):
    registry_name: str = "?"

    def __init__(self, time: TimeGrid, geometry: TransverseGeometry, units: Units):
        self.time = time
        self.geometry = geometry
        self.units = units

    @abstractmethod
    def field(self) -> np.ndarray:
        """Electric field with shape ``(*geometry.shape, nt)`` in atomic units."""

    def describe(self) -> dict:
        return {"type": self.registry_name}


def transverse_gaussian(geometry: TransverseGeometry, units: Units,
                        waist_cm: float | Sequence[float] | None,
                        center_cm: Sequence[float] | None = None) -> np.ndarray:
    """exp(-sum (x_i - c_i)^2 / w_i^2) on the transverse grid; ones if no waist.

    A scalar waist gives a round beam (works in every geometry); a sequence
    gives an elliptical beam and requires a Cartesian geometry with the same
    number of dimensions.
    """
    if waist_cm is None:
        return np.ones(geometry.shape)
    if np.ndim(waist_cm) == 0 and center_cm is None:
        rho = units.r_to_cm(geometry.radius())
        return np.exp(-((rho / float(waist_cm)) ** 2))
    coords = [units.r_to_cm(c) for c in geometry.coordinates()]
    waists = np.broadcast_to(np.asarray(waist_cm, dtype=float), (len(coords),))
    centers = np.zeros(len(coords)) if center_cm is None else np.asarray(center_cm, dtype=float)
    if len(centers) != len(coords):
        raise ValueError("center_cm must have one entry per transverse dimension")
    arg = sum(((c - c0) / w) ** 2 for c, c0, w in zip(coords, centers, waists))
    return np.broadcast_to(np.exp(-arg), geometry.shape).copy()
