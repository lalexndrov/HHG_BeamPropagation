"""Time grid of the moving frame (one window that travels with the pulse)."""
from __future__ import annotations

import math
from dataclasses import dataclass
from functools import cached_property

import numpy as np


@dataclass(frozen=True)
class TimeGrid:
    """Uniform time grid that spans an integer number of carrier periods.

    Attributes
    ----------
    omega:
        Carrier (reference) frequency in atomic units.
    periods:
        Number of carrier periods covered by the grid (``PN`` in the C++ code).
    points_per_period:
        Samples per carrier period (``PP``).
    """

    omega: float
    periods: int
    points_per_period: int

    def __post_init__(self):
        if self.omega <= 0:
            raise ValueError("omega must be positive")
        if self.periods < 1 or self.points_per_period < 2:
            raise ValueError("time grid must contain at least one period with >=2 points")

    @property
    def nt(self) -> int:
        return self.periods * self.points_per_period

    @property
    def dt(self) -> float:
        return 2.0 * math.pi / (self.omega * self.points_per_period)

    @property
    def period(self) -> float:
        return 2.0 * math.pi / self.omega

    @cached_property
    def t(self) -> np.ndarray:
        return np.arange(self.nt) * self.dt

    @cached_property
    def angular_frequencies(self) -> np.ndarray:
        """Non-negative angular frequencies of ``numpy.fft.rfft`` along time."""
        return 2.0 * math.pi * np.fft.rfftfreq(self.nt, d=self.dt)

    def harmonic_order(self) -> np.ndarray:
        return self.angular_frequencies / self.omega
