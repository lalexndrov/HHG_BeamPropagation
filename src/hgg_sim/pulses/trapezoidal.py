"""Flat-top pulse with sin^2 ramps (``trapezPulse`` of the C++ code)."""
from __future__ import annotations

from typing import Sequence

import numpy as np

from ..registry import PULSES
from .base import Pulse, transverse_gaussian


@PULSES.register("trapezoidal")
class TrapezoidalPulse(Pulse):
    """E = E0 * f(t) * sin(omega t + phase) * transverse profile.

    f rises as sin^2 over ``ramp_periods``, stays 1 for ``flat_periods`` and
    falls back over ``ramp_periods``; zero elsewhere.  The defaults (4/10/4
    periods, 7e14 W/cm^2) are those of the C++ code, which only had the
    plane-wave version; ``transverse_waist_cm`` adds a Gaussian cross-section.
    """

    def __init__(self, time, geometry, units, intensity: float = 7e14,
                 ramp_periods: float = 4, flat_periods: float = 10, delay_periods: float = 0,
                 phase: float = 0.0, transverse_waist_cm: float | Sequence[float] | None = None,
                 transverse_center_cm: Sequence[float] | None = None):
        super().__init__(time, geometry, units)
        self.intensity = intensity
        self.ramp_periods = ramp_periods
        self.flat_periods = flat_periods
        self.delay_periods = delay_periods
        self.phase = phase
        self.transverse_waist_cm = transverse_waist_cm
        self.transverse_center_cm = transverse_center_cm
        total = 2 * ramp_periods + flat_periods + delay_periods
        if total > time.periods:
            raise ValueError(f"trapezoidal pulse needs {total} periods, grid has {time.periods}")

    def envelope(self) -> np.ndarray:
        pp = self.time.points_per_period
        j = np.arange(self.time.nt) - self.delay_periods * pp
        ramp = self.ramp_periods * pp
        flat_end = ramp + self.flat_periods * pp
        end = flat_end + ramp
        f = np.zeros(self.time.nt)
        up = (j >= 0) & (j < ramp)
        f[up] = np.sin(np.pi * j[up] / (2.0 * ramp)) ** 2
        f[(j >= ramp) & (j < flat_end)] = 1.0
        down = (j >= flat_end) & (j < end)
        f[down] = np.sin(np.pi * (end - j[down]) / (2.0 * ramp)) ** 2
        return f

    def field(self) -> np.ndarray:
        e0 = self.units.field_from_intensity(self.intensity)
        temporal = e0 * self.envelope() * np.sin(self.time.omega * self.time.t + self.phase)
        profile = transverse_gaussian(self.geometry, self.units, self.transverse_waist_cm,
                                      self.transverse_center_cm)
        return profile[..., None] * temporal

    def describe(self) -> dict:
        return {**super().describe(), "intensity_W_cm2": self.intensity,
                "peak_field_au": self.units.field_from_intensity(self.intensity),
                "ramp_periods": self.ramp_periods, "flat_periods": self.flat_periods}
