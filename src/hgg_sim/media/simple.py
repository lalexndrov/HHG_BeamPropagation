"""Vectorised classical media: vacuum, free-electron plasma, linear dispersion."""
from __future__ import annotations

from typing import Sequence

import numpy as np

from ..registry import MEDIA
from ..spectral import time_derivative
from .base import Medium, MediumResponse


@MEDIA.register("vacuum")
class Vacuum(Medium):
    def response(self, A, E):
        return MediumResponse(np.zeros_like(A))


@MEDIA.register("plasma")
class Plasma(Medium):
    """Cold free electrons, ``free_electrons`` per atom of the reference density.

    dP/dt = -free_electrons * A
    """

    def __init__(self, time, units, free_electrons: float = 1.0):
        super().__init__(time, units)
        self.free_electrons = free_electrons

    def response(self, A, E):
        return MediumResponse(-self.free_electrons * A)

    def describe(self):
        return {**super().describe(), "free_electrons": self.free_electrons}


# refractive indices of O2 used in dispersion.h (Ti:Sa fundamental and SH)
OXYGEN_BANDS = (
    {"low": 0.5, "high": 1.5, "n": 1.00003480},
    {"low": 1.5, "high": 2.5, "n": 1.00003513},
)


@MEDIA.register("linear_dispersion")
class LinearDispersion(Medium):
    """Linear medium with a piecewise-constant refractive index.

    dP/dt = (n(w)^2 - 1) * s * dE/dt in the Fourier domain, with
    s = ``units.susceptibility_scale``.  Bands are given in units of the
    reference frequency (``reference_omega``, the carrier by default) and use
    strict inequalities low < w/w_ref < high as in ``Oxygen_disp``; outside all
    bands n = 1.  ``preset = "oxygen"`` reproduces dispersion.h (where the
    reference frequency was the Ti:Sa 0.057 a.u.).
    """

    def __init__(self, time, units, bands: Sequence[dict] | None = None, preset: str | None = None,
                 reference_omega: float | None = None):
        super().__init__(time, units)
        if preset is not None:
            if preset != "oxygen":
                raise ValueError(f"unknown dispersion preset '{preset}'")
            bands = OXYGEN_BANDS
        if not bands:
            raise ValueError("linear_dispersion needs 'bands' or 'preset'")
        self.bands = [dict(b) for b in bands]
        self.reference_omega = time.omega if reference_omega is None else reference_omega
        w = time.angular_frequencies / self.reference_omega
        coef = np.zeros_like(w)
        for b in self.bands:
            sel = (w > b["low"]) & (w < b["high"])
            coef[sel] = (b["n"] ** 2 - 1.0) * units.susceptibility_scale
        self._coef = coef

    def response(self, A, E):
        return MediumResponse(time_derivative(E, self.time, self._coef))

    def describe(self):
        return {**super().describe(), "bands": self.bands, "reference_omega": self.reference_omega}
