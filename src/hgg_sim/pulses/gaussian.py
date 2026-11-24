"""Gaussian two-colour pulses (``gaussPulse`` of the C++ code)."""
from __future__ import annotations

import logging
import math
from typing import Sequence

import numpy as np

from ..registry import PULSES
from .base import Pulse, transverse_gaussian

log = logging.getLogger(__name__)

_ALPHA = math.sqrt(math.log(4.0))


@PULSES.register("gaussian_two_color")
class GaussianTwoColorPulse(Pulse):
    """Plane-wave two-colour pulse (1D branch of ``gaussPulse``).

    E = E0 g (cos(w t') + sh_ratio g^(sh_envelope_power-1) cos(2 w t' + sh_phase)),
    g = exp(-(4 sqrt(ln 4) t'/T)^2),  t' = t - t_center,  T = duration_periods * period.
    """

    def __init__(self, time, geometry, units, intensity: float = 2e13,
                 duration_periods: float = 160, center_periods: float | None = None,
                 sh_ratio: float = 1.0, sh_phase: float = 0.0, sh_envelope_power: float = 1.0,
                 transverse_waist_cm: float | Sequence[float] | None = None,
                 transverse_center_cm: Sequence[float] | None = None):
        super().__init__(time, geometry, units)
        self.intensity = intensity
        self.duration_periods = duration_periods
        self.center_periods = duration_periods / 2 + 1 if center_periods is None else center_periods
        self.sh_ratio = sh_ratio
        self.sh_phase = sh_phase
        self.sh_envelope_power = sh_envelope_power
        self.transverse_waist_cm = transverse_waist_cm
        self.transverse_center_cm = transverse_center_cm

    def field(self) -> np.ndarray:
        tg = self.time
        e0 = self.units.field_from_intensity(self.intensity)
        tp = tg.t - self.center_periods * tg.period
        g = np.exp(-((4.0 * _ALPHA * tp / (self.duration_periods * tg.period)) ** 2))
        temporal = e0 * g * (np.cos(tg.omega * tp)
                             + self.sh_ratio * g ** (self.sh_envelope_power - 1.0)
                             * np.cos(2.0 * tg.omega * tp + self.sh_phase))
        profile = transverse_gaussian(self.geometry, self.units, self.transverse_waist_cm,
                                      self.transverse_center_cm)
        return profile[..., None] * temporal

    def describe(self) -> dict:
        return {**super().describe(), "intensity_W_cm2": self.intensity,
                "duration_periods": self.duration_periods, "sh_ratio": self.sh_ratio,
                "sh_phase": self.sh_phase}


@PULSES.register("focused_gaussian")
class FocusedGaussianPulse(Pulse):
    """Beam focused by a lens, taken a distance before the focus (2D branch of ``gaussPulse``).

    The spherical phase front of radius ``curvature`` is converted into a
    radius-dependent delay; the second harmonic has amplitude
    ``sh_ratio`` * (envelope)^2 as in the C++ code.  The radius is taken from the
    geometry, so the same pulse works on axisymmetric and Cartesian grids.
    """

    def __init__(self, time, geometry, units, intensity_lens: float = 2e13,
                 beam_radius_lens_cm: float = 0.35, focal_length_cm: float = 30.0,
                 distance_to_focus_cm: float = 0.3, duration_periods: float = 160,
                 center_periods: float | None = None, sh_ratio: float = 0.1, sh_phase: float = 0.0):
        super().__init__(time, geometry, units)
        self.intensity_lens = intensity_lens
        self.beam_radius_lens_cm = beam_radius_lens_cm
        self.focal_length_cm = focal_length_cm
        self.distance_to_focus_cm = distance_to_focus_cm
        self.duration_periods = duration_periods
        self.center_periods = duration_periods / 2 + 3 if center_periods is None else center_periods
        self.sh_ratio = sh_ratio
        self.sh_phase = sh_phase

        lam = units.wavelength_cm(time.omega)
        rin = beam_radius_lens_cm
        a = math.pi * rin**2 / (lam * focal_length_cm)
        self.waist_cm = rin / math.sqrt(1.0 + a * a)                      # radius in focus
        a = lam * distance_to_focus_cm / (math.pi * self.waist_cm**2)
        self.beam_radius_cm = self.waist_cm * math.sqrt(1.0 + a * a)      # radius at z = 0
        self.curvature_cm = distance_to_focus_cm * (1.0 + 1.0 / (a * a))  # phase-front curvature
        self.intensity = intensity_lens * (rin / self.beam_radius_cm) ** 2
        self.wavelength_cm = lam

        extent = units.r_to_cm(float(np.max(geometry.radius())))
        if geometry.n_points > 1 and extent <= 2.0 * self.beam_radius_cm:
            log.warning("transverse grid (%.3g cm) is narrower than twice the beam radius "
                        "(%.3g cm); increase it %.2f times", extent, self.beam_radius_cm,
                        2.0 * self.beam_radius_cm / extent)

    def field(self) -> np.ndarray:
        tg, u = self.time, self.units
        c = u.speed_of_light
        e0 = u.field_from_intensity(self.intensity)
        r_tr = u.r_to_cm(self.geometry.radius())[..., None]
        R, curv = self.beam_radius_cm, self.curvature_cm

        with np.errstate(invalid="ignore"):
            gamma = np.where(curv >= r_tr, np.arcsin(np.minimum(r_tr / curv, 1.0)), np.inf)
        g_r = np.exp(-((curv / R * gamma) ** 2))

        t_s = u.t_to_s(tg.t - self.center_periods * tg.period)
        zz = c * t_s + curv
        path = np.sqrt(zz**2 + r_tr**2) - curv                           # [cm]
        g_t = np.exp(-((4.0 * _ALPHA * u.t_from_s(path / c) / (self.duration_periods * tg.period)) ** 2))
        g = g_r * g_t
        k = 2.0 * math.pi / self.wavelength_cm
        return e0 * g * (np.cos(k * path) + self.sh_ratio * g * np.cos(2.0 * k * path + self.sh_phase))

    def describe(self) -> dict:
        u = self.units
        return {**super().describe(),
                "intensity_start_W_cm2": self.intensity,
                "beam_radius_start_cm": self.beam_radius_cm,
                "beam_radius_start_dimless": u.r_from_cm(self.beam_radius_cm),
                "waist_cm": self.waist_cm,
                "curvature_cm": self.curvature_cm,
                "wavelength_cm": self.wavelength_cm,
                "duration_periods": self.duration_periods}
