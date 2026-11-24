"""Physical constants and the dimensionless system of the propagation equation.

The propagation equation is solved in the frame moving with the pulse:

    dE/dz = -1/2 * (dP/dt + Laplacian_perp A),      E = -dA/dt

with
    t  in atomic units of time (T_atom),
    r  in units of c / omega_p,
    z  in units of c / (omega_p^2 * T_atom),
    E, A in atomic units,

where omega_p is the plasma frequency of a singly ionised gas at the reference
density ``n_gas``.  In these units a fully ionised medium (one free electron
per atom) responds with dP/dt = -A, and an atomic dipole response enters as
dP/dt = <velocity of the bound electron> with a minus sign (electron charge -1).

The constants below are the ones used by the original C++ code (rounded CGS
values) so that results are reproducible; they are not CODATA values.
"""
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Units:
    speed_of_light: float = 3e10        # [cm/s]
    atomic_time: float = 2.42e-17       # [s]
    n_gas: float = 2.68e19              # [1/cm^3] reference density (normal conditions)
    electron_mass: float = 9.109e-28    # [g]
    electron_charge: float = 4.803e-10  # [statC]
    atomic_intensity: float = 3.5e16    # [W/cm^2] intensity of a field of 1 a.u.

    @property
    def omega_plasma(self) -> float:
        """Plasma frequency at the reference density [1/s]."""
        return math.sqrt(4.0 * math.pi * self.n_gas / self.electron_mass) * self.electron_charge

    @property
    def distance_scale(self) -> float:
        """Length of one dimensionless unit along the propagation axis [cm]."""
        return self.speed_of_light / (self.omega_plasma**2 * self.atomic_time)

    @property
    def transverse_scale(self) -> float:
        """Length of one dimensionless transverse unit [cm]."""
        return self.speed_of_light / self.omega_plasma

    @property
    def time_scale(self) -> float:
        """Duration of one dimensionless time unit [s]."""
        return self.atomic_time

    @property
    def susceptibility_scale(self) -> float:
        """Factor converting (n^2 - 1) into the dimensionless dP/dt coefficient.

        A linear medium with refractive index n gives dP/dt = (n^2-1) * s * dE/dt
        with s = 1 / (omega_p^2 T_atom^2) (``dimless()`` in the C++ code).
        """
        return 1.0 / (self.omega_plasma**2 * self.atomic_time**2)

    # conversions -----------------------------------------------------------
    def z_to_cm(self, z: float) -> float:
        return z * self.distance_scale

    def z_from_cm(self, z_cm: float) -> float:
        return z_cm / self.distance_scale

    def r_to_cm(self, r):
        return r * self.transverse_scale

    def r_from_cm(self, r_cm):
        return r_cm / self.transverse_scale

    def t_to_s(self, t):
        return t * self.time_scale

    def t_from_s(self, t_s):
        return t_s / self.time_scale

    def field_from_intensity(self, intensity: float) -> float:
        """Peak field [a.u.] for a peak intensity [W/cm^2]."""
        return math.sqrt(intensity / self.atomic_intensity)

    def wavelength_cm(self, omega: float) -> float:
        """Vacuum wavelength [cm] of a carrier with frequency ``omega`` [a.u.]."""
        return 2.0 * math.pi * self.speed_of_light * self.atomic_time / omega
