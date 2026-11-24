"""Static atomic potentials for the 2D TDSE (the field is polarised along x)."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass

import numpy as np


class Potential2D(ABC):
    name: str = "?"

    @abstractmethod
    def value(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """V(x, y)."""

    @abstractmethod
    def grad_x(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """dV/dx, whose expectation value is minus the dipole acceleration."""

    def describe(self) -> dict:
        return {"type": self.name, **asdict(self)}


@dataclass(frozen=True)
class Coulomb2D(Potential2D):
    """V = -Z / sqrt(x^2 + y^2 + a^2).

    With a = 0 (the C++ default) the singularity is avoided by the
    cell-centred grid, which never contains the origin.
    """

    charge: float = 1.0
    softening: float = 0.0
    name = "coulomb"

    def value(self, x, y):
        return -self.charge / np.sqrt(x * x + y * y + self.softening**2)

    def grad_x(self, x, y):
        return self.charge * x / (x * x + y * y + self.softening**2) ** 1.5


@dataclass(frozen=True)
class Harmonic2D(Potential2D):
    """V = (wx^2 x^2 + wy^2 y^2) / 2 -- exactly solvable, used in tests."""

    omega_x: float = 1.0
    omega_y: float = 1.0
    name = "harmonic"

    def value(self, x, y):
        return 0.5 * (self.omega_x**2 * x * x + self.omega_y**2 * y * y)

    def grad_x(self, x, y):
        return self.omega_x**2 * x + 0.0 * y


POTENTIALS: dict[str, type[Potential2D]] = {"coulomb": Coulomb2D, "harmonic": Harmonic2D}


def make_potential(spec: dict | Potential2D | None) -> Potential2D:
    if spec is None:
        return Coulomb2D()
    if isinstance(spec, Potential2D):
        return spec
    spec = dict(spec)
    kind = spec.pop("type", "coulomb")
    try:
        cls = POTENTIALS[kind]
    except KeyError:
        raise KeyError(f"unknown potential '{kind}'; known: {sorted(POTENTIALS)}") from None
    return cls(**spec)
