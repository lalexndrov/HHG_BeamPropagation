"""Medium response interface.

A medium maps the vector potential A(t) and field E(t) to the polarisation
current dP/dt that enters the propagation equation.  Fields are passed as
arrays of shape ``(n_points, nt)``: one row per transverse point.

* ``local`` media (the default, and every model of the original code) compute
  each row independently, so the executor may split the rows between
  processes / MPI ranks.  Implementing ``point_response`` for a single row is
  enough (``PointwiseMedium``); vectorised models override ``response``.
* Non-local media (e.g. with transverse coupling) set ``local = False`` and
  receive the full field with its transverse shape.

Besides dP/dt a medium may return named diagnostics (populations, dipoles...)
with shape ``(n_points, nt)``.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np

from ..grid import TimeGrid
from ..units import Units


@dataclass
class MediumResponse:
    dpdt: np.ndarray
    diagnostics: dict[str, np.ndarray] = field(default_factory=dict)

    @staticmethod
    def concatenate(parts: list["MediumResponse"]) -> "MediumResponse":
        parts = [p for p in parts if p.dpdt.shape[0] > 0]
        dpdt = np.concatenate([p.dpdt for p in parts], axis=0)
        names = parts[0].diagnostics.keys() if parts else ()
        diag = {k: np.concatenate([p.diagnostics[k] for p in parts], axis=0) for k in names}
        return MediumResponse(dpdt, diag)

    def reshape(self, shape: tuple[int, ...]) -> "MediumResponse":
        return MediumResponse(self.dpdt.reshape(shape),
                              {k: v.reshape(shape[:-1] + v.shape[1:]) for k, v in self.diagnostics.items()})


class Medium(ABC):
    registry_name: str = "?"
    local: bool = True
    #: names of the diagnostics returned by ``response``
    diagnostic_names: tuple[str, ...] = ()

    def __init__(self, time: TimeGrid, units: Units):
        self.time = time
        self.units = units

    @abstractmethod
    def response(self, A: np.ndarray, E: np.ndarray) -> MediumResponse:
        """dP/dt for fields of shape ``(n_points, nt)``."""

    # Hooks for expensive one-off initialisation (e.g. a TDSE ground state).
    # Executors call ``prepare`` on the root process and ship the result to
    # the workers with ``export_state`` / ``import_state``.
    def prepare(self) -> None:
        pass

    def export_state(self) -> dict | None:
        return None

    def import_state(self, state: dict | None) -> None:
        pass

    def set_threads(self, n: int) -> None:
        """Threads this medium may use (called in worker processes of a pool)."""

    def describe(self) -> dict:
        return {"type": self.registry_name}


class PointwiseMedium(Medium):
    """Medium defined by the response of a single transverse point."""

    @abstractmethod
    def point_response(self, a: np.ndarray, e: np.ndarray) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """Return dP/dt and diagnostics (each of length nt) for one point."""

    def response(self, A: np.ndarray, E: np.ndarray) -> MediumResponse:
        n, nt = A.shape
        dpdt = np.empty((n, nt))
        diag = {name: np.empty((n, nt)) for name in self.diagnostic_names}
        for i in range(n):
            dpdt[i], d = self.point_response(A[i], E[i])
            for name in self.diagnostic_names:
                diag[name][i] = d[name]
        return MediumResponse(dpdt, diag)
