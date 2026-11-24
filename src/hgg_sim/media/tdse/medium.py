"""Gas response from the 2D TDSE (``qmGas`` of the C++ code)."""
from __future__ import annotations

import hashlib
import json
import logging
import os
from pathlib import Path

import numpy as np

from ...registry import MEDIA
from ..base import PointwiseMedium
from .potentials import make_potential
from .solver import SplitOperatorTDSE2D

log = logging.getLogger(__name__)


@MEDIA.register("tdse2d")
class TDSEMedium(PointwiseMedium):
    """Single-active-electron 2D TDSE at every transverse point.

    For each point the atom starts in the ground state, is driven by A(t)
    (velocity gauge, polarisation along x) and returns

        dP/dt = J - A,   J(t) = int_0^t <dV/dx> dt'

    i.e. minus the electron velocity <p> + A.  The diagnostics are
    ``dipole_acceleration`` (<dV/dx>, written as "P" by the C++ code) and
    ``norm`` (population left on the grid, "Norm").

    ``after_pulse_periods`` extends the propagation by field-free periods
    (``nAFP`` in C++, 0 there); ``ground_state_cache`` is a directory where
    the ground state is stored and reused between runs.
    """

    diagnostic_names = ("dipole_acceleration", "norm")

    def __init__(self, time, units, nx: int = 5120, ny: int = 512, dx: float = 0.3,
                 dy: float | None = None, potential: dict | None = None,
                 absorber_strength: float = 30.0, num_states: int = 1, symmetry: int = 0,
                 precision: float = 2e-11, max_iterations: int = 1_000_000,
                 after_pulse_periods: int = 0, fft_workers: int | None = None,
                 fft_backend: str = "auto", ground_state_cache: str | None = None):
        super().__init__(time, units)
        self.params = dict(nx=nx, ny=ny, dx=dx, dy=dx if dy is None else dy,
                           absorber_strength=absorber_strength)
        self.potential = make_potential(potential)
        self.num_states = num_states
        self.symmetry = symmetry
        self.precision = precision
        self.max_iterations = max_iterations
        self.after_pulse_periods = after_pulse_periods
        self.ground_state_cache = ground_state_cache
        self.fft_workers = fft_workers
        self.fft_backend = fft_backend
        self._solver: SplitOperatorTDSE2D | None = None
        self.psi0: np.ndarray | None = None
        self.ground_energy: float | None = None

    # The solver only holds arrays derived from the parameters (and FFTW plans,
    # which cannot be pickled): it is built lazily in every process.
    @property
    def solver(self) -> SplitOperatorTDSE2D:
        if self._solver is None:
            self._solver = SplitOperatorTDSE2D(potential=self.potential, fft_workers=self.fft_workers,
                                               fft_backend=self.fft_backend, **self.params)
        return self._solver

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_solver"] = None
        return state

    def set_threads(self, n: int) -> None:
        if self.fft_workers is None:
            self.fft_workers = n
            self._solver = None

    # -- ground state ---------------------------------------------------------
    def _cache_key(self) -> str:
        spec = {**self.params, "potential": self.potential.describe(), "num_states": self.num_states,
                "symmetry": self.symmetry, "precision": self.precision}
        return hashlib.sha1(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:16]

    def prepare(self) -> None:
        if self.psi0 is not None:
            return
        path = None
        if self.ground_state_cache:
            path = Path(self.ground_state_cache) / f"tdse2d_ground_{self._cache_key()}.npz"
            if path.exists():
                with np.load(path) as data:
                    self.psi0 = data["psi"]
                    self.ground_energy = float(data["energy"])
                log.info("TDSE ground state loaded from %s (E = %.12g)", path, self.ground_energy)
                return
        self.psi0, self.ground_energy = self.solver.ground_state(
            self.num_states, self.symmetry, self.precision, self.max_iterations)
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(path.stem + f".{os.getpid()}.tmp.npz")
            np.savez(tmp, psi=self.psi0, energy=self.ground_energy)
            os.replace(tmp, path)

    def export_state(self):
        self.prepare()
        return {"psi0": self.psi0, "ground_energy": self.ground_energy}

    def import_state(self, state):
        if state is not None:
            self.psi0 = state["psi0"]
            self.ground_energy = state["ground_energy"]

    # -- response -------------------------------------------------------------
    def point_response(self, a, e):
        self.prepare()
        nt = self.time.nt
        dt = self.time.dt
        n_total = nt + self.after_pulse_periods * self.time.points_per_period
        a_ext = np.zeros(n_total)
        a_ext[:nt] = a
        R, S = self.solver.propagate(self.psi0, a_ext, dt)
        J = np.zeros(n_total)
        np.cumsum((R[:-1] + R[1:]) * (0.5 * dt), out=J[1:])
        return J[:nt] - a, {"dipole_acceleration": R[:nt], "norm": S[:nt]}

    def describe(self):
        return {**super().describe(), **self.params, "potential": self.potential.describe(),
                "ground_energy": self.ground_energy, "after_pulse_periods": self.after_pulse_periods}
