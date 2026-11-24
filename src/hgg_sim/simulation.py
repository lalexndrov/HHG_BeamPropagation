"""Propagation driver (``main`` of testAdamsMulton.cpp)."""
from __future__ import annotations

import logging
import time as _time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np

from .diagnostics import PropagationDiagnostics
from .geometry.base import TransverseGeometry
from .grid import TimeGrid
from .io import load_checkpoint, make_writer, save_checkpoint
from .pulses.base import Pulse
from .propagation.linear import LinearPropagator
from .propagation.rhs import PropagationRHS
from .propagation.steppers import (AdamsMoulton2, EulerPredictorCorrector, IntegratingFactorAM2,
                                   IntegratingFactorEuler, Stepper)
from .units import Units

log = logging.getLogger(__name__)

SCHEMES = ("adams_moulton2", "euler", "if_adams_moulton2", "if_euler")


@dataclass
class PropagationSettings:
    """``n_steps`` steps of ``dz``.

    Schemes: ``adams_moulton2`` / ``euler`` are those of the C++ code; the
    ``if_`` variants integrate diffraction exactly (integrating factor), which
    removes the dz ~ dr^2 stability limit.  With the two-step schemes the first
    step is made by ``bootstrap_substeps`` Euler sub-steps of dz/bootstrap_substeps
    (``InStNu`` in C++), the rest by the two-step scheme."""

    dz: float
    n_steps: int
    scheme: str = "adams_moulton2"
    bootstrap_substeps: int = 50
    corrector_iterations: int = 1

    def __post_init__(self):
        if self.scheme not in SCHEMES:
            raise ValueError(f"unknown scheme '{self.scheme}' ({', '.join(SCHEMES)})")
        if self.n_steps < 1 or self.dz <= 0:
            raise ValueError("propagation needs n_steps >= 1 and dz > 0")

    @property
    def integrating_factor(self) -> bool:
        return self.scheme.startswith("if_")

    @property
    def two_step(self) -> bool:
        return self.scheme.endswith("adams_moulton2")


@dataclass
class OutputSettings:
    directory: str = "output"
    format: str = "npz"
    every: int = 10
    bootstrap: bool = True
    fields: Sequence[str] = ("E", "A")
    checkpoint: bool = True
    decimate: int = 1


@dataclass
class SimulationResult:
    E: np.ndarray
    z: float
    diagnostics: dict[str, np.ndarray]
    rhs_calls: int
    wall_time: float = 0.0
    extra: dict = field(default_factory=dict)


class Simulation:
    def __init__(self, *, time: TimeGrid, units: Units, geometry: TransverseGeometry, pulse: Pulse,
                 rhs: PropagationRHS, propagation: PropagationSettings, output: OutputSettings,
                 diagnostics: PropagationDiagnostics, config: dict | None = None):
        self.time = time
        self.units = units
        self.geometry = geometry
        self.pulse = pulse
        self.rhs = rhs
        self.propagation = propagation
        self.output = output
        self.diagnostics = diagnostics
        self.config = config or {}
        if rhs.diffraction == propagation.integrating_factor:
            raise ValueError(f"scheme '{propagation.scheme}' needs PropagationRHS(diffraction="
                             f"{not propagation.integrating_factor})")
        self._propagator = None

    @property
    def executor(self):
        return self.rhs.executor

    @property
    def checkpoint_path(self) -> Path:
        return Path(self.output.directory) / "checkpoint.npz"

    def describe(self) -> dict:
        u = self.units
        medium = self.rhs.medium
        return {
            "units": {**asdict(u), "distance_scale_cm": u.distance_scale,
                      "transverse_scale_cm": u.transverse_scale},
            "time": {"omega": self.time.omega, "periods": self.time.periods,
                     "points_per_period": self.time.points_per_period, "nt": self.time.nt,
                     "dt": self.time.dt},
            "geometry": self.geometry.describe(),
            "pulse": self.pulse.describe(),
            "medium": medium.describe() if medium is not None else {"type": "none"},
            "propagation": {**asdict(self.propagation),
                            "length": self.propagation.dz * self.propagation.n_steps,
                            "length_cm": u.z_to_cm(self.propagation.dz * self.propagation.n_steps)},
            "config": self.config,
        }

    @property
    def propagator(self) -> LinearPropagator:
        if self._propagator is None:
            self._propagator = LinearPropagator(self.geometry, self.rhs.integrator)
        return self._propagator

    def _make_stepper(self, h: float, two_step: bool) -> Stepper:
        p = self.propagation
        if p.integrating_factor:
            if two_step:
                return IntegratingFactorAM2(h, self.propagator)
            return IntegratingFactorEuler(h, self.propagator, p.corrector_iterations)
        if two_step:
            return AdamsMoulton2(h)
        return EulerPredictorCorrector(h, p.corrector_iterations)

    def _snapshot(self, writer, z: float, E: np.ndarray, medium_diag: dict) -> None:
        fields = {}
        for name in self.output.fields:
            if name == "E":
                fields[name] = E
            elif name == "A":
                fields[name] = self.rhs.integrator.vector_potential(E)
            elif name in medium_diag:
                fields[name] = medium_diag[name]
        index = len(self.diagnostics.records["z"])
        writer.write_snapshot(index, z, fields)

    def _save(self, writer, E, z, step, stepper) -> None:
        writer.write_diagnostics(self.diagnostics.arrays())
        if self.output.checkpoint:
            save_checkpoint(self.checkpoint_path, E=E, z=z, step=step,
                            stepper_state=stepper.state_dict(), diagnostics=self.diagnostics.arrays())

    def run(self, resume: bool = False) -> SimulationResult | None:
        executor = self.executor
        if executor is not None and not executor.is_root:
            executor.worker_loop()
            return None
        try:
            return self._run(resume)
        finally:
            if executor is not None:
                executor.close()

    def _run(self, resume: bool) -> SimulationResult:
        t_start = _time.perf_counter()
        p, out = self.propagation, self.output
        kwargs = {"decimate": out.decimate} if out.format in ("text", "legacy") else {}
        writer = make_writer(out.directory, out.format, **kwargs)
        stepper = self._make_stepper(p.dz, p.two_step)
        rhs = self.rhs

        if resume and self.checkpoint_path.exists():
            ck = load_checkpoint(self.checkpoint_path)
            E, z, step = ck["E"], ck["z"], ck["step"]
            stepper.load_state_dict(ck["stepper_state"])
            self.diagnostics.load(ck["diagnostics"])
            log.info("resuming from step %d (z = %g)", step, z)
        else:
            if resume:
                log.warning("no checkpoint in %s, starting from z = 0", out.directory)
            E = self.pulse.field()
            z, step = 0.0, 0
            writer.write_metadata(self.describe(), self._grid_arrays())
            self._snapshot(writer, z, E, {})
            if p.two_step:
                stepper.set_history(rhs(E, 0.0).dEdz)
                n_sub = p.bootstrap_substeps
                boot = self._make_stepper(p.dz / n_sub, two_step=False)
                log.info("bootstrap: %d implicit Euler sub-steps", n_sub)
                for i in range(n_sub):
                    E, r = boot.step(rhs, E, z)
                    z = p.dz * (i + 1) / n_sub
                    self.diagnostics.record(step + (i + 1) / n_sub, z, E, r.diagnostics)
                    if out.bootstrap:
                        self._snapshot(writer, z, E, r.diagnostics)
                step, z = 1, p.dz
                self._save(writer, E, z, step, stepper)

        log.info("marching with %s, dz = %g, %d steps", p.scheme, p.dz, p.n_steps)
        while step < p.n_steps:
            E, r = stepper.step(rhs, E, z)
            step += 1
            z = step * p.dz
            self.diagnostics.record(step, z, E, r.diagnostics)
            if step % out.every == 0 or step == p.n_steps:
                self._snapshot(writer, z, E, r.diagnostics)
                self._save(writer, E, z, step, stepper)
                log.info("step %d/%d  z = %.6g (%.4g cm)  rhs calls %d", step, p.n_steps, z,
                         self.units.z_to_cm(z), rhs.n_calls)
        wall = _time.perf_counter() - t_start
        log.info("done: z = %g, %d rhs calls, %.1f s", z, rhs.n_calls, wall)
        return SimulationResult(E, z, self.diagnostics.arrays(), rhs.n_calls, wall)

    def _grid_arrays(self) -> dict[str, np.ndarray]:
        grid = {"t": self.time.t, "radius": self.geometry.radius(),
                "cell_weights": self.geometry.cell_weights()}
        for i, c in enumerate(self.geometry.coordinates()):
            grid[f"coord{i}"] = np.broadcast_to(c, self.geometry.shape)
        return grid
