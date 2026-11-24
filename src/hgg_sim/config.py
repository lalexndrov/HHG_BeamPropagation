"""Build a ``Simulation`` from a TOML configuration (see configs/*.toml)."""
from __future__ import annotations

import copy
import tomllib
from pathlib import Path

import numpy as np

from . import geometry as _geometry  # noqa: F401  (registers geometries)
from . import media as _media  # noqa: F401  (registers media)
from . import pulses as _pulses  # noqa: F401  (registers pulses)
from .diagnostics import PropagationDiagnostics
from .grid import TimeGrid
from .parallel import make_executor
from .propagation.rhs import DensityProfile, PropagationRHS
from .registry import GEOMETRIES, MEDIA, PULSES
from .simulation import OutputSettings, PropagationSettings, Simulation
from .spectral import SpectralIntegrator
from .units import Units

SECTIONS = {"units", "time", "geometry", "pulse", "medium", "time_integral", "propagation",
            "diagnostics", "output", "parallel"}


def load_config(path: str | Path) -> dict:
    with open(path, "rb") as f:
        return tomllib.load(f)


def _typed(section: dict, name: str) -> tuple[str, dict]:
    params = dict(section)
    try:
        kind = params.pop("type")
    except KeyError:
        raise ValueError(f"[{name}] needs a 'type'") from None
    return kind, params


def _harmonics(spec) -> list[float] | None:
    if spec is None:
        return None
    if isinstance(spec, dict):
        return list(np.arange(spec["start"], spec["stop"] + 0.5 * spec.get("step", 1), spec.get("step", 1)))
    return list(spec)


def _density(medium_cfg: dict, units: Units) -> DensityProfile:
    profile = medium_cfg.pop("density_profile", None)
    density = medium_cfg.pop("density", 1.0)
    if profile is None:
        return DensityProfile(density=density)
    profile = dict(profile)
    if "z_cm" in profile:
        z = [units.z_from_cm(v) for v in profile.pop("z_cm")]
    else:
        z = profile.pop("z")
    return DensityProfile(z=z, density=profile.pop("density"))


def build_simulation(config: dict, *, executor: str | None = None, workers: int | None = None,
                     output_dir: str | None = None) -> Simulation:
    cfg = copy.deepcopy(config)
    unknown = set(cfg) - SECTIONS
    if unknown:
        raise ValueError(f"unknown config sections: {sorted(unknown)}")

    units = Units(**cfg.get("units", {}))
    time = TimeGrid(**cfg["time"])
    par = dict(cfg.get("parallel", {}))
    fft_workers = par.pop("fft_workers", None)

    kind, params = _typed(cfg.get("geometry", {"type": "planar"}), "geometry")
    geom_cls = GEOMETRIES.get(kind)
    if kind != "planar":
        params.setdefault("workers", fft_workers)
    geometry = geom_cls(**params)

    kind, params = _typed(cfg["pulse"], "pulse")
    pulse = PULSES.get(kind)(time, geometry, units, **params)

    medium_cfg = dict(cfg.get("medium", {"type": "vacuum"}))
    density = _density(medium_cfg, units)
    kind, params = _typed(medium_cfg, "medium")
    medium = MEDIA.get(kind)(time, units, **params)

    exec_kind = executor or par.pop("executor", "serial")
    exec_workers = workers or par.pop("workers", None)
    chunk_size = par.pop("chunk_size", None)
    par.pop("executor", None)
    par.pop("workers", None)
    if par:
        raise ValueError(f"unknown [parallel] options: {sorted(par)}")

    integrator = SpectralIntegrator(time, workers=fft_workers, **cfg.get("time_integral", {}))

    diag_cfg = dict(cfg.get("diagnostics", {}))
    diag_cfg["harmonics"] = _harmonics(diag_cfg.get("harmonics"))
    diagnostics = PropagationDiagnostics(time, geometry, **diag_cfg)

    out_cfg = dict(cfg.get("output", {}))
    if output_dir is not None:
        out_cfg["directory"] = output_dir
    propagation = PropagationSettings(**cfg["propagation"])
    output = OutputSettings(**out_cfg)

    # last: may start worker processes and compute expensive medium state
    ex = make_executor(exec_kind, medium, workers=exec_workers, chunk_size=chunk_size)
    rhs = PropagationRHS(geometry, integrator, medium, ex, density,
                         diffraction=not propagation.integrating_factor)
    return Simulation(time=time, units=units, geometry=geometry, pulse=pulse, rhs=rhs,
                      propagation=propagation, output=output, diagnostics=diagnostics, config=config)
