"""Output of field snapshots, diagnostics and restart checkpoints."""
from __future__ import annotations

import json
import os
from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np


def _atomic_savez(path: Path, **arrays) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


class OutputWriter(ABC):
    def __init__(self, directory: str | Path):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)

    def write_metadata(self, metadata: dict, grid: dict[str, np.ndarray]) -> None:
        with open(self.directory / "metadata.json", "w", encoding="utf8") as f:
            json.dump(metadata, f, indent=2, default=_json_default)
        _atomic_savez(self.directory / "grid.npz", **grid)

    @abstractmethod
    def write_snapshot(self, index: int, z: float, fields: dict[str, np.ndarray]) -> None:
        ...

    def write_diagnostics(self, diagnostics: dict[str, np.ndarray]) -> None:
        _atomic_savez(self.directory / "diagnostics.npz", **diagnostics)


def _json_default(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    return str(obj)


class NpzWriter(OutputWriter):
    """snapshots/snapshot_000012.npz (numbered in output order) with z and the requested fields."""

    def write_snapshot(self, index, z, fields):
        _atomic_savez(self.directory / "snapshots" / f"snapshot_{index:06d}.npz", z=np.array(z),
                      **fields)


class LegacyTextWriter(OutputWriter):
    """Layout of the C++ code: ``<z>/E.dat`` with one row per time sample and one
    column per transverse point; Imax.dat / HH_specIntens.dat / Norma.dat with
    one row per z step."""

    def __init__(self, directory, decimate: int = 1, binary: bool = False):
        super().__init__(directory)
        self.decimate = int(decimate)
        self.binary = binary

    def write_snapshot(self, index, z, fields):
        folder = self.directory / f"{z:f}"
        folder.mkdir(parents=True, exist_ok=True)
        for name, field in fields.items():
            data = field.reshape(-1, field.shape[-1])[:, ::self.decimate].T  # (nt, n_points)
            if self.binary:
                np.ascontiguousarray(data.T).tofile(folder / f"{name}.dat")
            else:
                np.savetxt(folder / f"{name}.dat", data, fmt="%24.16e", delimiter=" ", newline=" \n")

    def write_diagnostics(self, diagnostics):
        super().write_diagnostics(diagnostics)
        legacy = {"Imax.dat": diagnostics.get("peak_intensity"),
                  "Norma.dat": diagnostics.get("final_norm", diagnostics.get("final_ionization"))}
        if "harmonics" in diagnostics:
            legacy["HH_specIntens.dat"] = diagnostics["harmonics"][:, 0, :]  # on axis, as in C++
        for name, data in legacy.items():
            if data is not None:
                np.savetxt(self.directory / name, np.atleast_2d(data), fmt="%24.16e", delimiter=" ",
                           newline=" \n")


def make_writer(directory: str | Path, fmt: str = "npz", **kwargs) -> OutputWriter:
    if fmt == "npz":
        return NpzWriter(directory)
    if fmt in ("text", "legacy"):
        return LegacyTextWriter(directory, **kwargs)
    raise ValueError(f"unknown output format '{fmt}' (npz, text)")


# --- checkpoints -------------------------------------------------------------
def save_checkpoint(path: str | Path, *, E: np.ndarray, z: float, step: int,
                    stepper_state: dict, diagnostics: dict[str, np.ndarray]) -> None:
    arrays = {"E": E, "z": np.array(z), "step": np.array(step)}
    arrays.update({f"stepper__{k}": v for k, v in stepper_state.items()})
    arrays.update({f"diag__{k}": v for k, v in diagnostics.items()})
    _atomic_savez(Path(path), **arrays)


def load_checkpoint(path: str | Path) -> dict:
    with np.load(path) as data:
        out = {"E": data["E"], "z": float(data["z"]), "step": int(data["step"]),
               "stepper_state": {}, "diagnostics": {}}
        for k in data.files:
            if k.startswith("stepper__"):
                out["stepper_state"][k[len("stepper__"):]] = data[k]
            elif k.startswith("diag__"):
                out["diagnostics"][k[len("diag__"):]] = data[k]
    return out
