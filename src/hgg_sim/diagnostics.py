"""Quantities accumulated along the propagation axis (``postproc`` of the C++ code).

After every step and for every transverse point:

* ``peak_intensity`` -- max of (w(t) E)^2 inside an analysis window, where w
  is a sin^2 window over ``window_periods`` starting at ``window_start_periods``;
* ``harmonics`` -- |FFT(w E)|^2 summed over 2*bin_halfwidth+1 bins around each
  requested harmonic order;
* ``energy`` -- sum over the cross-section of int E^2 dt;
* ``final_<name>`` -- last time sample of every medium diagnostic (e.g. the
  population left after the pulse, written to Norma.dat by the C++ code).
"""
from __future__ import annotations

import logging
from typing import Sequence

import numpy as np

from .geometry.base import TransverseGeometry
from .grid import TimeGrid

log = logging.getLogger(__name__)


class PropagationDiagnostics:
    def __init__(self, time: TimeGrid, geometry: TransverseGeometry,
                 window_start_periods: float = 5, window_periods: int = 18,
                 harmonics: Sequence[float] | None = None, bin_halfwidth: int = 1):
        self.time = time
        self.geometry = geometry
        pp = time.points_per_period
        start = int(round(window_start_periods * pp))
        length = int(round(window_periods * pp))
        if start + length > time.nt:
            new_start = max(0, time.nt - length)
            length = min(length, time.nt)
            log.warning("analysis window [%d, %d) exceeds the time grid (%d points); using [%d, %d)",
                        start, start + length, time.nt, new_start, new_start + length)
            start = new_start
        self.start, self.length = start, length
        self.window = np.sin(np.pi * np.arange(length) / length) ** 2
        self.harmonics = np.asarray(harmonics if harmonics is not None else [], dtype=float)
        # bin of harmonic h in the spectrum of the window
        self.harmonic_bins = np.rint(self.harmonics * length / pp).astype(int)
        self.bin_halfwidth = bin_halfwidth
        nbins = length // 2 + 1
        if np.any(self.harmonic_bins + bin_halfwidth >= nbins):
            raise ValueError("requested harmonics exceed the Nyquist frequency of the window")
        self.weights = geometry.cell_weights()
        self.records: dict[str, list] = {"z": [], "step": []}

    def compute(self, E: np.ndarray, medium_diagnostics: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        n = self.geometry.n_points
        Ew = E.reshape(n, -1)[:, self.start:self.start + self.length] * self.window
        out = {"peak_intensity": np.max(Ew**2, axis=1),
               "energy": np.array(np.sum(np.sum(E**2, axis=-1) * self.weights) * self.time.dt)}
        if self.harmonics.size:
            spec = np.abs(np.fft.rfft(Ew, axis=1)) ** 2
            hw = self.bin_halfwidth
            out["harmonics"] = np.stack(
                [spec[:, b - hw:b + hw + 1].sum(axis=1) for b in self.harmonic_bins], axis=1)
        for name, values in medium_diagnostics.items():
            out[f"final_{name}"] = values.reshape(n, -1)[:, -1]
        return out

    def record(self, step: int, z: float, E: np.ndarray, medium_diagnostics: dict[str, np.ndarray]) -> None:
        values = self.compute(E, medium_diagnostics)
        n_prev = len(self.records["z"])
        self.records["z"].append(z)
        self.records["step"].append(step)
        # medium diagnostics may be absent at some z (e.g. zero gas density): pad with NaN
        for k, v in values.items():
            if k not in self.records:
                self.records[k] = [np.full_like(v, np.nan, dtype=float)] * n_prev
            self.records[k].append(v)
        for k, lst in self.records.items():
            if len(lst) == n_prev:
                lst.append(np.full_like(np.asarray(lst[-1]), np.nan, dtype=float))

    def arrays(self) -> dict[str, np.ndarray]:
        out = {k: np.asarray(v) for k, v in self.records.items()}
        if self.harmonics.size:
            out["harmonic_orders"] = self.harmonics
        return out

    def load(self, arrays: dict[str, np.ndarray]) -> None:
        self.records = {k: list(v) for k, v in arrays.items() if k != "harmonic_orders"}
