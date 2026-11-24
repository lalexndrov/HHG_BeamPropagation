"""Timing of the expensive medium models at production sizes.

    python benchmarks/bench_media.py [--tdse-steps 50]
"""
import argparse
import time

import numpy as np

from hgg_sim.grid import TimeGrid
from hgg_sim.media.lewenstein import ground_state_amplitude, lewenstein_dipole
from hgg_sim.media.tdse import Coulomb2D, SplitOperatorTDSE2D


def bench_tdse(steps: int, workers: int | None):
    s = SplitOperatorTDSE2D(5120, 512, 0.3, 0.3, Coulomb2D(), fft_workers=workers)
    X, Y = np.meshgrid(s.x, s.y, indexing="ij")
    psi0 = (np.exp(-(X**2 + Y**2)) / np.sqrt(np.pi / 2)).astype(complex)
    dt = 2 * np.pi / (0.0212 * 16000)
    A = 0.05 * np.sin(np.arange(steps) * dt * 0.0212)
    s.propagate(psi0, A[:2], dt)  # compile kernels, build operators
    t = time.perf_counter()
    s.propagate(psi0, A, dt)
    per_step = (time.perf_counter() - t) / steps
    print(f"TDSE 5120x512: {per_step * 1e3:.1f} ms/step -> {per_step * 320000 / 3600:.2f} h "
          f"per transverse point per medium call (320000 steps)")


def bench_lewenstein(periods: int, pp: int):
    tg = TimeGrid(omega=0.057, periods=periods, points_per_period=pp)
    E = 0.05 * np.sin(np.pi * tg.t / tg.t[-1]) ** 2 * np.sin(tg.omega * tg.t)
    A = -np.cumsum(E) * tg.dt
    g = ground_state_amplitude(E, tg.dt)
    lewenstein_dipole(A[:100], E[:100], g[:100], tg.dt, window=10)  # compile
    t = time.perf_counter()
    lewenstein_dipole(A, E, g, tg.dt, window=pp)
    el = time.perf_counter() - t
    print(f"Lewenstein nt={tg.nt}, window={pp}: {el * 1e3:.1f} ms per point "
          f"({tg.nt * pp / el / 1e6:.0f} M pair-terms/s)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tdse-steps", type=int, default=30)
    ap.add_argument("--fft-workers", type=int, default=None)
    args = ap.parse_args()
    bench_lewenstein(40, 256)
    bench_lewenstein(20, 1600)
    bench_tdse(args.tdse_steps, args.fft_workers)
