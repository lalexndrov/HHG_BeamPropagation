"""Split-operator solver of the 2D TDSE in the velocity gauge.

    i dpsi/dt = [ (p + A(t) e_x)^2 / 2 + V(x, y) ] psi      (A^2 term dropped)

Port of ``initial_state2`` / ``split_step2`` from Split_step.h.  Differences
in implementation, not in the scheme:

* the y and x sweeps of the kinetic step are done with one 2D FFT (the two
  kinetic factors commute);
* potential and absorber factors are precomputed instead of evaluating
  cos/sin/exp at every grid point and step;
* the trailing half potential step of step n and the leading one of step n+1
  are fused; observables are taken from |H_V psi|^2 = |H_V|^2 |psi|^2 with
  precomputed weights, so each step makes one pass over memory in a numba
  kernel besides the two FFTs;
* the FFTs run in place through FFTW (pyfftw) when it is installed, which is
  2-3x faster than scipy's pocketfft on large grids with several threads.
"""
from __future__ import annotations

import importlib.util
import logging
import math
import os

import numpy as np
import scipy.fft as sfft
from numba import njit, prange

from .potentials import Potential2D

log = logging.getLogger(__name__)


@njit(parallel=True, cache=True)
def _apply_kinetic(psi, kin, phase_x):  # pragma: no cover - compiled
    nx, ny = psi.shape
    for i in prange(nx):
        ph = phase_x[i]
        for j in range(ny):
            psi[i, j] *= kin[i, j] * ph


@njit(parallel=True, cache=True)
def _observe_and_scale(psi, scale, w_r, w_s):  # pragma: no cover - compiled
    nx, ny = psi.shape
    r_rows = np.zeros(nx)
    s_rows = np.zeros(nx)
    for i in prange(nx):
        r = 0.0
        s = 0.0
        for j in range(ny):
            v = psi[i, j]
            d = v.real * v.real + v.imag * v.imag
            r += d * w_r[i, j]
            s += d * w_s[i, j]
            psi[i, j] = v * scale[i, j]
        r_rows[i] = r
        s_rows[i] = s
    return r_rows.sum(), s_rows.sum()


class _FFT2:
    """In-place 2D FFT pair on a fixed buffer; numpy normalisation (1/N on the inverse)."""

    def __init__(self, shape: tuple[int, int], backend: str = "auto", workers: int | None = None,
                 planner: str = "FFTW_MEASURE"):
        if backend == "auto":
            backend = "fftw" if importlib.util.find_spec("pyfftw") else "scipy"
        self.backend = backend
        self.workers = workers
        if backend == "fftw":
            import pyfftw
            threads = workers if workers and workers > 0 else (os.cpu_count() or 1)
            self.buf = pyfftw.empty_aligned(shape, dtype="complex128")
            self._fwd = pyfftw.FFTW(self.buf, self.buf, axes=(0, 1), direction="FFTW_FORWARD",
                                    flags=(planner,), threads=threads)
            self._bwd = pyfftw.FFTW(self.buf, self.buf, axes=(0, 1), direction="FFTW_BACKWARD",
                                    flags=(planner,), threads=threads, normalise_idft=True)
        elif backend == "scipy":
            self.buf = np.empty(shape, dtype=np.complex128)
        else:
            raise ValueError(f"unknown FFT backend '{backend}' (auto, scipy, fftw)")

    def load(self, a: np.ndarray) -> np.ndarray:
        """Copy ``a`` into the working buffer (the planner may have overwritten it)."""
        self.buf[...] = a
        return self.buf

    def forward(self, a: np.ndarray) -> np.ndarray:
        if self.backend == "fftw":
            self._fwd()
            return self.buf
        return sfft.fft2(a, workers=self.workers, overwrite_x=True)

    def backward(self, a: np.ndarray) -> np.ndarray:
        if self.backend == "fftw":
            self._bwd()
            return self.buf
        return sfft.ifft2(a, workers=self.workers, overwrite_x=True)


def _grid(n: int, n0: int, d: float) -> np.ndarray:
    # x[0] = (-N/2 - n0 + 1/2) dx, as in ss_init_x
    return (np.arange(n) - n // 2 - n0 + 0.5) * d


def _absorber(x: np.ndarray, d: float, strength: float, dt: float) -> np.ndarray:
    n = x.size
    center = x[n // 2 - 1] + d / 2.0
    edge = x[n - 1] - center
    with np.errstate(over="ignore"):  # cosh overflows deep inside the box: factor -> 1
        return np.exp(-strength * 0.5 * dt / np.cosh((edge - np.abs(x - center)) / 2.0) ** 2)


class SplitOperatorTDSE2D:
    def __init__(self, nx: int, ny: int, dx: float, dy: float, potential: Potential2D,
                 absorber_strength: float = 30.0, nx0: int = 0, ny0: int = 0,
                 fft_workers: int | None = None, fft_backend: str = "auto"):
        self.nx, self.ny = int(nx), int(ny)
        self.dx, self.dy = float(dx), float(dy)
        self.potential = potential
        self.absorber_strength = absorber_strength
        self.fft_workers = fft_workers
        self.x = _grid(self.nx, nx0, self.dx)
        self.y = _grid(self.ny, ny0, self.dy)
        self.px = 2.0 * np.pi * np.fft.fftfreq(self.nx, d=self.dx)
        self.py = 2.0 * np.pi * np.fft.fftfreq(self.ny, d=self.dy)
        X, Y = np.meshgrid(self.x, self.y, indexing="ij")
        self.V = potential.value(X, Y)
        self.dVdx = potential.grad_x(X, Y)
        self._p2 = self.px[:, None] ** 2 + self.py[None, :] ** 2
        self._cache: dict = {}
        self._fft = _FFT2((self.nx, self.ny), fft_backend, fft_workers)

    @property
    def cell(self) -> float:
        return self.dx * self.dy

    # -- imaginary time -----------------------------------------------------
    def initial_guess(self, symmetry: int) -> np.ndarray:
        X, Y = np.meshgrid(self.x, self.y, indexing="ij")
        if symmetry == 0:
            g = np.exp(-(X**2 + Y**2))
        elif symmetry == 1:
            g = X * np.exp(-(X**2 + Y**2))
        else:
            g = np.exp(-((X + 1) ** 2 + (Y + 1) ** 2))
        return g.astype(np.complex128)

    def ground_state(self, num_states: int = 1, symmetry: int = 0, precision: float = 2e-11,
                     max_iterations: int = 1_000_000) -> tuple[np.ndarray, float]:
        """Imaginary-time relaxation (``initial_state2``).

        Returns the last of ``num_states`` states (each orthogonalised to the
        previous ones), normalised to 1, and its energy.
        """
        tau = 0.0625 * min(self.dx, self.dy)
        prec = 2.0 * precision * tau
        decay_v = np.exp(-self.V * tau)
        decay_t = np.exp(-self._p2 * tau)
        states: list[np.ndarray] = []
        energy = float("nan")
        for level in range(num_states):
            kmax00, kmax0, kmax = 2.0, 2.0, 1.0
            psi = self._fft.load(self.initial_guess(symmetry))
            it = 0
            while abs(kmax / kmax0 - 1.0) > prec or abs(kmax0 / kmax00 - 1.0) > prec:
                psi *= decay_v
                psi = self._fft.forward(psi)
                psi *= decay_t
                psi = self._fft.backward(psi)
                psi *= decay_v
                for s in states:
                    psi -= (np.vdot(s, psi) * self.cell) * s
                kmax00, kmax0 = kmax0, kmax
                kmax = 1.0 / math.sqrt(float(np.max(psi.real**2 + psi.imag**2)))
                psi *= kmax
                it += 1
                if it >= max_iterations:
                    log.warning("ground state %d not converged after %d iterations", level, it)
                    break
            psi = psi / math.sqrt(float(np.sum(np.abs(psi) ** 2)) * self.cell)  # copy out of the buffer
            energy = math.log(kmax) / (2.0 * tau)
            log.info("TDSE state %d: E = %.12g a.u. (%d iterations)", level, energy, it)
            states.append(psi)
        return states[-1], energy

    # -- real time ------------------------------------------------------------
    def _operators(self, dt: float):
        if dt not in self._cache:
            mask = np.minimum(_absorber(self.x, self.dx, self.absorber_strength, dt)[:, None],
                              _absorber(self.y, self.dy, self.absorber_strength, dt)[None, :])
            half_v = mask * np.exp(-0.5j * self.V * dt)
            self._cache = {dt: {
                "half_v": half_v,
                "full_v": half_v * half_v,
                "kinetic": np.exp(-0.5j * self._p2 * dt),
                "w_r": mask**2 * self.dVdx * self.cell,
                "w_s": mask**2 * self.cell,
            }}
        return self._cache[dt]

    def propagate(self, psi0: np.ndarray, A: np.ndarray, dt: float) -> tuple[np.ndarray, np.ndarray]:
        """Propagate ``psi0`` through the vector potential samples ``A``.

        Returns <dV/dx>(t_n) and the norm (t_n) after every step n (the
        ``R`` and ``S`` arrays of qmGas).
        """
        ops = self._operators(dt)
        nt = A.size
        # midpoint vector potential of each step: -(A[n-1] + A[n]) dt / 2, A[-1] = 0
        a_mid = -0.5 * dt * (A + np.concatenate(([0.0], A[:-1])))
        R = np.empty(nt)
        S = np.empty(nt)
        psi = self._fft.load(psi0)
        psi *= ops["half_v"]
        kin, full_v, w_r, w_s = ops["kinetic"], ops["full_v"], ops["w_r"], ops["w_s"]
        for n in range(nt):
            psi = self._fft.forward(psi)
            _apply_kinetic(psi, kin, np.exp(1j * self.px * a_mid[n]))
            psi = self._fft.backward(psi)
            R[n], S[n] = _observe_and_scale(psi, full_v, w_r, w_s)
        return R, S
