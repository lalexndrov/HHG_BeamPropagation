import numpy as np
import pytest

from hgg_sim.grid import TimeGrid
from hgg_sim.spectral import (SpectralIntegrator, edge_window, highpass, integration_kernel,
                              spectral_filter, time_derivative)


def cpp_mask(w, w0):
    """mask() of fIntegral.cpp, valid where it does not overflow."""
    return w**15 / (w**16 + (w0 / 4.0) ** 16)


def test_integration_kernel_matches_cpp_formula():
    w0 = 0.057
    w = np.linspace(1e-3, 2.0, 500)
    assert np.allclose(integration_kernel(w, w0), cpp_mask(w, w0), rtol=1e-12)
    assert integration_kernel(np.array([0.0]), w0)[0] == 0.0
    # no overflow warnings / infs far below the cutoff or at large frequencies
    k = integration_kernel(np.array([1e-30, 1e6]), w0)
    assert np.all(np.isfinite(k))


def test_highpass():
    w = np.array([0.0, 0.5, 1.0, 2.0, 100.0])
    hp = highpass(w, 1.0)
    assert hp[0] == 0.0 and hp[2] == pytest.approx(0.5) and hp[-1] == pytest.approx(1.0)
    assert hp[1] < 1e-4 and hp[3] > 1 - 1e-4


def test_edge_window_matches_cpp_loops():
    n, ramp = 200, 16
    ref = np.ones(n)
    for i in range(ramp):
        ref[i] = np.sin(np.pi * i / (ramp * 2.0)) ** 2
    for i in range(n - ramp, n):
        ref[i] = np.sin(np.pi * (i - n) / (ramp * 2.0)) ** 2
    assert np.allclose(edge_window(n, ramp), ref, rtol=0, atol=1e-15)


def test_vector_potential_of_sine_is_cosine_over_omega():
    """fIntegral_test.cpp: E = sin(w t) -> A w = cos(w t).

    Done on a flat-top pulse: for a sine filling the whole window (as in the
    C++ test, which only printed the values) the edge window adds a slowly
    varying offset of ~0.1/w."""
    tg = TimeGrid(omega=0.057, periods=16, points_per_period=100)
    pp = tg.points_per_period
    f = np.ones(tg.nt)
    ramp = np.sin(0.5 * np.pi * np.arange(3 * pp) / (3 * pp)) ** 2
    f[:3 * pp], f[-3 * pp:] = ramp, ramp[::-1]
    E = f * np.sin(tg.omega * tg.t)
    A = SpectralIntegrator(tg).vector_potential(E)
    flat = slice(4 * pp, tg.nt - 4 * pp)
    assert np.allclose(A[flat] * tg.omega, np.cos(tg.omega * tg.t[flat]), atol=5e-3)


def test_vector_potential_is_antiderivative(small_time):
    tg = small_time
    env = np.sin(np.pi * tg.t / (tg.nt * tg.dt)) ** 4
    E = env * np.cos(tg.omega * tg.t) + 0.3 * env * np.sin(3 * tg.omega * tg.t)
    A = SpectralIntegrator(tg).vector_potential(E)
    inner = slice(tg.points_per_period, -tg.points_per_period)  # outside the edge windows
    assert np.allclose(-time_derivative(A, tg)[inner], E[inner], atol=1e-4 * np.abs(E).max())


def test_vector_potential_vectorised_over_leading_axes(small_time, rng):
    tg = small_time
    E = rng.normal(size=(3, 2, tg.nt))
    integ = SpectralIntegrator(tg)
    A = integ.vector_potential(E)
    for idx in np.ndindex(3, 2):
        assert np.allclose(A[idx], integ.vector_potential(E[idx]))


def test_spectral_filter_and_derivative(small_time):
    tg = small_time
    x = np.cos(tg.omega * tg.t) + np.cos(9 * tg.omega * tg.t)
    low = spectral_filter(x, tg, 1.0 - highpass(tg.angular_frequencies, 3 * tg.omega))
    # order-16 filter: leakage (1/3)^16 ~ 2e-8 of the 9th harmonic
    assert np.allclose(low, np.cos(tg.omega * tg.t), atol=1e-7)
    d = time_derivative(np.sin(tg.omega * tg.t), tg)
    assert np.allclose(d, tg.omega * np.cos(tg.omega * tg.t), atol=1e-12)
