"""The numba SFA kernel against a literal port of Levinshtein.cpp."""
import math

import numpy as np
import pytest

from hgg_sim.grid import TimeGrid
from hgg_sim.media.lewenstein import (LewensteinMedium, ground_state_amplitude, lewenstein_dipole,
                                      symmetric_ramp)
from hgg_sim.spectral import highpass


def cpp_lewenstein(Al, E, dt, Ntl, Ip=0.5, z=1, cl2=2.0):
    """Line-by-line translation of lewenstein() / lewenstein_thread()."""
    NTl = len(Al)
    C1 = 4096 * math.sqrt(Ip**5 / (math.pi * dt))
    phi, Ip2 = 0.25 * math.pi, 2.0 * Ip
    kappa = math.sqrt(Ip2)
    tau, A2, g = np.zeros(NTl), np.zeros(NTl), np.zeros(NTl)
    g[0] = 1
    for nt in range(1, NTl):
        A2[nt] = Al[nt] * Al[nt] * 0.25
        tau[nt] = math.sqrt(nt)
        g[nt] = g[nt - 1] * math.exp(
            -0.5 * cl2 * (2 * Ip2 / (abs(E[nt - 1]) + 1e-9)) ** (2 * z / kappa - 1)
            * math.exp(-6 * z * z * abs(E[nt - 1]) / (Ip * kappa * Ip2) - 2 * Ip2 * kappa / (3 * abs(E[nt - 1]) + 1e-9))
            * dt)
    P = np.zeros(NTl)
    for ni in range(1, NTl):
        P_ = S2 = 0.0
        m = min(ni, Ntl)
        for k in range(1, m + 1):
            P_ += (Al[ni - k + 1] + Al[ni - k]) * 0.5
            S2 += A2[ni - k + 1] + A2[ni - k]
            px = P_ / k
            sd = S2 + (Ip - 0.5 * px * px) * k
            px1, px2 = px - Al[ni], px - Al[ni - k]
            temp = (px1 * px1 + Ip2) * (px2 * px2 + Ip2) * tau[k]
            temp = px2 / (temp * temp * temp) * E[ni - k] * math.cos(sd * dt + 0 * dt + phi) * g[ni] * g[ni - k]
            P[ni] += px1 * temp
        P[ni] *= C1
    return P, g


@pytest.fixture
def driven():
    tg = TimeGrid(omega=0.057, periods=6, points_per_period=60)
    env = np.sin(np.pi * tg.t / (tg.nt * tg.dt)) ** 2
    E = 0.08 * env * np.sin(tg.omega * tg.t)
    A = -np.cumsum(E) * tg.dt
    return tg, A, E


def test_ionization_factor_matches_cpp(driven):
    tg, A, E = driven
    g = ground_state_amplitude(E, tg.dt)
    _, g_ref = cpp_lewenstein(A, E, tg.dt, 1)
    assert np.allclose(g, g_ref, rtol=1e-13)
    assert g[0] == 1.0 and np.all(np.diff(g) <= 0) and g[-1] < 1.0


@pytest.mark.parametrize("window", [1, 17, 60])
def test_dipole_kernel_matches_cpp(driven, window):
    tg, A, E = driven
    P_ref, g = cpp_lewenstein(A, E, tg.dt, window)
    P = lewenstein_dipole(A, E, g, tg.dt, window=window)
    assert np.allclose(P, P_ref, rtol=1e-11, atol=1e-14 * np.abs(P_ref).max())


def test_point_response_pipeline(driven, units):
    """Full levGas::reloaddP chain on one point (with the intended sin^2 edge ramp)."""
    tg, A, E = driven
    med = LewensteinMedium(tg, units)
    dpdt, diag = med.point_response(A, E)
    P_ref, g = cpp_lewenstein(A, E, tg.dt, tg.points_per_period)
    ramp = symmetric_ramp(tg.nt, tg.points_per_period)
    P_ref = P_ref * ramp
    w = tg.angular_frequencies
    J = np.fft.irfft(np.fft.rfft(P_ref) * 1j * w * highpass(w, 15 * tg.omega), n=tg.nt)
    plasma = np.fft.irfft(np.fft.rfft((2 - g * g) * A) * (1 - highpass(w, 4 * tg.omega)), n=tg.nt)
    assert np.allclose(diag["dipole"], P_ref, atol=1e-12 * np.abs(P_ref).max())
    assert np.allclose(diag["ionization"], 1 - g * g, atol=1e-13)
    assert np.allclose(dpdt, (J - plasma) * ramp, atol=1e-10 * np.abs(dpdt).max())


def test_symmetric_ramp_matches_cpp():
    n, npp = 50, 8
    ref = np.ones(n)
    dph = 0.5 * math.pi / npp
    for i in range(npp):
        ref[i] *= math.sin(dph * i) ** 2
        ref[n - 1 - i] *= math.sin(dph * i) ** 2
    assert np.allclose(symmetric_ramp(n, npp), ref, atol=1e-15)


def test_batched_response_equals_pointwise(driven, units):
    tg, A, E = driven
    med = LewensteinMedium(tg, units)
    AA, EE = np.stack([A, 0.5 * A]), np.stack([E, 0.5 * E])
    r = med.response(AA, EE)
    d1, _ = med.point_response(0.5 * A, 0.5 * E)
    assert np.allclose(r.dpdt[1], d1)
    assert set(r.diagnostics) == {"dipole", "ionization"}
