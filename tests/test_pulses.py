import math

import numpy as np
import pytest

from hgg_sim.geometry import AxisymmetricGeometry, CartesianGeometry, PlanarGeometry
from hgg_sim.grid import TimeGrid
from hgg_sim.pulses import (FocusedGaussianPulse, GaussianTwoColorPulse, TrapezoidalPulse,
                            transverse_gaussian)

C, TATOM = 3e10, 2.42e-17


def test_trapezoidal_matches_cpp_loops(units):
    tg = TimeGrid(omega=0.0212, periods=20, points_per_period=50)
    E = TrapezoidalPulse(tg, PlanarGeometry(), units).field()[0]
    Np, Emax = tg.points_per_period, math.sqrt(7e14 / 3.5e16)
    lam = 2 * math.pi * C * TATOM / tg.omega
    ref = np.zeros(tg.nt)
    for j in range(tg.nt):
        r = C * j * tg.dt * TATOM
        if j < 4 * Np:
            ref[j] = Emax * math.sin(math.pi / 8 * j / Np) ** 2 * math.sin(2 * math.pi / lam * r)
        elif j < 14 * Np:
            ref[j] = Emax * math.sin(2 * math.pi / lam * r)
        elif j < 18 * Np:
            ref[j] = Emax * math.sin(math.pi / 8 * (18 * Np - j) / Np) ** 2 * math.sin(2 * math.pi / lam * r)
    assert np.allclose(E, ref, atol=1e-12)


def test_trapezoidal_needs_enough_periods(units):
    with pytest.raises(ValueError):
        TrapezoidalPulse(TimeGrid(0.057, 10, 16), PlanarGeometry(), units)


def test_gaussian_two_color_matches_cpp_1d(units):
    tg = TimeGrid(omega=0.057, periods=24, points_per_period=40)
    p = GaussianTwoColorPulse(tg, PlanarGeometry(), units, duration_periods=16, sh_phase=0.3)
    E = p.field()[0]
    Np, nFP = tg.points_per_period, 16
    lam = 2 * math.pi * C * TATOM / tg.omega
    T = nFP * Np * tg.dt
    alfa = math.sqrt(math.log(4))
    Emax = math.sqrt(2e13 / 3.5e16)
    ref = np.empty(tg.nt)
    for j in range(tg.nt):
        t = (j - Np * (nFP / 2 + 1)) * tg.dt * TATOM
        r = C * t
        at = 4 * alfa * (t / TATOM) / T
        ref[j] = Emax * math.exp(-at * at) * (math.cos(2 * math.pi / lam * r)
                                              + math.cos(2 * math.pi * 2 / lam * r + 0.3))
    assert np.allclose(E, ref, atol=1e-12)


def test_focused_gaussian_matches_cpp_2d(units):
    tg = TimeGrid(omega=0.057, periods=24, points_per_period=40)
    geom = AxisymmetricGeometry(16, 300.0)
    p = FocusedGaussianPulse(tg, geom, units, duration_periods=16)
    E = p.field()
    # literal port of gaussPulse::fieldInitilization (2D branch)
    Np, nFP = tg.points_per_period, 16
    lam = 2 * math.pi * C * TATOM / tg.omega
    Rin, F, Dist, I_lens = 0.35, 30.0, 0.3, 2e13
    a = math.pi * Rin**2 / (lam * F)
    R0 = Rin / math.sqrt(1 + a * a)
    a = lam * Dist / (math.pi * R0 * R0)
    R = R0 * math.sqrt(1 + a * a)
    Curv = Dist * (1 + 1 / (a * a))
    Emax = math.sqrt(I_lens * (Rin / R) ** 2 / 3.5e16)
    T = nFP * Np * tg.dt
    alfa = math.sqrt(math.log(4))
    assert p.beam_radius_cm == pytest.approx(R) and p.curvature_cm == pytest.approx(Curv)
    for i in range(geom.nr):
        r_tr = units.r_to_cm(i * geom.dr + geom.dr / 2)
        gamma = math.asin(r_tr / Curv) if Curv >= r_tr else math.inf
        alfar = Curv / R * gamma
        for j in range(0, tg.nt, 7):
            t = (j - Np * (nFP / 2 + 3)) * tg.dt * TATOM
            z = C * t + Curv
            r = math.sqrt(z * z + r_tr * r_tr) - Curv
            at = 4 * alfa * (r / C / TATOM) / T
            ref = Emax * math.exp(-alfar**2) * math.exp(-at**2) * (
                math.cos(2 * math.pi / lam * r)
                + 0.1 * math.exp(-alfar**2) * math.exp(-at**2) * math.cos(2 * math.pi * 2 / lam * r))
            assert E[i, j] == pytest.approx(ref, abs=1e-12)


def test_focused_gaussian_is_radial_in_cartesian(units):
    tg = TimeGrid(omega=0.057, periods=24, points_per_period=16)
    cart = CartesianGeometry((8, 8), 400.0)
    E = FocusedGaussianPulse(tg, cart, units, duration_periods=16).field()
    assert E.shape == (8, 8, tg.nt)
    assert np.allclose(E, E.transpose(1, 0, 2))      # symmetric under x <-> y
    assert np.allclose(E, E[::-1, :, :])              # and x -> -x


def test_elliptic_transverse_profile(units):
    cart = CartesianGeometry((32, 32), 50.0)
    prof = transverse_gaussian(cart, units, [0.02, 0.01])
    x, y = (units.r_to_cm(c) for c in cart.coordinates())
    assert np.allclose(prof, np.exp(-(x / 0.02) ** 2 - (y / 0.01) ** 2))
    with pytest.raises(ValueError):
        transverse_gaussian(cart, units, 0.01, center_cm=[0.0])
