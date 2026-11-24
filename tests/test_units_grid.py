import math

import numpy as np
import pytest

from hgg_sim.grid import TimeGrid
from hgg_sim.units import Units


def test_scales_match_cpp_definitions():
    u = Units()
    w_p = math.sqrt(4 * math.pi * 2.68e19 / 9.109e-28) * 4.803e-10
    assert u.omega_plasma == pytest.approx(w_p, rel=1e-15)
    assert u.distance_scale == pytest.approx(3e10 / (w_p**2 * 2.42e-17), rel=1e-15)
    assert u.transverse_scale == pytest.approx(3e10 / w_p, rel=1e-15)
    assert u.susceptibility_scale == pytest.approx(1 / (w_p * 2.42e-17) ** 2, rel=1e-15)


def test_conversions_roundtrip():
    u = Units()
    assert u.z_from_cm(u.z_to_cm(3.7)) == pytest.approx(3.7)
    assert u.r_from_cm(u.r_to_cm(1.6)) == pytest.approx(1.6)
    assert u.field_from_intensity(3.5e16) == pytest.approx(1.0)
    # 0.057 a.u. is the Ti:Sa line, ~800 nm
    assert u.wavelength_cm(0.057) == pytest.approx(8.0e-5, rel=0.01)


def test_time_grid():
    tg = TimeGrid(omega=0.0212, periods=20, points_per_period=16000)
    assert tg.nt == 320000
    assert tg.dt == pytest.approx(2 * math.pi / (0.0212 * 16000))
    assert tg.t[-1] == pytest.approx((tg.nt - 1) * tg.dt)
    w = tg.angular_frequencies
    assert w[tg.periods] == pytest.approx(tg.omega)  # carrier falls on bin `periods`
    assert np.allclose(tg.harmonic_order()[: 3 * tg.periods + 1: tg.periods], [0, 1, 2, 3])


@pytest.mark.parametrize("kwargs", [dict(omega=0, periods=1, points_per_period=8),
                                    dict(omega=1, periods=0, points_per_period=8),
                                    dict(omega=1, periods=1, points_per_period=1)])
def test_time_grid_validation(kwargs):
    with pytest.raises(ValueError):
        TimeGrid(**kwargs)
