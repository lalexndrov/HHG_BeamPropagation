import numpy as np
import pytest

from hgg_sim.media import CallableMedium, LinearDispersion, MediumResponse, Plasma, Vacuum
from hgg_sim.spectral import time_derivative


def test_vacuum_and_plasma(small_time, units, rng):
    A, E = rng.normal(size=(2, 3, small_time.nt))
    assert np.all(Vacuum(small_time, units).response(A, E).dpdt == 0)
    assert np.allclose(Plasma(small_time, units, free_electrons=0.3).response(A, E).dpdt, -0.3 * A)


def test_oxygen_dispersion_matches_dispersion_h(units):
    """Oxygen_disp(w) * dE/dt per frequency band, reference frequency 0.057."""
    from hgg_sim.grid import TimeGrid
    tg = TimeGrid(omega=0.057, periods=8, points_per_period=32)
    med = LinearDispersion(tg, units, preset="oxygen")
    w = tg.angular_frequencies
    s = units.susceptibility_scale
    ref = np.where((0.5 * 0.057 < w) & (w < 1.5 * 0.057), (1.00003480**2 - 1) * s,
                   np.where((1.5 * 0.057 < w) & (w < 2.5 * 0.057), (1.00003513**2 - 1) * s, 0.0))
    assert np.array_equal(med._coef, ref)
    E = np.cos(tg.omega * tg.t)[None]
    assert np.allclose(med.response(E, E).dpdt, ref[tg.periods] * time_derivative(E, tg), atol=1e-14)


def test_dispersion_requires_bands(small_time, units):
    with pytest.raises(ValueError):
        LinearDispersion(small_time, units)


def surrogate(A, E, time, gain=1.0):
    return gain * A, {"twice": 2 * A}


def test_callable_medium_by_reference_and_object(small_time, units, rng):
    A, E = rng.normal(size=(2, 4, small_time.nt))
    m1 = CallableMedium(small_time, units, "test_media_simple:surrogate", options={"gain": 2.0})
    r = m1.response(A, E)
    assert np.allclose(r.dpdt, 2 * A) and np.allclose(r.diagnostics["twice"], 2 * A)
    m2 = CallableMedium(small_time, units, lambda A, E, t: -A)
    assert np.allclose(m2.response(A, E).dpdt, -A)
    bad = CallableMedium(small_time, units, lambda A, E, t: A[:1])
    with pytest.raises(ValueError):
        bad.response(A, E)


def test_medium_response_concatenate_and_reshape(rng):
    parts = [MediumResponse(rng.normal(size=(n, 5)), {"x": rng.normal(size=(n, 5))}) for n in (2, 0, 3)]
    full = MediumResponse.concatenate(parts)
    assert full.dpdt.shape == (5, 5) and full.diagnostics["x"].shape == (5, 5)
    r = full.reshape((5, 1, 5))
    assert r.dpdt.shape == (5, 1, 5) and r.diagnostics["x"].shape == (5, 1, 5)
