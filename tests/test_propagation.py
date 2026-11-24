"""Physics validation of the propagation equation."""
import numpy as np
import pytest

from hgg_sim.geometry import AxisymmetricGeometry, CartesianGeometry, PlanarGeometry
from hgg_sim.grid import TimeGrid
from hgg_sim.media import LinearDispersion, Plasma
from hgg_sim.propagation import (AdamsMoulton2, DensityProfile, EulerPredictorCorrector,
                                 IntegratingFactorAM2, IntegratingFactorEuler, LinearPropagator,
                                 PropagationRHS)
from hgg_sim.spectral import SpectralIntegrator, integration_kernel

TG = TimeGrid(omega=0.057, periods=12, points_per_period=32)
W0 = 10.0                         # beam waist (dimensionless transverse units)
ZR = TG.omega * W0**2 / 2         # Rayleigh length of the carrier: k -> omega in these units


def pulse(geom):
    env = np.sin(np.pi * TG.t / (TG.nt * TG.dt)) ** 4
    return np.exp(-(geom.radius() / W0) ** 2)[..., None] * env * np.cos(TG.omega * TG.t)


def carrier_amplitude(E):
    return np.abs(np.fft.rfft(E.reshape(-1, TG.nt), axis=1)[:, TG.periods])


def march(geom, dz, length, medium=None, integrating_factor=False, substeps=10, density=None):
    integ = SpectralIntegrator(TG)
    rhs = PropagationRHS(geom, integ, medium, density=density, diffraction=not integrating_factor)
    if integrating_factor:
        prop = LinearPropagator(geom, integ)
        main, boot = IntegratingFactorAM2(dz, prop), IntegratingFactorEuler(dz / substeps, prop)
    else:
        main, boot = AdamsMoulton2(dz), EulerPredictorCorrector(dz / substeps)
    E = pulse(geom)
    main.set_history(rhs(E, 0.0).dEdz)
    for i in range(substeps):
        E, _ = boot.step(rhs, E, i * dz / substeps)
    for k in range(1, int(round(length / dz))):
        E, _ = main.step(rhs, E, k * dz)
    return E, rhs


@pytest.mark.parametrize("geom,expected", [
    (AxisymmetricGeometry(64, 1.6), 2**-0.5),     # round beam: on-axis amplitude ~ w0/w(z)
    (CartesianGeometry((64,), 1.6), 2**-0.25),    # slab beam: ~ sqrt(w0/w(z))
])
def test_gaussian_beam_diffraction(geom, expected):
    E, _ = march(geom, 0.01, ZR)
    ratio = carrier_amplitude(E).max() / carrier_amplitude(pulse(geom)).max()
    assert ratio == pytest.approx(expected, rel=6e-3)


@pytest.mark.parametrize("geom", [AxisymmetricGeometry(64, 1.6), CartesianGeometry((64,), 1.6),
                                  CartesianGeometry((24, 24), 3.2)])
def test_integrating_factor_vacuum_is_exact_in_one_step(geom):
    """One step of length z_R reproduces the converged fine-step result."""
    E_if, rhs = march(geom, ZR, ZR, integrating_factor=True, substeps=1)
    assert rhs.n_calls == 3  # history + 2 bootstrap evaluations, all trivial in vacuum
    E_ref, _ = march(geom, 0.01, ZR)
    assert np.abs(E_if - E_ref).max() < 2e-3 * np.abs(E_ref).max()


def test_vacuum_energy_conservation():
    geom = CartesianGeometry((64,), 1.6)
    E0 = pulse(geom)
    energy = lambda E: geom.integrate(np.sum(E**2, axis=-1))
    E, _ = march(geom, 0.01, ZR)
    assert energy(E) == pytest.approx(energy(E0), rel=1e-5)
    E, _ = march(geom, ZR / 3, ZR, integrating_factor=True, substeps=1)
    assert energy(E) == pytest.approx(energy(E0), rel=1e-12)  # pure phases


@pytest.mark.parametrize("integrating_factor", [False, True])
def test_plasma_phase_shift(integrating_factor, units):
    """Uniform plasma: E^(w, z) = E^(w, 0) exp(i rho K(w) z / 2) with K ~ 1/w."""
    geom, rho, length = PlanarGeometry(), 0.3, 2.0
    E, _ = march(geom, 0.01, length, Plasma(TG, units, free_electrons=rho), integrating_factor)
    s0 = np.fft.rfft(pulse(geom)[0])[TG.periods]
    s1 = np.fft.rfft(E[0])[TG.periods]
    K = integration_kernel(np.array([TG.omega]), TG.omega)[0]
    # |s1/s0| = 0.9993: small loss from the sin^2 edge windows of the time integral
    assert s1 / s0 == pytest.approx(np.exp(0.5j * rho * K * length), abs=1e-3)


def test_linear_dispersion_phase(units):
    geom, length = PlanarGeometry(), 3.0
    med = LinearDispersion(TG, units, bands=[{"low": 0.5, "high": 1.5, "n": 1.0003}])
    E, _ = march(geom, 0.01, length, med)
    coef = (1.0003**2 - 1) * units.susceptibility_scale
    s0 = np.fft.rfft(pulse(geom)[0])[TG.periods]
    s1 = np.fft.rfft(E[0])[TG.periods]
    assert s1 / s0 == pytest.approx(np.exp(-0.5j * coef * TG.omega * length), abs=1e-3)


def test_density_profile_scales_medium(units):
    geom = PlanarGeometry()
    med = Plasma(TG, units, free_electrons=1.0)
    profile = DensityProfile(z=[0.0, 10.0], density=[0.0, 0.0])
    E, _ = march(geom, 0.05, 1.0, med, density=profile)
    assert np.allclose(E, pulse(geom))  # zero density: no change in a plane wave
    assert DensityProfile(z=[0, 1], density=[0, 2])(0.25) == pytest.approx(0.5)
    with pytest.raises(ValueError):
        DensityProfile(z=[1, 0], density=[0, 1])


@pytest.mark.parametrize("geom", [AxisymmetricGeometry(48, 1.6), CartesianGeometry((24, 24), 3.2)])
def test_integrating_factor_agrees_with_cpp_scheme_in_plasma(geom, units):
    med = Plasma(TG, units, free_electrons=0.2)
    E_ref, rhs_ref = march(geom, 0.004, 1.0, med)
    E_if, rhs_if = march(geom, 0.05, 1.0, med, integrating_factor=True)
    assert np.abs(E_if - E_ref).max() < 3e-3 * np.abs(E_ref).max()
    assert rhs_if.n_calls < rhs_ref.n_calls / 5


def test_dense_eigenbasis_reproduces_laplacian(rng):
    geom = AxisymmetricGeometry(20, 0.8)
    basis = geom.laplacian_eigenbasis()
    A = rng.normal(size=(20, 7))
    lap = basis.inverse(basis.eigenvalues[:, None] * basis.forward(A)).real
    assert np.allclose(lap, geom.laplacian(A), atol=1e-10)
    assert np.all(basis.eigenvalues <= 1e-12)
