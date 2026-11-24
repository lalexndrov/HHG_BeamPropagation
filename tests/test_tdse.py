"""2D TDSE: exactly solvable checks and comparison with Split_step.h."""
import math

import numpy as np
import pytest
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline

from hgg_sim.grid import TimeGrid
from hgg_sim.media.tdse import Coulomb2D, Harmonic2D, SplitOperatorTDSE2D, TDSEMedium
from hgg_sim.spectral import SpectralIntegrator


def test_harmonic_ground_and_excited_state():
    s = SplitOperatorTDSE2D(64, 64, 0.4, 0.4, Harmonic2D())
    psi, e0 = s.ground_state()
    assert e0 == pytest.approx(1.0, abs=2e-4)
    assert np.sum(np.abs(psi) ** 2) * s.cell == pytest.approx(1.0)
    _, e1 = s.ground_state(num_states=1, symmetry=1)  # odd guess relaxes to the (1, 0) state
    assert e1 == pytest.approx(2.0, abs=1e-3)
    # even guess orthogonalised to the ground state: lowest even-even excited state (2,0)/(0,2)
    _, e2 = s.ground_state(num_states=2, symmetry=0)
    assert e2 == pytest.approx(3.0, abs=1e-3)


def test_coulomb_grid_is_cell_centred():
    s = SplitOperatorTDSE2D(32, 16, 0.3, 0.3, Coulomb2D())
    assert s.x[0] == pytest.approx((-16 + 0.5) * 0.3) and s.y[-1] == pytest.approx((8 - 0.5) * 0.3)
    assert np.all(np.isfinite(s.V))


@pytest.fixture(scope="module")
def ehrenfest_run():
    tg = TimeGrid(omega=0.3, periods=6, points_per_period=200)
    E = 0.01 * np.sin(np.pi * tg.t / tg.t[-1]) ** 2 * np.sin(tg.omega * tg.t)
    A = SpectralIntegrator(tg).vector_potential(E)
    med = TDSEMedium(tg, None, nx=64, ny=64, dx=0.4, potential={"type": "harmonic"},
                     absorber_strength=0.0)
    dpdt, diag = med.point_response(A, E)
    return tg, A, dpdt, diag


def test_ehrenfest_harmonic_oscillator(ehrenfest_run):
    """For V = r^2/2: <dV/dx> = <x> with x'' = -x - E(t), and dP/dt = -(<p> + A) = -x'."""
    tg, A, dpdt, diag = ehrenfest_run
    t = tg.t
    field = CubicSpline(t, -np.gradient(A, tg.dt))  # the field the electron actually sees
    sol = solve_ivp(lambda tt, y: [y[1], -y[0] - field(tt)], (0, t[-1]), [0.0, A[0]], t_eval=t,
                    rtol=1e-10, atol=1e-13)
    x, v = sol.y
    R = diag["dipole_acceleration"]
    assert np.max(np.abs(R - x)) < 3e-3 * np.max(np.abs(x))
    assert np.max(np.abs(dpdt + v)) < 1e-2 * np.max(np.abs(v))
    assert np.allclose(diag["norm"], 1.0, atol=1e-10)  # unitary without absorber


def test_field_free_ground_state_is_stationary():
    tg = TimeGrid(omega=0.3, periods=1, points_per_period=100)
    med = TDSEMedium(tg, None, nx=48, ny=48, dx=0.4, potential={"type": "harmonic"}, absorber_strength=0.0)
    dpdt, diag = med.point_response(np.zeros(tg.nt), np.zeros(tg.nt))
    assert np.max(np.abs(diag["dipole_acceleration"])) < 1e-12
    assert np.max(np.abs(dpdt)) < 1e-10
    assert np.allclose(diag["norm"], 1.0, atol=1e-12)


def cpp_split_step2(psi, x, y, dx, dy, A, dt, potential, grad_x, strength=30.0):
    """Literal Split_step.h algorithm: y sweep on rows, x sweep on columns, unnormalised FFTs."""
    Nx, Ny = psi.shape
    psi = psi.copy()
    dt2 = 0.5 * dt
    Ax = np.empty_like(A)
    m = 0.0
    for n in range(len(A)):
        cur = A[n]
        Ax[n] = -(m + cur) * dt2
        m = cur
    norm = math.sqrt(Nx * Ny)
    px = 2 * math.pi * np.fft.fftfreq(Nx, dx)
    py = 2 * math.pi * np.fft.fftfreq(Ny, dy)

    def g(c):
        n = c.size
        return np.exp(-strength * dt2 / np.cosh(
            (c[n - 1] - c[n // 2 - 1] - (c[1] - c[0]) / 2 - np.abs(c - c[n // 2 - 1] - (c[1] - c[0]) / 2)) / 2) ** 2) / norm

    gx, gy = g(x), g(y)
    Hpy = np.exp(1j * (-py * py * dt2))
    R, S = np.zeros(len(A)), np.zeros(len(A))
    for nt in range(len(A)):
        for ni in range(Nx):
            Ps = psi[ni].copy()
            mm = np.minimum(gx[ni], gy)
            U = -potential(x[ni], y) * dt2
            Ps *= mm * np.exp(1j * U)
            Ps = np.fft.fft(Ps) * Hpy
            psi[ni] = np.fft.ifft(Ps) * Ny  # FFTW backward is unnormalised
        for ni in range(Ny):
            Ps = np.fft.fft(psi[:, ni])
            Ps *= np.exp(1j * (-px * px * dt2 + px * Ax[nt]))
            Ps = np.fft.ifft(Ps) * Nx
            mm = np.minimum(gx, gy[ni])
            U = -potential(x, y[ni]) * dt2
            Ps *= mm * np.exp(1j * U)
            psi[:, ni] = Ps
            d = np.abs(Ps) ** 2
            R[nt] += np.sum(d * grad_x(x, y[ni]))
            S[nt] += np.sum(d)
    return R * dx * dy, S * dx * dy


def test_propagation_matches_split_step_h(rng):
    nx, ny, dx = 32, 16, 0.5
    pot = Coulomb2D(softening=0.3)
    s = SplitOperatorTDSE2D(nx, ny, dx, dx, pot, absorber_strength=30.0)
    psi0, _ = s.ground_state(precision=1e-8)
    dt = 0.05
    A = 0.3 * np.sin(np.arange(40) * dt * 2.0)
    R, S = s.propagate(psi0, A, dt)
    R_ref, S_ref = cpp_split_step2(psi0, s.x, s.y, dx, dx, A, dt, pot.value, pot.grad_x)
    assert np.allclose(S, S_ref, rtol=1e-11)
    assert np.allclose(R, R_ref, rtol=1e-9, atol=1e-12)


def test_ground_state_cache(tmp_path):
    tg = TimeGrid(omega=0.3, periods=1, points_per_period=10)
    kw = dict(nx=32, ny=32, dx=0.5, potential={"type": "harmonic"}, ground_state_cache=str(tmp_path))
    m1 = TDSEMedium(tg, None, **kw)
    m1.prepare()
    files = list(tmp_path.glob("tdse2d_ground_*.npz"))
    assert len(files) == 1
    m2 = TDSEMedium(tg, None, **kw)
    m2.prepare()
    assert np.array_equal(m1.psi0, m2.psi0) and m1.ground_energy == m2.ground_energy
    m3 = TDSEMedium(tg, None, **{**kw, "dx": 0.45})
    assert m3._cache_key() != m1._cache_key()


def test_medium_pickles_without_solver_arrays():
    import pickle
    tg = TimeGrid(omega=0.3, periods=1, points_per_period=10)
    m = TDSEMedium(tg, None, nx=32, ny=32, dx=0.5, potential={"type": "harmonic"})
    m.prepare()
    m2 = pickle.loads(pickle.dumps(m))
    assert np.array_equal(m2.psi0, m.psi0) and np.array_equal(m2.solver.V, m.solver.V)


def test_fft_backends_agree():
    pytest.importorskip("pyfftw")
    pot = Coulomb2D(softening=0.3)
    sp = SplitOperatorTDSE2D(32, 16, 0.5, 0.5, pot, fft_backend="scipy")
    sf = SplitOperatorTDSE2D(32, 16, 0.5, 0.5, pot, fft_backend="fftw")
    psi_s, e_s = sp.ground_state(precision=1e-8)
    psi_f, e_f = sf.ground_state(precision=1e-8)
    assert e_f == pytest.approx(e_s, rel=1e-10)
    A = 0.3 * np.sin(np.arange(30) * 0.1)
    Rs, Ss = sp.propagate(psi_s, A, 0.05)
    Rf, Sf = sf.propagate(psi_s, A, 0.05)
    assert np.allclose(Rf, Rs, rtol=1e-11, atol=1e-14) and np.allclose(Sf, Ss, rtol=1e-12)
    with pytest.raises(ValueError):
        SplitOperatorTDSE2D(8, 8, 0.5, 0.5, pot, fft_backend="cufft")
