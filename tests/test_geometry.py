import numpy as np
import pytest

from hgg_sim.geometry import AxisymmetricGeometry, CartesianGeometry, PlanarGeometry


def test_axisymmetric_laplacian_of_gaussian():
    """trLaplacian_test.cpp: lap exp(-r^2) = 4 (r^2 - 1) exp(-r^2)."""
    g = AxisymmetricGeometry(256, 0.05)
    r = g.radius()
    lap = g.laplacian(np.exp(-r**2)[:, None])[:, 0]
    assert np.allclose(lap, 4 * (r**2 - 1) * np.exp(-r**2), atol=1e-8)


def test_axisymmetric_matches_literal_cpp_algorithm(rng):
    """Same mirrored-FFT construction as trLaplacian::reload, one time sample at a time."""
    nr, dr = 32, 0.7
    g = AxisymmetricGeometry(nr, dr)
    A = rng.normal(size=(nr, 5))
    N = 2 * nr
    dk = 2 * np.pi / (N * dr)
    ref = np.empty_like(A)
    for j in range(A.shape[1]):
        v = np.zeros(N, complex)
        for i in range(nr):
            v[nr + i] = A[i, j]
            v[nr - i - 1] = A[i, j]
        f = np.fft.fft(v)
        k = np.array([dk * i if i < N // 2 else dk * (i - N) for i in range(N)])
        d1 = np.fft.ifft(1j * k * f).real
        d2 = np.fft.ifft(-(k**2) * f).real
        ref[:, j] = [d1[nr + i] / (dr * i + dr / 2) + d2[nr + i] for i in range(nr)]
    assert np.allclose(g.laplacian(A), ref, atol=1e-12)


def test_cartesian_2d_laplacian_of_gaussian():
    g = CartesianGeometry((64, 48), (0.25, 0.3))
    x, y = g.coordinates()
    f = np.exp(-(x**2 + 2 * y**2))
    lap = g.laplacian(f[..., None])[..., 0]
    expected = (4 * x**2 - 2 + 16 * y**2 - 4) * f
    # exp(-2 y^2) is resolved to ~1e-6 at dy = 0.3 (spectral aliasing)
    assert np.allclose(lap, expected, atol=1e-5)


def test_cartesian_1d_laplacian_of_gaussian():
    g = CartesianGeometry((128,), 0.2)
    (x,) = g.coordinates()
    lap = g.laplacian(np.exp(-x**2)[:, None, None] * np.ones((1, 2, 3)))
    assert lap.shape == (128, 2, 3)
    assert np.allclose(lap[:, 1, 2], (4 * x**2 - 2) * np.exp(-x**2), atol=1e-9)


def test_radial_function_same_in_cartesian_and_axisymmetric():
    cart = CartesianGeometry((96, 96), 0.25)
    axi = AxisymmetricGeometry(96, 0.25)
    f = lambda r: np.exp(-(r / 3.0) ** 2)
    lap_c = cart.laplacian(f(cart.radius())[..., None])[..., 0]
    lap_a = axi.laplacian(f(axi.radius())[:, None])[:, 0]
    # compare along the x axis of the Cartesian grid (rows through the centre)
    x = cart.axes_coords[0]
    row = 0.5 * (lap_c[:, 47] + lap_c[:, 48])
    ycenter = 0.125
    assert np.allclose(np.interp(np.sqrt(x[48:] ** 2 + ycenter**2), axi.radius(), lap_a), row[48:],
                       atol=2e-3)


def test_weights_integrate_gaussian():
    w = 4.0
    axi = AxisymmetricGeometry(200, 0.2)
    cart = CartesianGeometry((120, 120), 0.3)
    # midpoint rule in r: O(dr^2) error; Cartesian sum of a Gaussian: spectrally accurate
    assert axi.integrate(np.exp(-(axi.radius() / w) ** 2)) == pytest.approx(np.pi * w**2, rel=1e-3)
    assert cart.integrate(np.exp(-(cart.radius() / w) ** 2)) == pytest.approx(np.pi * w**2, rel=1e-7)  # box edge at 4.5 w
    assert PlanarGeometry().integrate(np.ones(1)) == 1.0


def test_planar():
    g = PlanarGeometry()
    assert g.shape == (1,) and g.n_points == 1
    assert np.all(g.laplacian(np.ones((1, 10))) == 0)


@pytest.mark.parametrize("args", [((4, 4, 4), 1.0), ((4, 4), (1.0,))])
def test_cartesian_validation(args):
    with pytest.raises(ValueError):
        CartesianGeometry(*args)
