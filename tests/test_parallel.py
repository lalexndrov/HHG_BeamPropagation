import numpy as np
import pytest

from hgg_sim.grid import TimeGrid
from hgg_sim.media import LewensteinMedium
from hgg_sim.parallel import ProcessExecutor, SerialExecutor, make_executor


@pytest.fixture(scope="module")
def batch():
    tg = TimeGrid(omega=0.057, periods=4, points_per_period=40)
    env = np.sin(np.pi * tg.t / (tg.nt * tg.dt)) ** 2
    amps = np.linspace(0.03, 0.09, 5)[:, None]
    E = amps * env * np.sin(tg.omega * tg.t)
    A = -np.cumsum(E, axis=1) * tg.dt
    return tg, A, E


def test_process_pool_matches_serial(batch):
    tg, A, E = batch
    medium = LewensteinMedium(tg, None)
    ref = SerialExecutor(medium).response(A, E)
    with ProcessExecutor(medium, workers=2) as ex:
        r = ex.response(A, E)
        r2 = ex.response(A[:1], E[:1])  # fewer points than workers
    assert np.array_equal(r.dpdt, ref.dpdt)
    assert np.array_equal(r.diagnostics["ionization"], ref.diagnostics["ionization"])
    assert np.array_equal(r2.dpdt, ref.dpdt[:1])


def test_mpi_executor_single_rank(batch):
    pytest.importorskip("mpi4py")
    tg, A, E = batch
    medium = LewensteinMedium(tg, None)
    ex = make_executor("mpi", medium)
    assert ex.is_root and ex.size >= 1
    r = ex.response(A, E)
    ex.close()
    assert np.array_equal(r.dpdt, medium.response(A, E).dpdt)


def test_unknown_executor(batch):
    with pytest.raises(ValueError):
        make_executor("gpu", LewensteinMedium(batch[0], None))


def test_process_pool_with_tdse_medium():
    from hgg_sim.media import TDSEMedium
    tg = TimeGrid(omega=0.3, periods=1, points_per_period=40)
    medium = TDSEMedium(tg, None, nx=32, ny=32, dx=0.5, potential={"type": "harmonic"})
    A = 0.05 * np.sin(tg.omega * tg.t)[None] * np.array([[1.0], [0.5], [0.0]])
    ref = SerialExecutor(medium).response(A, A)
    with ProcessExecutor(medium, workers=2) as ex:
        r = ex.response(A, A)
    assert np.allclose(r.dpdt, ref.dpdt, rtol=1e-12, atol=1e-15)
    assert np.allclose(r.diagnostics["norm"], ref.diagnostics["norm"], rtol=1e-12)
