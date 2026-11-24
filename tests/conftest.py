import numpy as np
import pytest

from hgg_sim.grid import TimeGrid
from hgg_sim.units import Units


@pytest.fixture
def units():
    return Units()


@pytest.fixture
def small_time():
    """12 periods of 0.057 a.u. (Ti:Sa) with 32 points per period."""
    return TimeGrid(omega=0.057, periods=12, points_per_period=32)


@pytest.fixture
def rng():
    return np.random.default_rng(1234)
