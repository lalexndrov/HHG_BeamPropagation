"""Self-consistent propagation of intense laser pulses in gases.

Python re-implementation of the C++/MPI "Beam_propagation" code.  The main
building blocks are interchangeable:

* ``geometry`` -- transverse discretisation (planar, axisymmetric, Cartesian 1D/2D);
* ``pulses``   -- initial field;
* ``media``    -- response models (vacuum, plasma, linear dispersion,
                  Lewenstein/SFA, 2D TDSE, any Python callable);
* ``parallel`` -- how the medium is evaluated over transverse points;
* ``propagation`` -- right-hand side and marching schemes along z.
"""
from .config import build_simulation, load_config
from .grid import TimeGrid
from .units import Units

__version__ = "0.1.0"

__all__ = ["build_simulation", "load_config", "TimeGrid", "Units", "__version__"]
