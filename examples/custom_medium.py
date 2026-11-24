"""How to plug a new medium model into hgg_sim.

A medium receives A(t) and E(t) as arrays of shape (n_points, nt) -- one row
per transverse point, whatever the beam geometry -- and returns dP/dt in the
dimensionless units of the propagation equation (see hgg_sim/units.py).
Registering the class makes it available from config files:

    [medium]
    type = "kerr_example"
    chi3 = 1e-3

Run this file to propagate a pulse through it on a small 2D Cartesian grid.
"""
from hgg_sim import build_simulation
from hgg_sim.media import Medium, MediumResponse
from hgg_sim.registry import MEDIA
from hgg_sim.spectral import time_derivative


@MEDIA.register("kerr_example")
class KerrMedium(Medium):
    """Instantaneous cubic polarisation P = chi3 * E^3 (vectorised over points)."""

    diagnostic_names = ("nonlinear_polarization",)

    def __init__(self, time, units, chi3: float = 1e-3):
        super().__init__(time, units)
        self.chi3 = chi3

    def response(self, A, E):
        P = self.chi3 * E**3
        return MediumResponse(time_derivative(P, self.time), {"nonlinear_polarization": P})

    def describe(self):
        return {**super().describe(), "chi3": self.chi3}


CONFIG = {
    "time": {"omega": 0.057, "periods": 10, "points_per_period": 32},
    "geometry": {"type": "cartesian", "shape": [16, 16], "spacing": 3.2},
    "pulse": {"type": "trapezoidal", "intensity": 3e14, "ramp_periods": 3, "flat_periods": 2,
              "delay_periods": 1, "transverse_waist_cm": [0.002, 0.001]},
    "medium": {"type": "kerr_example", "chi3": 10.0},  # exaggerated to make the effect visible
    "propagation": {"scheme": "if_adams_moulton2", "dz": 0.05, "n_steps": 10, "bootstrap_substeps": 2},
    "diagnostics": {"window_start_periods": 1, "window_periods": 8, "harmonics": [1, 3, 5]},
    "output": {"directory": "output/kerr_example", "every": 5, "fields": ["E"]},
}

if __name__ == "__main__":
    result = build_simulation(CONFIG).run()
    h = result.diagnostics["harmonics"]          # (z records, points, harmonics)
    print("3rd harmonic on axis vs z:", h[:, 16 * 8 + 8, 1])
