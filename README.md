# hgg_sim

Self-consistent propagation of an intense laser pulse through a gas, with pluggable medium
response models. A Python re-implementation of the C++/MPI code `Beam_propagation`
(`../since/source`), with a modular structure, tests and a number of speed-ups.

The code solves the propagation equation in the frame moving with the pulse (unidirectional,
no back-reflection):

    dE/dz = -1/2 (dP/dt + Δ⊥A),   E = -dA/dt

Units are those of the C++ code: t in atomic units, r in c/ω_p, z in c/(ω_p² T_atom), fields
in atomic units (see `src/hgg_sim/units.py`). For a fully ionised medium dP/dt = -A; for an
atomic response dP/dt = −(velocity of the bound electron).

## Installation

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -e ".[dev]"          # + ".[fast]" (pyfftw), ".[mpi]" (mpi4py)
```

## Running

```bash
hgg-sim list                                       # registered geometries / pulses / media
hgg-sim info configs/vacuum_axisymmetric.toml      # derived parameters, nothing is computed
hgg-sim run  configs/vacuum_axisymmetric.toml      # run the simulation
hgg-sim run  configs/vacuum_axisymmetric.toml --resume           # continue from checkpoint.npz
hgg-sim run  cfg.toml --executor process --workers 8             # parallel on a single node
mpiexec -n 64 hgg-sim run cfg.toml --executor mpi                # MPI, as in the C++ code
```

Configs in `configs/`:

| file | what it is |
|---|---|
| `tdse_planar_trapezoid.toml` | exact reproduction of the last `main` (testAdamsMulton.cpp): plane wave, trapezoidal pulse, 2D TDSE 5120×512, Adams–Moulton |
| `lewenstein_focused_axisymmetric.toml` | focused two-colour beam (gaussPulse, 2D branch), Lewenstein model, axial symmetry |
| `vacuum_axisymmetric.toml` | vacuum diffraction test from the working notes (13.10.2014) |
| `lewenstein_cartesian2d_elliptic.toml` | non-axisymmetric (elliptic) front on a 2D Cartesian grid |

Outputs: `metadata.json`, `grid.npz`, `diagnostics.npz` (along z: peak intensity, harmonic
intensities, energy, final values of the medium diagnostics), `snapshots/*.npz`,
`checkpoint.npz`. `format = "text"` in `[output]` additionally writes the legacy C++ layout
(`<z>/E.dat`, `Imax.dat`, `HH_specIntens.dat`, `Norma.dat`) for old post-processing scripts.

## Layout

```
src/hgg_sim/
  units.py, grid.py         constants/non-dimensionalisation (pulse.cpp, dispersion.h), time grid (grid.cpp)
  spectral.py               A = -∫E dt via Fourier transform with a filter (fIntegral), spectral filters
  geometry/                 TRANSVERSE GEOMETRY: planar, axisymmetric (trLaplacian), cartesian 1D/2D
  pulses/                   initial pulses: trapezoidal (trapezPulse), gaussian_two_color,
                            focused_gaussian (gaussPulse)
  media/                    RESPONSE MODELS: vacuum, plasma, linear_dispersion (dispersion.h),
                            lewenstein (Levinshtein), tdse2d (qmGas + Split_step.h), callable (surrogates)
  parallel.py               distribution of transverse points: serial / process / mpi
  propagation/              right-hand side (rightPart), z-schemes (impEuler, AdamsMulton + IF variants)
  diagnostics.py            accumulation along z (postproc)
  io.py, simulation.py      output/checkpoints (output, AdamsMulton::finalize), driver (main)
  config.py, cli.py         building from TOML, command line
```

The field is stored as an array of shape `(*geometry.shape, nt)`. Everything except the
geometry is independent of the shape of the transverse grid, so moving to a two-dimensional
front is just a matter of choosing `geometry.type = "cartesian"` (this already works; see the
config and the tests).

### How to extend

**New medium model** (classical, quantum or surrogate): a class with a
`response(A, E) -> MediumResponse` method, where `A, E` have shape `(n_points, nt)`, plus
registration:

```python
from hgg_sim.media import Medium, MediumResponse
from hgg_sim.registry import MEDIA

@MEDIA.register("my_model")
class MyModel(Medium):
    def __init__(self, time, units, gain=1.0): ...
    def response(self, A, E):
        return MediumResponse(dpdt, {"my_diagnostic": ...})
```

After that, `[medium] type = "my_model"` is available in the config (full example:
`examples/custom_medium.py`). If the model is easier to write for a single point, subclass
`PointwiseMedium` and implement `point_response(a, e)`. Expensive one-off initialisation (the
TDSE ground state, loading network weights) goes in `prepare()`/`export_state()`/`import_state()`:
the executor runs it once and ships the result to the worker processes. A surrogate without its
own class is plugged in like this:
`[medium] type = "callable", function = "pkg.module:predict"`.
Non-local models (with transverse coupling) set `local = False` and receive the whole field.

**New geometry**: a `TransverseGeometry` with `laplacian`, `coordinates`, `radius`, `cell_weights`
(+ a fast `laplacian_eigenbasis` for the IF schemes; otherwise a dense diagonalisation is used).

**New pulse**: `Pulse.field()`; the transverse profile is taken from
`geometry.radius()/coordinates()`, so the pulse works in any geometry.

## z-schemes and step choice

| `scheme` | what it is |
|---|---|
| `adams_moulton2` | as in C++: AB2 predictor + trapezoid corrector, bootstrapped with `bootstrap_substeps` implicit-Euler steps |
| `euler` | implicit Euler with `corrector_iterations` iterations (impEuler) |
| `if_adams_moulton2`, `if_euler` | the same, but diffraction is integrated **exactly** (integrating factor) |

For the explicit schemes, stability is limited by the diffraction term:
dz·½·(π/dr)²·max K(ω) ≲ 1, where K ≈ 1/ω with a cutoff at ω₀/4. This is exactly the empirical
"dz ∝ dr²" from the working notes. In the IF schemes the linear part is solved exactly (phase
exp(−i/2·K(ω)·λ⊥·dz) per mode), and the step is limited only by the medium response. In vacuum,
a single step of length z_R gives the same result as hundreds of small ones; in the plasma test,
a 10× larger step gives an error of 1.3·10⁻³ with 7× fewer medium calls.
The C++ schemes remain the defaults.

## Parallelism and performance

The time is spent in the medium model; transverse points are independent and are distributed
by the executor (`[parallel] executor = serial | process | mpi`). On this machine (8 cores):

| what | time |
|---|---|
| TDSE 5120×512, one time step (scipy FFT / FFTW 8 threads) | 113 ms / 50 ms |
| Lewenstein, nt = 10240, window 256 | 16 ms per point (~200 million terms/s) |
| vacuum, axisymmetric 128×1792, one right-hand-side call | ~10 ms |

`benchmarks/bench_media.py` reproduces these measurements. Speed-ups relative to the C++ code:

- **TDSE**: the potential/absorber/kinetic operators are precomputed (C++ evaluated cos/sin/exp
  at every point on every step), adjacent potential half-steps are fused, observables are
  computed in a single pass of a numba kernel, and the 2D FFT runs in place through FFTW
  (pyfftw) when it is installed. The ground state is cached on disk (`ground_state_cache`).
- **Lewenstein**: the double sum is a numba kernel with `prange` instead of 10 pthreads working
  on global arrays; the ionisation factor is vectorised.
- **Field**: the time integral and the Laplacian are vectorised over all points (C++ did one FFT
  per time instant), and the axial Laplacian uses a half-length DCT/DST.
- **IF schemes** in z (see above).

## Tests

```bash
.venv/Scripts/python -m pytest          # ~25 s
```

What is checked: literal ports of the C++ algorithms against the new implementations
(Laplacian, pulses, the Lewenstein kernel and ionisation, the TDSE split step from
`Split_step.h`; agreement to 1e-11); analytic results (Laplacian of a Gaussian, oscillator
energies 1/2/3, the Ehrenfest theorem, which checks the gauge signs and the formula
dP/dt = J − A, Gaussian-beam diffraction 1/√(1+(z/z_R)²) in the axisymmetric and Cartesian
geometries, phase accumulation in plasma and in a dispersive medium, energy conservation);
convergence orders of the schemes; restart is bitwise identical to an uninterrupted run; the
process pool and MPI match the serial run; all configs build.

## Differences from the C++ code

Bugs fixed:

1. `levGas::reloaddP`: the sin² window at the edges of dP/dt used the radial index `i` instead
   of the time index `j` (in effect, the first and last periods were zeroed). The intended
   window is now applied.
2. `postproc`: for `RN > 1` the indexing stride was wrong (`Nt_ = 18·PP` instead of `TN`,
   `z + i·Nr_` instead of `z + i·Nz_`), `SI_` was not reduced over MPI, and the analysis window
   could extend beyond the grid (in the last C++ configuration: a window of 5..23 periods on a
   grid of 20). The indexing is fixed, and the window is clipped with a warning.
3. Output z-labels on the Adams–Moulton steps were shifted by one step (`i·dZ` instead of
   `(i+1)·dZ`).
4. `trapezPulse` left the field uninitialised for `RN > 1`; a transverse profile has been added.
5. Restart reading was commented out; `--resume` now works.

Deliberate changes:

- In the output files, A is computed from the written field E (C++ used the predictor from the
  last right-hand-side call). Medium diagnostics (norm, response) are as in C++, taken from the
  last call.
- The unused qmGas parameters `alp` and `gm` were not ported; the potential is Coulomb on a grid
  shifted by half a step (as in C++), optionally smoothed.
- Hard-coded parameters became config options (the gaussPulse duration `nFP = 160`,
  "Plasma 1e" → `preionization = 1`, filter bands, windows, etc.); the defaults are the C++ values.
- `Energy.dat` → the ground-state energy is reported in the log and in `metadata.json`.
- Physical constants are kept as in C++ (not CODATA) for reproducibility.

## Next steps

- A GPU backend for the TDSE (CuPy): the FFT part of the solver is isolated in `_FFT2`.
- Move the linear part of the response (−A for TDSE/plasma) into the exact operator of the IF
  schemes; this would also lift the "plasma" limit on the step.
- Absorbing boundaries for the Cartesian geometry (currently periodic); vector polarisation.
- The MPI path is verified only in single-process mode: on this machine `mpiexec` (Intel MPI)
  failed to spawn processes.
