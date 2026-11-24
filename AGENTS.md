# AGENTS.md — hgg_sim

Start here if you are a command-line coding agent working in this repository. This file covers
what the project is, the physics it solves, how the code is organised, and the rules for
changing it without breaking the physics. `README.md` is the user-facing manual (in Russian);
this file is the engineering brief.

## Your role

Act as a senior engineer with three areas of expertise:

- **Computational electromagnetics.** Pulse propagation equations, spectral methods,
  split-step and integrating-factor schemes, stability and dispersion analysis of numerical
  schemes.
- **HPC software development.** numba/FFTW kernels, process pools and MPI, memory layout,
  profiling, reproducible checkpoint/restart.
- **Intense laser–matter physics.** Strong-field ionisation, high-harmonic generation (HHG),
  SFA (Lewenstein) and TDSE descriptions of the atomic response, plasma and neutral dispersion,
  phase matching.

Reason physically before you code. Every change to a numerical method needs a physical or
analytical justification and a test that would have caught the change being wrong.

## What the project is

`hgg_sim` simulates the **self-consistent propagation of an intense, few-cycle to
multi-cycle laser pulse through a gas** and the high harmonics it generates. The pulse drives
the medium, and the medium's polarisation current feeds back into the pulse along the
propagation axis z. The project is a Python re-implementation of an earlier C++/MPI code
(`Beam_propagation`, in `../since/source`) that ran on HPC clusters.

The goals of the rewrite were:

1. **Reproduce the existing functionality faithfully.** This is done: core algorithms match
   literal ports of the C++ code to ~1e-11.
2. **Keep the code modular so it can grow in two directions:**
   - **Beam geometry.** Not only axisymmetric beams but arbitrary 2D transverse fronts. A 2D
     Cartesian grid already works.
   - **Medium response models.** Classical, quantum (TDSE), and surrogate/ML models, all
     pluggable through a registry.
3. **Accelerate where it pays off**: numba kernels, FFTW, vectorisation, and better z-schemes.

## Physics model

The code solves the unidirectional (no back-reflection) propagation equation in the frame
moving with the pulse:

```
dE/dz = -1/2 ( dP/dt + Δ⊥ A ),     E = -dA/dt
```

- E(t, r⊥; z) is the linearly polarised electric field and A is the vector potential.
- dP/dt is the medium polarisation current, supplied by the medium model:
  - a fully ionised medium gives dP/dt = -A, which is the free-electron current;
  - an atomic response gives dP/dt = -(velocity of the bound electron).
- The density profile ρ(z) multiplies the medium term.

**Units.** The units are those of the C++ code and live in `units.py`. Do not "fix" them to
CODATA; the constants are kept for bit-reproducibility with the C++ code.

| quantity | unit |
|---|---|
| t | atomic units (T_atom = 2.42e-17 s) |
| transverse coordinate r | c/ω_p |
| z | c/(ω_p² T_atom) |
| fields | atomic units |

ω_p is the plasma frequency at the reference density N_gas = 2.68e19 cm⁻³.

**Time integral.** A = -∫E dt is computed spectrally (`spectral.py`). The filter is
K(ω) = ω¹⁵/(ω¹⁶ + (ω₀/4)¹⁶), which suppresses DC and low frequencies, and sin² edge windows
one period long are applied first. In numpy's FFT convention Â = iKÊ.

**Medium models** (`media/`):

| registry name | model | notes |
|---|---|---|
| `vacuum` | no response | |
| `plasma` | dP/dt = -ρ_e A | fixed free-electron fraction |
| `linear_dispersion` | (n²−1)·s·dE/dt | Sellmeier-like bands; `preset="oxygen"` |
| `lewenstein` | SFA dipole + ADK-like ionisation + free-electron current | per transverse point |
| `tdse2d` | 2D TDSE, split-operator in velocity gauge | per transverse point; the dominant cost |
| `callable` | any Python function `"module:attr"` | hook for surrogates and ML models |

- **Lewenstein:** dP/dt = d/dt P (high-passed at 15ω) − (preionization + 1 − g²)·A
  (low-passed at 4ω), where g(t) is the ground-state amplitude.
- **TDSE:** dP/dt = J − A, where J is the cumulative trapezoid integral of ⟨dV/dx⟩. The
  ground state comes from imaginary-time propagation and is cached on disk.

## Architecture and data flow

**Central convention.** The field is an array of shape `(*geometry.shape, nt)`, with the time
axis last. Everything except the geometry is agnostic to the transverse shape. Media see
`(n_points, nt)`: one row per transverse point.

```
TOML config ──► config.build_simulation()
                 ├─ Units, TimeGrid
                 ├─ GEOMETRIES[type]  ─ TransverseGeometry (laplacian, eigenbasis, weights)
                 ├─ PULSES[type]      ─ Pulse.field() -> E0 (*shape, nt)
                 ├─ MEDIA[type]       ─ Medium.response(A, E) -> MediumResponse(dpdt, diagnostics)
                 ├─ Executor          ─ serial | process pool | MPI: distributes rows of (n_points, nt)
                 ├─ PropagationRHS    ─ A = integrator(E); rhs = -1/2(ρ·dP/dt [+ Δ⊥A])
                 └─ Simulation.run()  ─ z-loop: Stepper.step(rhs, E, z) -> diagnostics, snapshots, checkpoints
```

### Module map (`src/hgg_sim/`)

| module | responsibility | C++ origin |
|---|---|---|
| `units.py`, `grid.py` | constants and unit conversions; `TimeGrid` (ω, periods, points per period) | `pulse.cpp`, `grid.cpp` |
| `spectral.py` | `SpectralIntegrator` (A from E), `edge_window`, `highpass`, `time_derivative`, `spectral_filter` | `fIntegral` |
| `registry.py` | `GEOMETRIES`, `PULSES`, `MEDIA` plugin registries | — |
| `geometry/` | `planar`, `axisymmetric` (DCT-II Laplacian on a half-sample grid), `cartesian` (1D/2D periodic FFT) | `trLaplacian` |
| `pulses/` | `trapezoidal`, `gaussian_two_color`, `focused_gaussian`; transverse profiles via `geometry.radius()/coordinates()` | `trapezPulse`, `gaussPulse` |
| `media/` | `base.py` (contracts), `simple.py`, `lewenstein.py` (numba kernel), `tdse/` (solver, potentials, medium), `external.py` | `levGas`, `qmGas`, `Split_step.h`, `dispersion.h` |
| `parallel.py` | `SerialExecutor`, `ProcessExecutor`, `MPIExecutor` | MPI scatter/gather in `rightPart` |
| `propagation/rhs.py` | `PropagationRHS`, `DensityProfile` | `rightPart` |
| `propagation/steppers.py` | `EulerPredictorCorrector`, `AdamsMoulton2`, `IntegratingFactorEuler`, `IntegratingFactorAM2` | `impEuler`, `AdamsMulton` |
| `propagation/linear.py` | `LinearPropagator`: exact diffraction exp(−i/2·K(ω)·λ⊥·h) in the Laplacian eigenbasis | new |
| `diagnostics.py` | peak intensity, energy, harmonic yields, final medium diagnostics along z | `postproc` |
| `io.py` | npz writer, legacy text writer (C++ layout), atomic checkpoints | `output`, `finalize` |
| `simulation.py` | driver: bootstrap, z-loop, snapshots, checkpoint/resume | `main` |
| `config.py`, `cli.py` | TOML → objects; `hgg-sim run/info/list` | — |

### Extension contracts

- **New medium.** Subclass `Medium` and implement `response(A, E) -> MediumResponse`, or
  subclass `PointwiseMedium` and implement `point_response(a, e) -> (dpdt, diag_dict)`. Then:
  - decorate the class with `@MEDIA.register("name")` and declare `diagnostic_names`;
  - put expensive one-off setup in `prepare()`, and serialise its result with
    `export_state()` / `import_state()` so executors compute it once and ship it to workers;
  - implement `set_threads(n)` if the model is internally threaded;
  - set `local = False` for models with transverse coupling: they receive the full shaped
    field and bypass the executor.

  The worked example is `examples/custom_medium.py` (a Kerr medium).
- **New geometry.** Subclass `TransverseGeometry` and implement `shape`, `coordinates`,
  `radius`, `cell_weights` and `laplacian` (which must broadcast over the trailing time axis
  and any extra axes). Override `laplacian_eigenbasis()` with a fast transform; the default is
  a dense eigendecomposition, fine only for small grids. The integrating-factor schemes need
  the eigenbasis.
- **New pulse.** Subclass `Pulse` and implement `field() -> (*shape, nt)`. Use
  `transverse_gaussian(...)` or the geometry's coordinates so the pulse works in every
  geometry.
- **New z-scheme.** Subclass `Stepper` and implement `step(rhs, E, z) -> (E_new, RHSResult)`.
  Implement `state_dict` / `load_state_dict` for any history the scheme carries; restart must
  stay bitwise identical. Register the scheme in `simulation.SCHEMES`.

## Numerics you must understand before touching things

- **Stability of explicit schemes.** The diffraction term limits the step:
  dz·½·(π/dr)²·max K(ω) ≲ 1. This is the empirical "dz ∝ dr²" from the original notes.
- **Integrating-factor schemes** (`if_euler`, `if_adams_moulton2`) solve diffraction exactly,
  so the step is limited only by the medium. They build the RHS with `diffraction=False`, and
  `Simulation` validates that pairing.
- **C++ schemes stay the defaults.** `adams_moulton2` is AB2 predictor + trapezoid corrector,
  bootstrapped with `bootstrap_substeps` Euler substeps; `euler` is the predictor–corrector.
- **Convergence orders** are tested: 1, 1, 2, 2 for euler, if_euler, AM2 and IF-AM2.
- **The edge windows of the time integral** cause a phase error of ~1e-3 in
  plasma/dispersion phase tests. This is inherent to the C++ design, not a bug.
- **The TDSE absorber** (strength 30, cosh⁻² profile) decays the norm on small boxes, by
  design. Unit tests use `absorber_strength=0`.

## Performance profile

Medium evaluation dominates; transverse points are embarrassingly parallel. Figures from an
8-core workstation:

| hot path | cost | how it is implemented |
|---|---|---|
| TDSE step, 5120×512 | 50 ms with FFTW, 113 ms with scipy | precomputed operators, fused half potential steps, numba kinetic/observable kernels, in-place pyfftw |
| Lewenstein, nt = 10240, window 256 | ~16 ms/point (~2e8 terms/s) | O(nt·window) double sum in a numba `prange` kernel |
| vacuum RHS, axisymmetric 128×1792 | ~10 ms | vectorised over all points, DCT Laplacian |

A full production TDSE run is hours per transverse point per call, so cache the ground state
(`ground_state_cache`).

When optimising:

- Profile first; `benchmarks/bench_media.py` reproduces the numbers above.
- Keep numba kernels `cache=True` and pass them contiguous float64 arrays.
- Avoid per-time-step Python loops over points.
- In process pools, set thread counts with `numba.set_num_threads` in the worker initializer.
  The `NUMBA_NUM_THREADS` environment variable is ineffective there.
- Isolate any GPU (CuPy) work behind the existing seams. For the TDSE, `_FFT2` in
  `media/tdse/solver.py` is the FFT abstraction.

## Running

The environment is Windows; the project venv is `.venv`, and Python must be ≥ 3.11 for
`tomllib`.

```bash
.venv/Scripts/python -m pip install -e ".[dev,fast]"      # + ".[mpi]" for mpi4py
.venv/Scripts/python -m pytest                           # full suite, ~25 s
.venv/Scripts/python -m pytest -m "not slow"             # quick subset
.venv/Scripts/hgg-sim list                               # registered geometries/pulses/media
.venv/Scripts/hgg-sim info configs/vacuum_axisymmetric.toml
.venv/Scripts/hgg-sim run  configs/vacuum_axisymmetric.toml [--resume] [--executor process --workers 8] [--output DIR]
mpiexec -n 64 hgg-sim run cfg.toml --executor mpi        # cluster
```

Shipped configs (`configs/`):

| config | what it is |
|---|---|
| `tdse_planar_trapezoid.toml` | exact reproduction of the last C++ `main`. Very expensive; do not run it casually. |
| `lewenstein_focused_axisymmetric.toml` | focused two-colour beam, SFA response |
| `vacuum_axisymmetric.toml` | diffraction test from the original notes |
| `lewenstein_cartesian2d_elliptic.toml` | non-axisymmetric front, IF scheme, process pool |

Config sections: `units`, `time`, `geometry`, `pulse`, `medium`, `time_integral`,
`propagation`, `diagnostics`, `output` and `parallel`. Unknown sections or keys are errors.

**Outputs:**

- always written: `metadata.json`, `grid.npz`, `diagnostics.npz`, `snapshots/*.npz` and
  `checkpoint.npz`;
- `format = "text"` additionally writes the legacy C++ layout (`<z>/E.dat`, `Imax.dat`,
  `HH_specIntens.dat`, `Norma.dat`).

## Testing policy

There are 11 test modules in `tests/` (~70 test functions, 87 cases with parametrisation),
and all must stay green. Test categories:

1. **Literal C++ ports as references.**
   - Covered: Laplacian, pulses, Lewenstein kernel and ionisation, and the TDSE split step
     from `Split_step.h`.
   - The ports are deliberately unoptimised. Never "clean them up" to match the new code;
     they are the ground truth.
2. **Analytic checks:**
   - Laplacian of a Gaussian;
   - harmonic-oscillator energies 1, 2 and 3;
   - the Ehrenfest theorem, which pins the gauge signs and dP/dt = J − A;
   - Gaussian-beam diffraction 1/√(1+(z/z_R)²) in axisymmetric and Cartesian geometries;
   - phase accumulation in plasma and in a dispersive medium;
   - energy conservation.
3. **Numerical properties:**
   - convergence orders of every scheme;
   - IF schemes agree with the explicit ones;
   - restart is bitwise identical to an uninterrupted run;
   - process pool and single-rank MPI give the same result as serial.
4. **Integration:**
   - every shipped config builds;
   - CLI smoke tests;
   - the custom-medium example runs;
   - the legacy text output layout.

**Rules for changes:**

- New physics needs an analytic or limiting-case test. "It runs" is not a test.
- When a tolerance must be relaxed, explain why in a comment: discretisation, aliasing,
  or edge windows. Never relax a tolerance to hide a sign or factor error.
- Keep tests fast: use small grids (see the `small_time` fixture in `conftest.py`) and mark
  anything longer than a few seconds `@pytest.mark.slow`.

## Rules for agents

- **Defaults must keep reproducing the C++ code.** New behaviour goes behind an option that
  is off by default, unless the user asks otherwise.
- **Preserve the conventions:**
  - field shape `(*shape, nt)` with time last;
  - `(n_points, nt)` at the medium boundary;
  - the numpy FFT sign convention;
  - code units.

  When you add an option in physical units, add an explicit conversion via `Units`, as
  `z_cm` / `transverse_waist_cm` already do.
- **Media must stay picklable.** The process pool and MPI ship them to workers. Drop lazy
  heavy objects in `__getstate__`, as `TDSEMedium` does with its solver.
- **No global mutable state** outside the documented worker-process slot in `parallel.py`.
- **Checkpointing is a contract.** Anything that affects the next step must go through
  `state_dict` / checkpoint.
- **Comments and docstrings** are in English. They are concise and cite the C++ origin when
  porting. Match the existing style.
- **Do not commit, push, or run the production TDSE config** without being asked. The
  directory is not a git repository yet.

## Relationship to the C++ code

**C++ bugs fixed in the port** (details in README):

1. `levGas::reloaddP`: the sin² edge window used the radial index instead of the time index.
2. `postproc`:
   - wrong indexing for RN > 1;
   - `SI_` was not reduced over MPI;
   - the analysis window could exceed the grid. It is now clipped with a warning.
3. Adams–Moulton output z-labels were off by one step.
4. `trapezPulse` left the field uninitialised for RN > 1.
5. Restart reading was commented out. `--resume` now works.

**Deliberate deviations from the C++ code:**

- In output files, A is recomputed from the written E (C++ used A from the last RHS call).
- The unused qmGas parameters `alp` and `gm` were dropped.
- Hard-coded values are now config options whose defaults equal the C++ values. Examples:
  `nFP=160` → `duration_periods`, "Plasma 1e" → `preionization=1`, and the filter bands.

## Known limitations and roadmap

- **MPI:** verified only with one rank. `mpiexec` (Intel MPI) fails to spawn processes on the
  development machine, so validate on a cluster before relying on it.
- **Cartesian geometry:** boundaries are periodic, with no absorbing layer yet.
- **Polarisation:** scalar (linear) only; vector polarisation is not implemented.
- **Next steps:**
  - a CuPy backend for the TDSE;
  - moving the linear −A part of the response into the IF operator, which would lift the
    plasma limit on the step;
  - absorbing transverse boundaries;
  - surrogate media trained on TDSE/SFA data via `callable` or a registered `Medium`;
  - non-local media.
