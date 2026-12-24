# Brake cooling: physical transient, allocation and measured cost

The [portable example](../examples/brake_disc/README.md) compares 0 and 600 rpm
under the same inlet supply. This path is LICA-based native momentum plus a
surface IBM adapter and conservative solid/air energy. It does not use NGA2.

## Why the initial run did not advance

Two issues were distinct. Importing the native builder reset the requested
OpenMP team from 16 to 2 (fixed in the preceding native-allocation commit).
The brake driver also required an actual steady projected-flow Newton root
before starting a long thermal-only interval. That root remained poorly
conditioned in diagnostic attempts; supplying threads did not make it converge.
Failed auxiliary-viscosity/Newton experiments are not qualified physical results
and are not included here.

Cooling history does not require a separate steady initialization. This example
instead advances the **actual physical air momentum and energy together** from
a constrained initial field, using the original air viscosity throughout. Both
cases initially target 2 s. This is a formulation appropriate to a transient
question, not a claim that the earlier steady Newton solver was repaired. No
residual criterion was weakened to accept an unconverged steady field.

## Equations and coupling

For constant-density air the native predictor advances

`du/dt + div(u u) = -grad(p)/rho + nu laplacian(u)`, with `div(u)=0`.

Each native RK stage is projected onto partial-face mass constraints and
surface-intercept ghost velocities. Moving-wall values are `Omega cross r`,
projected tangentially onto the represented polygon facets. The constraint
pressure is a projection multiplier in Pa, with zero exterior outlet reference;
pressure/force certification is outside this case.

In each phase, `rho cp dT/dt + rho cp div(q T)/V = div(k grad(T))` in the fluid,
with the prescribed solid rotational material transport in the disc. The
cell/phase equations use actual partial volumes, current conservative air face
flux, and a shared solid/air interface conductance. Work in temperature excess
above the constant inlet makes incoming excess enthalpy zero.

The common implicit thermal system is

`[C/dt + K_conduction+interface+solid-transport + A_air(q_now)] theta_new = C theta_old/dt`.

A row-scaled cell-local **2x2 solid/air interface block** preconditions GMRES.
It replaces an expensive reused whole-system LU preconditioner. The physical
operator still uses the current flux and timestep at every step. Failed equation
or temperature-bound checks trigger assembly and solution of the current full
implicit matrix. The fallback changes the linear solution method, not the
physical equation. There is no temperature clipping.

The optional `pardiso_spd` pressure backend requires exact matrix symmetry and
uses PARDISO's SPD Cholesky mode with upper-triangle storage. Pressure constraint
matrix and post-solve checks are unchanged. Generic/nonsymmetric thermal solves
remain LU. SuperLU remains the core-library default.

## What was measured

Same 138,240-cell grid, same initial physical state and 20 accepted startup steps:

| Measurement | s/step | Meaning |
|---|---:|---|
| Final algorithm, one physical-core place | 0.7152 | Thread-scaling reference |
| Final algorithm, 16 physical-core places | 0.4806 | **1.49x** from threads |
| Prior thermal/pressure algorithm, 16 places | 1.7939 | **3.73x** code improvement at matched allocation |
| Prior algorithm, one place | 3.0571 | **6.36x combined** code+thread change |

The combined figure is not pure parallel efficiency. Team size was probed inside
an actual native OpenMP region. CPU-time increases on threads bound to physical
core places confirmed all 16 physical cores participated. Separate native/MKL
teams, memory traffic, Python coupling and sparse triangular solves prevent
continuous 100% saturation. The initial rotating case measured 0.4906 s/step.
Rolling production ETA uses the latest 100 accepted `(physical dt, wall cost)`
pairs, so startup and evolving flow can change it substantially.

Thread scaling reproduced fields to 1.43e-13 K and 8.98e-14 m/s. The optimized
and earlier 16-core algorithms differed by at most 3.62e-9 K over the bounded
matched interval. These values show numerical equivalence at the tested state;
they are not discretization-error estimates.

## Verification and reproducibility

```sh
python -m unittest tools.test_native_thread_import tools.test_parallel_direct -v
# Environment and upstream source setup: see the example README.
python examples/brake_disc/src/verify_transient.py --rpm 0 --label first --threads 2
python examples/brake_disc/src/verify_transient.py --rpm 600 --label first --threads 2
python examples/brake_disc/verify_restart.py --threads 2
```

The fresh public-source checks compare changing-flux and changing-timestep
thermal updates against independently assembled full implicit matrices for both
rotation rates. **Physical dt is kept distinct from the native RK projection
increment in the checker**, as it is in the production driver. Temperature
agreement is better than 1e-11 K; an eight-step versus four-plus-four-step exact
checkpoint restart agrees to 5.69e-14 K and 8.89e-15 m/s.

See the exact measured records in
[brake_transient_checks.json](../evidence/brake_transient_checks.json).
Publication excludes the controller's machine-specific paths, private settings,
full fields, native binaries, failed exploratory solver implementations and
render caches. Upstream notices remain in [NOTICE.md](../NOTICE.md).


## Status-file sharing repair (2026-12-24)

The stationary case completed its 2 s interval. The rotating case later stopped
at 1.53808 s when replacing optional `status.json` raised `PermissionError` on
the Windows-backed WSL filesystem. Last recorded mass and thermal equation
residuals were small; this exception was in monitoring I/O, not a numerical
convergence guard. The last complete checkpoint was at 1.52470643 s.

A controlled Windows reader handle that denied file deletion reproduced the
same rename failure in WSL. The original single-attempt writer failed; the new
writer succeeded after the reader closed, following ten retries. This establishes
a relevant sharing mechanism; it does not identify which transient reader held
the production file at the earlier instant.

`lica_thermal.atomic_io.atomic_json` creates a unique sibling temporary file,
serializes complete finite JSON, and attempts atomic replacement. Only
`PermissionError` is retried, with a 25 ms interval and a 2 s deadline. Failed
replacement preserves the previous complete destination. Other errors propagate;
there is no in-place truncation of the JSON destination. The brake wrapper
reports an optional `status.json` write failure to stderr, counts it, and tries
again on the next status update instead of aborting valid physical timesteps.
This exception does not apply to physical checkpoint/frame writes or to numerical
checks. Permanent checkpoint/storage failures still require intervention.

The owned run was recovered in a separate folder. Every non-identity NPY member
of the adopted checkpoint was verified byte-identical. Only the I/O source
identity was migrated, with an explicit record; physical configuration and
numerical kernels were unchanged. Three full-grid native timesteps passed after
recovery and the 16-core rotating calculation continued. The failed record and
completed stationary case were preserved. Existing source-bound checkpoints are
not silently accepted under changed hashes by the public driver.

```sh
python -m unittest tools.test_atomic_io -v
```

See [status_io_checks.json](../evidence/status_io_checks.json). Older numerical
and publication manifests remain historical snapshots; the status I/O manifest
records this later overlay. No new cooling accuracy or mesh claim follows from
an I/O robustness fix.
