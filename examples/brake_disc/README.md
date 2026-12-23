# Time-resolved brake-disc cooling

Compare a stationary and 600 rpm hot annular disc in the **same 5 m/s air supply**.
This is a small CPU commissioning example, using original LICA native 3D momentum
and a surface-intercept ghost/partial-face projection, coupled to a conservative
cut-cell fluid/solid energy equation. It is not an NGA2 case.

## Run on Linux / WSL

From the repository root, install `requirements.txt` and
`requirements-parallel-direct.txt`. Obtain the upstream package separately as
shown in the repository README and preserve its notices. Set local paths at
runtime; do not commit workstation configuration.

```sh
export LICA_SOURCE=/path/to/IBM_CFD-incomp_CPU-OpenMP_Fortran_Hairdryer-500rpm
export FC=gfortran
export OMP_NUM_THREADS=16 OMP_DYNAMIC=FALSE OMP_PLACES=cores OMP_PROC_BIND=spread
export OMP_WAIT_POLICY=PASSIVE OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=16 MKL_THREADING_LAYER=GNU
export BRAKE_DIRECT_BACKEND=pardiso_spd
export PYTHONDONTWRITEBYTECODE=1
python examples/brake_disc/src/verify_transient.py --rpm 0 --label first --threads 2
python examples/brake_disc/src/verify_transient.py --rpm 600 --label first --threads 2
python examples/brake_disc/verify_restart.py --threads 2
python examples/brake_disc/src/run_transient.py --rpm 0 --threads 16
python examples/brake_disc/src/run_transient.py --rpm 600 --threads 16
```

The last two commands run sequentially: one 16-core case at a time. `LICA_SOURCE`
must point at a package with `src/lica.f90`, `src/mod_common.f90` and
`src/mod_flowarray.f90`. Compiler and source signatures are checked by the native
builder. The optional direct backend requires oneMKL/PyPardiso; there is no new
machine-wide memory cap. Default core-library behavior remains SuperLU.

Outputs stay under this example's ignored `runs/`, `control/` and `qa/` folders.
Each run records actual OpenMP team size, factorization allocation, per-step CFL,
fluid/ghost velocity maxima, mass constraints, thermal residuals, energy balance,
step time and a rolling wall-clock ETA. `view.json` contains sampled actual
snapshot velocities and surface temperatures. Full native arrays are checkpointed
and saved in NPZ frames. No result fields or binaries are included in Git.

Existing run folders are protected. Resume an owned, stopped run with the same
source/configuration using `--resume`; never launch two solvers into that folder.
`--stop-after 20 --run-name my_smoke --spacing .016` creates a bounded coarse
execution check, not a converged result. Restart identity includes the case and
core source hashes. Stop the owned worker before deliberately changing code.

## Physical and numerical scope

- Domain 0.320 x 0.256 x 0.256 m; uniform 60 x 48 x 48 cells (138,240).
- Disc radii 70/18 mm, thickness 18 mm; initial metal 100 C and air 25 C.
- Iron: rho 7870 kg/m3, cp 449 J/(kg K), k 82 W/(m K). Air: rho 1.1,
  cp 1007, k 0.028, nu 1.9e-5 SI units. The material values follow the
  [COMSOL brake-disc example](https://doc.comsol.com/6.4/doc/com.comsol.help.models.heat.brake_disc/brake_disc.html);
  geometry and operating conditions here are separate commissioning choices.
- Same imposed total inlet mass flow; stationary insulated outer duct walls,
  streamwise open pressure-reference outlet. No wheel, caliper or braking heat
  source is present in this already-hot-disc cooling model.
- One shared 128-sided extruded-annulus representation for phase volumes,
  face apertures, thermal interfaces and ghost-wall intersections. The represented
  solid volume is 0.0402% below the analytic circle volume. Rotation is projected
  tangentially onto polygon facets; this finite geometric correction is recorded.
- Original native three-stage momentum/viscous ADI with an explicit conservative
  first-order donor-cell momentum-advection transform. It is laminar and
  constant-property, with no SGS, radiation or thermal-buoyancy model.
- Physical transient flow and energy share the same accepted timestep. CFL uses
  the sum of component-wise global velocity maxima, target 0.45 and dt cap 0.4 ms.
  Native RK projection increments are separate from the physical clock.
- Heat advection uses the **current** conservative face flux at every step.
  Same-phase conduction plus shared solid/air conductance are implicit. A local
  two-phase 2x2 block preconditioner accelerates GMRES; any failed residual/bound
  check invokes a freshly assembled full implicit direct solve. No temperature
  clipping or frozen physical operator is used.
- Exact source/configuration checkpoints are resumed; there is no requirement to
  solve a separate steady Newton root before advancing physical cooling time.

See [method, checks and timings](../../docs/BRAKE_TRANSIENT.md). The initial run
window is 2 s per condition. Coarse execution and conservation checks do not
establish mesh independence, experimental accuracy or a steady cooling rating.
