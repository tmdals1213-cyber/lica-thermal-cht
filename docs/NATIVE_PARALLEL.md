# Native CPU allocation and optional parallel direct LU

The original LICA momentum/ADI routines and the default SuperLU path remain in place. This update fixes a reproducible allocation bug and provides an opt-in direct backend. It does not establish a converged brake-cooling operating point.

## Allocation bug

`build_gyroid_native` imports the extraction helpers from `run_native_channel`. That module used to set `OMP_NUM_THREADS=2` at import time. A caller could request 16 before importing the builder and still initialize the Fortran runtime with two threads. `/proc/PID/environ` may retain the original exec environment, so that read alone was insufficient proof.

The two-thread bounded defaults now apply only when `run_native_channel.py` is executed as a CLI. Importing the builder preserves the caller's OpenMP/BLAS environment. The native wrapper accepts an optional `threads=` argument, sets the allocation inside its actual Fortran worker, and executes a real OpenMP region to report the team. An explicit request fails if the rebuilt API cannot verify it. Legacy binaries remain usable without an explicit request and are reported as unverified.

```python
native = NativeGyroid(build_dir, case_dir, nu, threads=16)
print(native.parallel_audit)  # actual_team_threads must equal 16
```

Set `OMP_PLACES=cores` and `OMP_PROC_BIND=spread` before starting a process to distribute its team across physical-core places. `OMP_WAIT_POLICY=PASSIVE` reduces spinning between separate native and linear-solver teams, but benchmark it: lower CPU use can accompany a different wall time. Team size is not a claim that every stage saturates every core.

## Optional direct backend

```sh
python -m pip install -r requirements-parallel-direct.txt
```

```python
project = SurfaceProjection(geometry, rho, mass_flow,
    pressure_solver='direct', direct_backend='pardiso', direct_threads=16)
```

The candidate uses the same scaled constraint Gram matrix, actual wall constraints and post-solve physical guards. It adds no compressibility, damping, clipped velocity, dropped equation or changed tolerance. SuperLU is still the default and does not require PyPardiso. oneMKL is an optional external dependency under its own license; its binaries are not redistributed here. The wrapper uses the MKL **C** entry points for thread control. Separate solver instances must not be solved concurrently from Python threads.

## Reproduce bounded checks

```sh
python -m unittest tools.test_native_thread_import tools.test_parallel_direct -v
python tools/check_globalized_solver.py
```

The recorded native startup comparison uses the same 40×32×32 annular-disc grid, material values, mass flow, RK increment and 0/600 rpm. Both rebuilt native workers executed 16-thread teams. Pressure factorization changed from about 20.6 s to 1.1 s. This combines a backend change and an allocation correction; it is **not** a whole-run or pure 1-to-16 scaling claim. Initial heat flux, wall temperature, mass balance and energy balance agree. The actual first 300 s brake-cooling comparison was not completed for this report.

Evidence: [native_parallel_checks.json](../evidence/native_parallel_checks.json). Original gyroid publication and extension manifests remain historical records. Experimental Newton attempts used during diagnosis are not promoted by this update.


## Follow-up: time-resolved brake example

The [brake transient guide](BRAKE_TRANSIENT.md) replaces the earlier uncompleted
steady-initialized brake experiment with actual time-resolved momentum plus
energy. It adds an opt-in exactly symmetric pressure `pardiso_spd` mode and
cell-local thermal phase-block preconditioning. The preceding startup timings
remain historical evidence; the new matched 60x48x48 timings distinguish pure
thread scaling from numerical-algorithm improvement. The production default
for existing cases is unchanged.
