# LICA thermal / conjugate heat-transfer extension

**[검증 예제와 적용 범위 · Case evidence by feature](docs/VALIDATION_KO.md)**
lists application studies, comparisons with reference solutions and small
implementation checks separately. All modules remain available. Run
`python tools/validation_status.py coating` to see the evidence and limits
for one module. A check for one operator does not qualify a coupled process.

**Physical transient example** · [Stationary/rotating brake-disc cooling](examples/brake_disc/README.md) · [16-core checks and measured speed](docs/BRAKE_TRANSIENT.md)

**Native CPU update** · [Allocation bug, verified OpenMP teams and optional parallel direct LU](docs/NATIVE_PARALLEL.md) · [Bounded checks](evidence/native_parallel_checks.json)

**Multiphysics update** · [Reproduce the 178 core and 7 optional Cantera tests](docs/EXTENSIONS.md)
· [Liquid and gas thermal resistance](docs/FILM_THERMAL.md)
· [Latent heat and interface equilibrium](docs/FILM_JUMP.md)
· [Pressure correction near rest](docs/PRESSURE_REFINEMENT.md)
· [Through-film diffusion and resolution limits](docs/FILM_DIFFUSION.md)
· [Continuous films on immersed floors](docs/WETTED_FILM.md)
· [Thermal and solutal Marangoni forces](docs/MARANGONI.md)
· [Nonvolatile transport and viscosity](docs/COATING.md)
· [Tube diffusion and ideal solution checks](evidence/coating_reference.json)
· [Numerical checks](evidence/extension_checks.json)
· [Source hashes](EXTENSION_MANIFEST.json)

The update adds cut-cell VOF, rotating walls, phase change, species transport,
thermal buoyancy, liquid composition and rheology, particle and acoustic tools, a reacting column,
and CPU cooling components. The gyroid results below describe the original study.

Case-driven CPU/OpenMP flow and thermal development based on
[hairdryer-ibm-cfd](https://github.com/tmdals1213-cyber/hairdryer-ibm-cfd).
The current study resolves two isolated water passages and a conducting gyroid
wall, then compares a baseline and a finer core at matched flow.

**Result:** the finer n72 core transfers **89.3% more heat**, with **113.1% higher
total-pressure loss**. Q per ideal hydraulic power decreases 11.18%. Heat gain
persists on refinement, while pressure remains grid-sensitive. This is a research
coupon, not a commercial CDU rating, global optimum or experimental validation.

![Matched comparison](results/performance_comparison.png)

| n72, 0.36 kg/h per stream | Baseline 8 mm pitch | Finer 4 mm pitch |
|---|---:|---:|
| Core envelope | 16×8×8 mm | 16×8×8 mm |
| Background cells | 1,524,096 | 1,524,096 |
| Heat transfer [W] | 5.967139 | 11.296015 |
| Sum of both total-pressure losses [Pa] | 4.403559 | 9.384859 |
| Effectiveness [%] | 35.0746 | 66.3972 |
| Hot bulk outlet [°C] | 35.2246 | 22.4764 |
| Cold bulk outlet [°C] | 23.0754 | 35.8234 |

Both water inlets are 49.5 / 8.8°C. Material volume was matched at n48; fixed
shape parameters leave the finer n72 solid volume 0.2361% below baseline.
From n48 to n72, Q changes +0.345/+0.408%, while pressure changes
−7.874/−16.634%. External manifolds, piping and pump efficiency are excluded.

## Numerical scope

- Original LICA 3D nonlinear momentum predictor, conservative centered advection,
  three-stage advancement and implicit viscous ADI.
- Piecewise-linear embedded gyroid surface; shared phase volumes, centroids,
  interface areas and open-face measures; surface-intercept ghost interpolation
  and physical-mass pressure constraints.
- Matrix-free Newton–Krylov solution of the actual projected steady map.
- Conservative phase-separated finite-volume fluid/solid energy system, upwind
  mass-flux advection and shared interface conductance. No prescribed heat-transfer
  coefficient substitutes for the flow/thermal solution.
- Production pressure: **sparse direct LU**. Thermal system: **Jacobi-scaled
  ILU-preconditioned LGMRES**. Experimental AMG-PCG is included but is not the
  production default: one strict reference comparison still fails.

The gyroid study is **steady, laminar, incompressible and constant-property**.
SST, EARSM, moving geometry and low-Mach/contact examples exist in other drivers;
their presence does not mean every capability is integrated into the gyroid path.
The embedded thermal treatment is first order. This is not arbitrary CAD +
boundaries → universally validated CFD.

## Start here

Use Python with `pip install -r requirements.txt`. For the experimental pressure
backend only, also install `requirements-amg.txt`.

```sh
python tools/verify_publication_components.py
```

Native examples require a separately obtained LICA source package and gfortran.
The upstream package directory contains `src/lica.f90`, `mod_common.f90` and
`mod_flowarray.f90`. Preserve its notices; see [NOTICE.md](NOTICE.md).

```sh
git clone https://github.com/tmdals1213-cyber/hairdryer-ibm-cfd.git ../hairdryer-ibm-cfd
python tools/configure_local.py --lica-source ../hairdryer-ibm-cfd/IBM_CFD-incomp_CPU-OpenMP_Fortran_Hairdryer-500rpm --compiler gfortran
```

Configuration goes into ignored `private/local_environment.json`. The build
records source hashes and checks expected upstream signatures. Use the commit
recorded in `UPSTREAM.json` for the tested source basis.

For a bounded coarse integration check, set `GYROID_THREADS=2` (PowerShell:
`$env:GYROID_THREADS='2'`; POSIX: `export GYROID_THREADS=2`), then:

```sh
python tools/run_gyroid_surface.py --n 12 --steps 2 --smoke --mass-flow 0.000025 --thermal-solver ilu_lgmres --output runs/publication_smoke
```

`--smoke` intentionally does **not** certify steady convergence. The launcher
currently requires at least 16 GiB free RAM as a conservative allocation guard.
Use explicit `GYROID_CPU_IDS` for particular cores; otherwise the allowed process
affinity is respected. Output directories must be new; accepted runs are not
silently overwritten. Raw runs/builds are ignored by Git.

The publication package passed 12 bounded component checks and a fresh n12
native compilation/two-step hot+cold/CHT smoke. Its maximum local mass defect
was 8.47e-15 and relative heat balance 1.75e-12. This verifies execution and
conservation at the tested state, not a converged coarse design result. See
`evidence/publication_components.json` and `evidence/publication_native_smoke.json`.

For a scientific run, remove `--smoke`, use `--method steady_krylov`, choose
resolution/flow/resource limits deliberately and inspect both flow convergence
and thermal conservation before accepting results. n12 is not a design grid.
`tools/analyze_gyroid_run.py` computes saved-field performance with documented
pressure-station and signed flux definitions.

## Code, evidence and presentation

- [Code changes](docs/CODE_CHANGES.md): geometry, coupling, memory fixes, restart,
  iterative thermal solver and the qualified pressure-backend status.
- [Posting-agent handoff, Korean + English summary](docs/POST_HANDOFF_KO.md).
- [Method and analysis](docs/GYROID_METHOD_ANALYSIS.md).
- [Next work](docs/NEXT_WORK.md): pressure resolution, directional gyroids,
  manifolds and Q-versus-pumping-power comparisons.
- `results/`: numerical tables, representative figures and video script.
- `evidence/`: historical numerical receipts including failures; machine paths
  and process identifiers are omitted, numerical values preserved.
- `PUBLICATION_MANIFEST.json` records the original publication. The extension
  manifest identifies the added or changed files relative to that snapshot.

![Temperature-colored streamlines](results/temperature_streamlines.png)

Streamline colors are computed same-phase temperatures; white dots illustrate
steady-field motion. Sparse gold curves reconstruct projected **conductive** heat
directions from original numerical face/interface fluxes. The colored contour
is temperature, not heat-flux magnitude. Curve spacing/timing is illustrative;
these are not total-energy streamlines, physical heat particles or a new transient.
The 59s portrait/landscape films and raw fields remain in the study archive.
Stock footage, compiler/runtime binaries, workstation credentials, full checkpoints
and render caches are not redistributed here.

No next research campaign is started by this publication.
