# Consolidated extension and numerical changes

This is a case-driven research extension of the LICA CPU/OpenMP workflow,
not an upstream LICA release or a general CAD-to-CFD product.

| Area | Main source | Implemented behavior / evidence |
|---|---|---|
| Thermal core | src/thermal_core.f90, lica_thermal/cht.py | Conservative fluid/solid energy, contact resistance, transient/steady branches |
| Turbulence branches | src/sst2003m_core.f90, lica_thermal/earsm.py | SST and explicit algebraic Reynolds-stress paths in documented channel/fan examples; not used by current gyroid study |
| Coupling | lowmach.py, transient_energy.py, moving_energy.py | Temperature/density and moving-boundary coupling in bounded earlier examples; scope differs by driver |
| Embedded geometry | gyroid_cut.py | Shared piecewise-linear surface, phase volume/centroid, true interface and aperture measures |
| Flow | gyroid_ibm.py, gyroid_native.py, gyroid_native_api.f90 | Original LICA predictor, surface-intercept ghost constraints, physical mass projection; deterministic donor ordering |
| Steady solution | gyroid_steady.py | Matrix-free Newton–Krylov on the actual native projected map |
| Joint CHT | gyroid_cut_cht.py | Phase-separated cell temperatures, conservative same-material and embedded-interface exchanges, upwind mass-flux energy transport |
| Thermal memory | thermal_linear.py | Jacobi-scaled ILU-preconditioned LGMRES; bounded fill; true residual guard; matches direct reference |
| Pressure memory | gyroid_ibm.py | Read factor.nnz without materializing factor.L/U copies |
| Object lifetime | tools/run_gyroid_surface.py | Release completed pressure/stream objects before constructing the next stream |
| Reuse / restart | tools/run_gyroid_surface.py | Reuse only converged streams with geometry/physics/source/checkpoint checks; strict restart source identity |
| Degenerate thermal fragments | thermal_linear.py | Remove exact isolated 0=0 rows/columns only, zero source, <=1e-12 phase volume; leave T undefined instead of inventing a thermal link |
| Experimental pressure solver | pressure_linear.py | Symmetric AMG-PCG on unchanged constraint Gram matrix, no regularization; direct remains default |
| Portable launch | resources.py, tools/configure_local.py | Explicit CPU IDs or available-affinity fallback; external source/compiler configured privately |

Pressure validation is mixed: PCGN48, PCGN72 and PCG72b passed their stated
checks; PCG48b failed a strict pointwise direct-reference threshold (2.818e-9
versus 1e-9 m/s). Tolerances were not relaxed. No claim of fully validated AMG
production replacement or whole-run speedup is made.

Memory observations are not identical-start benchmarks. R_MB72 recovery reused
hot flow and reached 12.858 GiB peak; R_MS72 reused both flows and its thermal-only
phase reached 4.108 GiB. They cannot be compared as complete solver wall times.

Publication portability edits affect CPU selection/configuration, not PDEs,
geometry, tolerances, or historical accepted values. The package retains evidence
of failed checks and excludes credentials, machine-specific deployment files,
compiler binaries, raw checkpoints and render caches.
