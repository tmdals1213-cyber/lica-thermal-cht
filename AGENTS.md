# Working on this research extension

Before reusing a solver, consult [case evidence by feature](docs/VALIDATION_KO.md)
or run `python tools/validation_status.py MODULE`. The index distinguishes
application studies, comparisons with known solutions and implementation
fixtures. All modules remain usable and modifiable regardless of category.
Match the evidence to the physics, discretization and operating range you
actually use. Do not infer application accuracy from another module or a
passing test count. Report missing comparisons, conservation and resolution
limits with the results. When adding a solver or reference case, update the
index and check its links with `python tools/validation_status.py --check`.
Compare the current remote tree with your working copy before integrating
changes by other agents. Keep historical evidence tied to its source.

Do not overwrite accepted runs or original upstream source. Respect existing
run ownership and resource limits. Current gyroid production is steady laminar
water/solid/water with direct pressure and iterative thermal solution. Keep
experimental AMG-PCG separate until all strict checks pass; preserve failure
evidence and do not relax tolerances to promote a solver. Curve reconstruction
and animation are postprocessing, not a new physical transient.

Run bounded relevant checks after source changes. Never commit private local
configuration, credentials, raw checkpoints, binaries or render caches. Retain
upstream notices. Avoid claiming grid independence or experimental validation
from current two-grid evidence. No automatic new HPC campaign is authorized
merely by opening this package.

For changes to the multiphysics modules, start with docs/EXTENSIONS.md. Run
the applicable suite from a fresh checkout. Keep candidate transforms in
tools/vof_checks isolated from the baseline until their tests and physical
limits are reviewed. Use a new directory for each CFD campaign and keep all
machine-specific paths and access information outside version control.
