# Working on this research extension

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
