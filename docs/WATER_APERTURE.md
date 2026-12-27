# Flow and pressure at translated duct walls

[DevelopedDuct](../lica_thermal/water_aperture.py) is an optional small
reference for a straight rectangular passage that cuts Cartesian cells.
The velocity is fully developed, with no slip on the four true walls.
The axial pressure gradient is constant. The existing
[projection](../lica_thermal/gyroid_ibm.py) keeps its original behavior
unless explicitly given `developed_rectangular=True`.

## What the translation exposed

The [checks](../tools/species_checks/water_aperture.py) move a 2 mm
square relative to a fixed Cartesian lattice. Water density is fixed at
995.7 kg/m³ and the target mass flow is 0.4 mg/s. The constant dynamic
viscosity is 0.7972 mPa s. The [results and failures](../evidence/water_aperture.json)
separate three different questions.

1. **Can a forward profile give a reversed face?** Feed the same positive
   square-duct series into both interpolation maps at six cells per side.
   At shifts of 0.1 and 0.25 cells in y and z, interpolation at the
   aperture centroid using the original ghost values made one corner flux
   negative. Its magnitude was 0.00887% of total flow. The integrated
   no-slip basis yielded forward flow at every open face for all five
   translations. This is an interpolation test. On that coarse profile,
   the absolute total flow error before imposing the rate increased from
   2.24% to 5.32%. The sign improvement alone does not demonstrate better
   integral accuracy.
2. **Does a small mass residual establish local pressure accuracy?** A
   rejected diagnostic assembled one multiplier per cut cell with the new
   axial weights and original transverse interpolation. At a corner area
   fraction of 1e−6 the smallest singular value of the scaled constraint
   matrix was 3.72e−8. The normalized flux residual was about 1.4e−14,
   yet the worst local pressure error exceeded the total drop by four
   orders of magnitude. That spike is sensitive to roundoff. This probe
   is specific to the mixed interpolation used in the test. No production
   gyroid pressure error is inferred.
3. **What survives mesh refinement?** Solve for the actual imposed rate
   with consistent pressure forcing. In the fully developed problem the
   transverse momentum equations give uniform pressure over each plane.
   The table reports the maximum across shifts (0, 0), (0.1, 0.25),
   (0.3, 0.7), (0.5, 0.5) and (0.001, 0.001). The drag uses a separate
   one-sided velocity derivative. Pressure spread is the range of slopes
   divided by the series gradient, 0.56954 Pa/m. Each case uses four axial
   cells. Length therefore changes with spacing. The comparison uses
   gradients and force per length in fully developed flow.

| Cells per side | Pressure gradient error | Drag error | Pressure spread |
|---:|---:|---:|---:|
| 6 | 4.25% | 4.33% | 1.22% |
| 12 | 1.04% | 1.86% | 0.17% |
| 24 | 0.259% | 0.664% | 0.023% |

With a prescribed 30–90 °C variation across y and a shift of (0.1, 0.25),
the slope errors were 3.315%, 0.947% and 0.256%. The 24-cell drag error
was 0.493%. The reference uses the independent
[sine expansion](WATER_DUCT.md) with 128 modes. The numerical viscosity
is piecewise constant at the actual aperture centroids.

## Discrete model

* Retain the internal Cartesian velocity samples. Add zero values at the
  actual endpoints of each transverse interval. Use products of linear
  basis functions in y and z. Split quadrature at grid edges and basis
  knots. Integrate the basis over each open face for M and assemble the
  weak shear stiffness K from μ times the two transverse gradient products.
* With unit pressure gradient solve K u = Mᵀ 1 on interior samples. Scale
  to the prescribed mass flow using ρ times the sum of M u. Check local
  force balance, pressure work, dissipation and reactions at the fixed
  endpoints. A second drag estimate uses a quadratic through each wall and
  its first two samples, integrated along the wall with adjacent viscosity.
* Apply the physical viscous impulse to free axial faces with half support
  at the open ends. The projection uses the same integrated face operator
  in its mass and pressure equations. Sum the mass equations on each plane,
  expand the pressure back to all wet cells and check **each original
  cell** at the original 1e−8 relative tolerance. Check the ghost relation,
  zero transverse velocity, section flow and linear pressure recovery.
  The pressure check verifies consistency with the section solve.
  Independent pressure accuracy comes from the continuum references.
* A full-cell comparison and prior native pressure runs are recorded at
  revision 3b203a5. Their historical source hashes refer to that revision.

## Two-stream functionality

```python
from lica_thermal.water_aperture import solve_exchange
from tools.species_checks.water_aperture import ShiftedSquares

g = ShiftedSquares(4, (.1, .25), nx=6, twin=True)
T, flows, result = solve_exchange(g, 353.15, 298.15, (4.e-7, 3.2e-7))
```

The [existing energy solver](WATER_ENERGY.md) receives both sets of
projected volume fluxes in their local inlet frames. The cold stream
is reflected in x during assembly. The 0.2 MPa absolute liquid table
supplies local k, integrated cp and μ. Average μ(T) along each axial
line to preserve the fully developed momentum approximation. Require
the updated viscosity and reassembled force residual to agree within
1e−8. Check both mass rates and global and interface heat balance each
iteration. At 0.4 and 0.32 mg/s the drops went from 0.809 and 1.626 mPa
at inlet viscosities to 1.117 and 0.933 mPa after four iterations.
Duty stayed near 0.04028 W on this coarse example.

This functional check retains the existing thermal cut-layer resistance.
The option excludes curved passages, developing flow, transverse
recirculation, variable density and transient or turbulent motion.
Flat-wall pressure reduction cannot be carried over to an arbitrary IBM
geometry. The native predictor is unchanged.

## Reproduction

Use the [core environment](EXTENSIONS.md) and a fresh output path.

```sh
python -m unittest tools.species_checks.test_water_aperture
python -m tools.species_checks.water_aperture --out runs/water_aperture.json
python tools/validation_status.py --check
```
