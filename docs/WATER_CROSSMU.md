# Local water viscosity feedback on an annular cut

How much does the **outlet pressure gradient** change if the axial velocity
uses the temperature calculated by the energy equation? This optional check
compares the coupled solution with a control that uses inlet viscosity
throughout. The [data](../evidence/water_crossmu.json) describe one backward
axial step. The gradient is local. Multiplying it by the length would only
give a first-order estimate of a pressure drop.

## Repeat the comparison

From a clean checkout with the core dependencies installed, run

```sh
python -B -m unittest tools.species_checks.test_water_crossmu
python -B -m tools.species_checks.water_crossmu --out verification/crossmu_001.json
python -B tools/validation_status.py --check
```

Use a new output path each time. The evidence includes source digests,
per-case extrema and full iteration histories for the two middle grids
at shift (0.21, 0.37). The following call returns velocity, pressure gradient,
temperature, heat rates and the complete iteration history.

```python
import numpy as np
from lica_thermal.water_annulus import AnnularSection
from lica_thermal.water_crossmu import CrossMu

section = AnnularSection(inner_m=0.0005, outer_m=0.001, spacing_m=0.002/32.37,
                         mass_kg_s=0.0001, shift_cells=(0.21, 0.37), quadratic=True)
model = CrossMu(section)
inlet = np.full(model.flow.n, 303.15)
coupled = model.advance(0.01, inlet, (353.15, 303.15))
control = model.advance(0.01, inlet, (353.15, 303.15), freeze_K=303.15)
```

## Problem and discrete equations

The outer radius is 1 mm. The two inner radii are 0.5 and 0.8 mm.
Both walls are no-slip and impermeable. The inner wall heats the water
and the outer wall is held at the inlet temperature. A positive wall
heat rate enters the water. Every solve imposes 0.1 g/s, with volume
flow equal to mass flow divided by 995.7 kg/m³. The specific heat is
4180 J/(kg K) and conductivity is 0.6144 W/(m K). Only dynamic viscosity
uses the temperature-dependent 0.2 MPa liquid table and its shape-preserving
cubic interpolant. The lookup pressure is fixed. No density correction is
applied to either mass transport or heat transport.

1. Solve the inlet axial profile. Start the outlet guess at the inlet
   triangle temperatures. Each P0 temperature supplies a single viscosity
   to all three edge-midpoint quadrature points **in that triangle**. Adjacent
   triangles may have different viscosities at a shared midpoint. The weak
   form adds both contributions without extrapolating nodal temperatures.
2. For a unit driving gradient solve `-div_perp(mu grad_perp u) = 1` with
   continuous P2 velocity. Scale the solution by `G = Q / integral(u dA)`
   to obtain the required flow and positive driving gradient `G = -dp/dx`.
   This is a local fully developed approximation. The wall reactions,
   dissipation and imposed flow are checked separately.
3. Use [CrossFlux](WATER_CROSSFLUX.md) to recover the minimum-norm transverse
   fluxes from the difference between inlet and outlet axial flows. Solve
   [CrossHeat](WATER_CROSSHEAT.md) with upwind transverse enthalpy, RT0
   conduction and both wall temperatures, with no volume source. Rebuild
   both the flow redistribution and energy system at each iteration.
4. Test the unrelaxed temperature increment (maximum 1e-8 K), maximum
   relative viscosity change (1e-10) and free momentum residual using the
   **new heat solution** (1e-9 relative to G times the largest load).
   Relax only the next temperature guess. Frozen viscosity needs a single
   heat solve, so its temperature increment measures heating. Failure to
   close the coupling raises `FeedbackFailure` with the completed history.
   A small energy residual alone cannot pass the coupled solve.

The method excludes axial inertia, transverse momentum, a 3D pressure
correction, axial conduction, viscous heating and solid conduction. It
provides a controlled consistency check for the new feedback loop.
The original section and production solver are unchanged.

## Independent checks and observed sensitivity

For a uniform temperature the circular Poiseuille solution gives

```text
G = 8 mu Q / [pi (b^4 - a^4 - (b^2 - a^2)^2 / log(b/a))]
```

For heating, a separate radial finite-volume code uses no cut mesh or
triangular solver. For each concentric layer it integrates
`du/dr = G (C/r - r) / (2 mu)`. The constant C enforces zero velocity
at the second wall. Two-point Gauss integration gives the layer volume
flow. Its cumulative inlet minus outlet flow sets each outward radial
flux. A tridiagonal energy system combines upwind transport with cylindrical
conductance `2 pi k dx / log(r2/r1)`. The two methods share water properties,
the same backward axial step and the same modeled momentum balance.
The radial result is a numerical reference for transverse discretization.
Axial accuracy requires additional comparisons.

| Gap (mm) | Inlet G (Pa/m) | Heated G (Pa/m) | Bulk outlet (K) | Frozen gain (W) | Coupled gain (W) |
|---|---:|---:|---:|---:|---:|
| 0.5 | 1618.36 | 1237.98 | 314.680 | 4.587 | 4.819 |
| 0.2 | 21220.66 | 14881.52 | 322.376 | 7.629 | 8.037 |

These are circular references with 2048 rings. Doubling the ring count
from 1024 changed the bulk temperature by less than 0.00015 K in either
gap. The following are maximum absolute errors over three Cartesian
shifts relative to the 2048-ring result.

| Cells across diameter | G, 0.5 mm | G, 0.2 mm | Bulk K, 0.5 mm | Bulk K, 0.2 mm |
|---|---:|---:|---:|---:|
| 16.37 | 1.15% | 7.17% | 0.2544 | 0.8228 |
| 32.37 | 0.33% | 0.61% | 0.0472 | 0.1980 |
| 64.37 | 0.087% | 0.196% | 0.0049 | 0.0352 |

At the finest cut resolution, local viscosity reduced G by 23.41–23.42%
and 29.72–29.73% relative to the matching frozen controls. These changes
are specific to the imposed temperatures and one-step approximation.
Neither total exchanger performance nor experimental accuracy follows.

All 18 primary cases took five or six iterations. At the middle resolution
and shift (0.21, 0.37), halving the update increased the count from six
to 34 in both gaps, changing G by less than 4e-7 Pa/m. Across the main
and damped runs, maximum normalized mass checks were below 6.7e-13 and
the overall heat mismatch stayed below 3.6e-15 W. The deliberately
one-iteration run failed the fixed point despite balanced heat. Existing
guards still reject a gap-spanning diagonal, an unresolved triangle and
a near-degenerate section with a 6.84e-9 force defect.
