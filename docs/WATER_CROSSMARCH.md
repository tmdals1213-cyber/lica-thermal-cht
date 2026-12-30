# Integrating pressure loss and heat uptake along a heated annulus

Using the outlet viscosity over the entire heated length misses the larger
pressure gradient near the colder inlet. This optional test follows the
temperature and velocity from one slab to the next and compares the result
with an independent concentric-ring calculation. The [data](../evidence/water_crossmarch.json)
also record rejected cases, including locally unphysical temperatures in
otherwise balanced solutions.

## Reproduce

```sh
python -B -m unittest tools.species_checks.test_water_crossmarch
python -B -m tools.species_checks.water_crossmarch --out verification/crossmarch_001.json
python -B tools/validation_status.py --check
```

Choose a fresh output path for each run. A single calculation uses

```python
import numpy as np
from lica_thermal.water_annulus import AnnularSection
from lica_thermal.water_crossmu import CrossMu
from lica_thermal.water_crossmarch import solve

section = AnnularSection(inner_m=0.0008, outer_m=0.001, spacing_m=0.002/32.37,
                         mass_kg_s=0.0001, shift_cells=(0.21, 0.37), quadratic=True)
model = CrossMu(section)
x = np.linspace(0., 0.01, 9)
inlet = np.full(model.flow.n, 303.15)
walls = np.tile([353.15, 303.15], (8, 1))
result = solve(model, x, inlet, walls)
control = solve(model, x, inlet, walls, freeze_K=303.15)
```

The input accepts unequal slab lengths and one inner/outer wall temperature
pair per slab. The baseline uses a constant 10 mm total length, 1 mm outer
radius, gaps of 0.5 and 0.2 mm, and a single Cartesian grid shift. Water
enters at 303.15 K. The inner wall is at 353.15 K and the outer wall at
303.15 K. Positive wall duties heat the fluid.

## What moves between slabs

The [local feedback solve](WATER_CROSSMU.md) uses the P0 triangle
temperature for viscosity at all three P2 momentum integration points.
Only viscosity varies, using the 0.2 MPa liquid table. Density remains
995.7 kg/m³, heat capacity 4180 J/(kg K) and conductivity 0.6144 W/(m K).
Both ends of every slab carry 0.1 g/s. The prescribed volume flow is this
mass rate divided by the fixed density. No density from the table enters
either the momentum normalization or the energy equation.

1. Advance by backward axial differencing, with upwind transverse enthalpy
   and RT0 diffusion. The single-slab routine reconstructs an inlet velocity
   from the preceding temperature. Finite nonlinear tolerance can leave
   a small difference between that field and the accepted upstream velocity.
2. If they differ, repeat the energy solve with the exact upstream velocity
   and triangle temperatures and the predicted downstream velocity. This
   recomputes the transverse fluxes for those two end profiles. Check the
   corrected outlet temperature, viscosity and momentum residual before
   passing the state on. Reject inconsistent states without clipping or
   renormalizing the heat rates. No full history of 3D fields is needed.
3. Reintegrate enthalpy from both end profiles using 303.15 K as a common
   datum. Check shared face enthalpy, triangle continuity, both signed wall
   duties, the water energy gain, and the balance over the entire length.
   Failure raises `MarchFailure` with a one-based slab number and diagnostics.
4. With G the local fully developed driving gradient, accumulate
   `drop_Pa = sum(dx * (G_in + G_out)/2)`. Also report the sum of right
   endpoint contributions and the final gradient times total length.
   The latter can miss a substantial part of the upstream resistance.

The model omits axial inertia, transverse momentum, axial conduction, viscous
heating, solid conduction and three-dimensional pressure correction. These
pressure integrals describe friction within the local approximation.
Developing-flow losses in a real exchanger still require a separate check.

## Independent calculation and resolution

The radial code integrates the piecewise-viscous shear balance using
`circular_flow` from the earlier single-slab reference. It carries each
ring's axial flow and enthalpy forward and obtains radial flow by summing
the inlet minus outlet volume rates from the inner wall outward. A
tridiagonal energy balance uses cylindrical conduction and upwind radial
enthalpy. No triangular operators, recovered cut fluxes or pressure
integrals from the tested solver enter the radial calculation.

At the same number of slabs, the difference from the 512-ring result
estimates transverse discretization error, including geometry. The change
between that radial result and 1024 rings with 512 slabs is recorded as
an axial indicator. It includes a small radial contribution. At 512 slabs
doubling the ring count changed pressure loss by less than 0.00017 Pa
and bulk temperature by less than 0.00015 K. Doubling axial resolution
from 256 to 512 slabs with 512 rings changed pressure loss by 0.0036 and
0.0668 Pa and bulk temperature by about 0.01 K. The fine radial solution
remains a numerical reference.

| Gap (mm) | Calculation | Integrated loss (Pa) | Outlet G × length (Pa) | Bulk outlet (K) |
|---|---|---:|---:|---:|
| 0.5 | 64.37 cells across diameter, 8 slabs | 12.869 | 12.16 | 317.107 |
| 0.5 | 512 rings, 8 slabs | 12.856 | 12.15 | 317.118 |
| 0.5 | 1024 rings, 512 slabs | 12.652 | 12.11 | 317.636 |
| 0.2 | 64.37 cells across diameter, 8 slabs | 155.022 | 144.31 | 326.322 |
| 0.2 | 512 rings, 8 slabs | 154.643 | 144.26 | 326.380 |
| 0.2 | 1024 rings, 512 slabs | 150.711 | 143.54 | 327.021 |

With eight slabs and the finest cut section, the final gradient alone
underestimates the integrated cut pressure loss by 5.53% and 6.91%.
Against the matched eight-slab radial solution the cut pressure differences
are 0.013 and 0.379 Pa. The remaining axial indicators are about 0.204
and 3.932 Pa. Section refinement alone would leave this axial sensitivity.

## Entrance failures

Twenty-three of 30 cut cases passed. Seven reached a temperature below the
inlet in the first heated slab despite a near-zero energy residual. The
source-free bound uses both imposed walls and all incoming temperatures,
with a 1e-8 K numerical allowance. Each rejected row carries the violation
and no full-length result. The separate one-iteration controls also fail
as intended.

The entrance-only test uses the first 0.3125 mm of a 32-slab mesh. In
the narrow gap with 16.37 cells across the diameter, local viscosity
produced a 0.551 K undershoot affecting 11.24% of the volume flow. The
frozen-viscosity control had a 0.610 K undershoot. The violation persists
without viscosity feedback. At 64.37 cells across the diameter neither
condition violated the bound in this first step. This check covers the
entrance only. It does not certify a 32-slab run on that grid.

The hypothetical cold deficit in the evidence is the energy increase
that would result from lifting sub-inlet temperatures to the inlet value.
No such adjustment was applied. For the 23 accepted comparisons the maximum
normalized mass check was below 1.6e-12, shared enthalpy mismatch below
3.6e-15 W and accumulated heat mismatch below 2.7e-15 W. These residuals
check conservation independently of the entrance and refinement tests.
