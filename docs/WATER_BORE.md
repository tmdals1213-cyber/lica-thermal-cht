# Water flow through a straight round cut passage

[Reference data and source hashes](../evidence/water_bore.json) · [Tests](../tools/species_checks/test_water_bore.py)

## What is checked

For a flow of 0.4 mg/s in a 2 mm diameter pipe, the largest pressure-gradient
error across three grid translations fell from 3.83% to 0.254%. The largest
local shear error on the finest grid was still 4.15%. A pressure or energy
balance alone cannot establish local wall accuracy.

The optional [section solver](../lica_thermal/water_bore.py) uses
the same piecewise-linear surface as ComponentCut. Each axial aperture
is cut on the original face diagonal. Shared intersections are no-slip
vertices. A linear triangular basis integrates the velocity over each
open face. Areas, phase volumes and lateral wall area are checked against
the three-dimensional cuts. The background grid is Cartesian.

Only a steady fully developed velocity `(u(y,z),0,0)` is admitted. For
positive axial pressure gradient magnitude G, the symmetric viscous stress
reduces to the transverse operator `-div(mu grad u) = G`. A sparse solve
at unit G gives the conductance. Both G and u scale to the specified mass
flow at fixed density 995.7 kg/m³. The pressure is linear with zero outlet
gauge. Transverse fluxes vanish and the same integrated axial flux crosses
both faces of every cell. The code checks plane mass, free-node forces,
pressure work and the summed reaction on constrained nodes. The wall
stress reported for comparison uses the adjacent triangle's velocity
gradient dotted with the inward normal and multiplied by local viscosity.
Its error is independent of the algebraic reaction check.

## Independent radial solution

At constant dynamic viscosity 0.0007972 Pa s the reference is
`G = 8 mu Q / (pi R^4)`, with volumetric rate Q and radius R. For the
radial test prescribe `T = 303.15 + 60 x` K where `x = (r/R)^2`.
The discrete viscosity is sampled at the fluid aperture centroid from
the 0.2 MPa water table. Independent radial integration of the same
continuous property law gives

- `Q = pi G R^4 / 4 * integral(0,1) x / mu(x) dx`
- `u = G R^2 / 4 * integral(x,1) 1 / mu(s) ds`
- `tau_wall = G R / 2` in both cases.

The reference uses segmented Gauss quadrature checked at two orders.
Radial temperature is prescribed for this momentum test. The two-stream
energy calculation below is a separate integration check.

| Diameter / h | Area | Pressure gradient | Peak speed error / centre speed | Mean shear bias, magnitude | Worst local shear | Radial viscosity, pressure gradient |
|---:|---:|---:|---:|---:|---:|---:|
| 8.37 | 0.960% | 3.826% | 3.731% | 2.994% | 23.737% | 6.516% |
| 16.37 | 0.246% | 0.982% | 0.975% | 2.064% | 7.301% | 1.748% |
| 32.37 | 0.064% | 0.254% | 0.252% | 1.245% | 4.151% | 0.462% |

Each constant-viscosity column takes the maximum absolute error over
offsets (0, 0), (0.21, 0.37) and (0.5, 0.5) cells. Speed errors use
interior nodes. The shear bias uses a length-weighted mean. The last
column uses just (0.21, 0.37). Its finest local shear error is 4.43%.
At fixed 125 µm spacing, radii 0.8, 1.0 and 1.2 mm gave pressure-gradient
errors of 1.63%, 1.04% and 0.71%. The polygonal wall and velocity
discretization both contribute to the discrepancy.

A centred eight-cell diameter originally produced a degenerate triangle
when a nominally zero distance rounded slightly positive. The section
now treats distances within 32 machine epsilons times the largest adjacent
field jump as zero and rechecks the original geometry. At 8.000001 cells,
an aperture of about 10⁻¹² cell areas still carries positive flux. At
8.00000001 cells, a triangle is too small to resolve and the solver
rejects the section. The comparison retains that failure. No cut is
silently removed to enforce a mass target.

## Two-stream function check

`solve_exchange` sends the two local positive axial flux fields to the
[water energy solver](WATER_ENERGY.md), which orients the cold stream in
counterflow. Each stream uses its own arithmetic axial mean of cellwise
mu(T) at each transverse location. Energy uses local conductivity and
enthalpy. After each update the code rechecks force and mass. For 80 °C
and 25 °C inlets at 0.40 and 0.32 mg/s, the two pressure drops changed
from 0.485 and 0.976 mPa to 0.658 and 0.576 mPa in four iterations.
Heat transfer was about 36.9 mW. This short fixture assumes a developed
profile throughout. Entrance effects, variable density, three-dimensional
pressure correction, gyroid performance and wall heat-flux accuracy are
outside this comparison. The production flow path is unchanged.

Run from the repository root with an unused output file.

```sh
python -m unittest tools.species_checks.test_water_bore
python -m tools.species_checks.water_bore --out runs/water_bore.json
```
