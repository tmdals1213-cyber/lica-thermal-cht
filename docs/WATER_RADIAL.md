# Radial heat transfer on Cartesian cuts

[Reference data](../evidence/water_radial.json) · [Section operator](../lica_thermal/water_radial.py) · [Tests](../tools/species_checks/test_water_radial.py)

With 32.37 cells across a water bore, the original area-weighted RMS
wall heat-flux error reached 3.98%. An optional quadratic reconstruction
reduced it to 0.332% in a radial conduction test. Integrated heat balance
alone did not reveal the error. The comparison uses the same geometry,
source, boundary temperatures and material properties for each pair.

## Discretization and scope

`BoreSection(g)` starts with the unmodified `gyroid_cut_cht` single-water
matrix, with zero transport across the axial faces. It accepts a single
extruded layer of thickness h, one connected water bore, a connected
solid jacket and full exterior solid cells. The test cases supply outer
temperatures at the actual transverse face centres, with half-cell
conduction from the adjacent solid. Pass a power array in W per water
cell and exterior temperatures in the order of `op.exterior_yz`.

```python
from lica_thermal.water_radial import BoreSection
op = BoreSection(g, quadratic=True)
T, wall_K, water_to_solid_W_m2, audit = op.solve(water_W, boundary_K)
```

With `quadratic=True`, fit differences from each phase centroid to
same-phase neighbours in a five-by-five transverse window. The terms are
y, z, y², yz and z² in local cell units. The row weights are inverse
distance capped at 10. Reject insufficient rank. Neighbour selection
assumes smooth, resolved passages without intervening thin partitions.
The fit operates on centroid temperatures. It does not reconstruct
cell-volume moments.

Let n point from the solid into water. Evaluate each polynomial and
its normal derivative at the shared patch centroid. Define the traces

- `F = Tf + df dTf/dn`
- `S = Ts - ds dTs/dn`
- `q = (F - S) / (df/kf + ds/ks)`
- `Tw = F - q df/kf = S + q ds/ks`

Here q is positive from water to solid. For an exact continuous trace
and equal conductive fluxes, the formula recovers the same q for any
positive distances. Taking df and ds both as h/2 stabilizes the numerical
trace when one phase occupies a tiny fraction of a cell. These weights
add no physical contact resistance. They enter the derivatives and the
denominator together. At same-material faces next to cuts, use the
corresponding reconstruction along the face normal at its aperture
centroid. Full-cell pairs retain the original two-point stencil.

Each change in face heat rate is inserted into the two equations with
opposite signs. The resulting matrix can be nonsymmetric. This small
reference uses a direct solve. Check row residuals, interface and exterior
heat rates against the source and the two interface temperatures against
each other. The power scale is the maximum of total absolute loads, half
the absolute exterior throughput and 10⁻¹⁴ W. This also handles a driven
field at zero net power.

## Independent references

The circular interface has R = 1 mm, nominal wall temperature 323.15 K
and temperature scale D = 10 K. Use constant water conductivity 0.6144
W/(m K) and solid conductivity 15 W/(m K). Let x = (r/R)². Impose the
following exact jacket temperatures on the exterior of the rectangular
box. The box extends approximately three cells beyond the bore on each
side and its physical extent changes with the grid. The internal wall
temperature and flux are outputs.

1. **No flow.** Apply `s = 4 kf D / R²` W/m³ on the actual water volume.
   The reference temperature above the nominal wall is `D (1 - x)` in
   water and `-D (kf/ks) log(x)` in the jacket. Both yield the same
   outward flux `q0 = s R / 2 = 12288 W/m²`.
2. **Developed cooling.** Use [the axial bore solve](WATER_BORE.md) at
   40 mg/s, fixed density 995.7 kg/m³, dynamic viscosity 0.0007972 Pa s
   and heat capacity 4180 J/(kg K). Mean temperature decreases linearly
   with axial distance at `G = -s pi R² / (mass cp)` K/m. The source
   representing axial enthalpy loss is `-rho cp G h` times the computed
   volumetric flux on each aperture. The same flow passes every plane.
   With parabolic velocity, the exact radial source is `2 s (1 - x)`.
   The water temperature above the wall is `D (1.5 - 2 x + 0.5 x²)`.
   Integrating with weight `1 - x` gives a bulk excess of `11 D / 12`.
   Thus `Nu = 2 R q0 / (kf (Tb - Tw)) = 48/11`. The numerical Nu uses
   the actual area-mean flux and wall temperature, and the flux-weighted
   water temperature. No heat transfer coefficient is prescribed.
3. **Oblique linear field.** With equal conductivity and zero source,
   set a gradient of (−780, 980) K/m on the outer boundary. The corrected
   operator reproduces temperature and signed flux to roundoff. The
   original maximum flux difference is 54.35 W/m².

## Sensitivity and failures

Worst error over centre offsets (0, 0), (0.21, 0.37), (0.5, 0.5) in
cell units. The first three error columns use the no-flow case. Water
RMS is weighted by volume and divided by D. Flux RMS is weighted by
surface area and normalized by q0. The last column uses developed flow.

| Diameter / h | Method | Water RMS | Flux RMS | Peak local flux error | Nu error |
|---:|---|---:|---:|---:|---:|
| 8.37 | Original | 5.316% | 7.670% | 38.153% | 4.764% |
| 8.37 | Quadratic | 1.075% | 1.423% | 6.312% | 3.364% |
| 16.37 | Original | 3.051% | 5.481% | 29.068% | 2.895% |
| 16.37 | Quadratic | 0.274% | 0.651% | 2.536% | 0.453% |
| 32.37 | Original | 1.568% | 3.979% | 24.958% | 1.549% |
| 32.37 | Quadratic | 0.072% | 0.332% | 1.950% | 0.061% |

The area-mean conductive flux bias stayed at 0.046% on the finest grid
for both methods. The given source and polygon area constrain that mean.
The improvement concerns local distribution and temperature. For developed
flow, the finest corrected Nu ranged from 4.3660 to 4.3663. Its maximum
local flux error was 1.994%.

A rejected combination of quadratic traces with the original phase-volume
distances had reversed flux on 16 patches at 8.37 cells, centred, with
solid conductivity 390 W/(m K). Its peak error was 146.48% despite a
closed heat balance. The half-cell version had no reversal in the tested
cases. A near-vertex check includes a phase volume fraction near 10⁻¹².
No monotonicity guarantee or general three-dimensional accuracy follows
from these tests. The flow test assumes a fully developed axial gradient.
Entrance regions, variable properties, thin walls between streams,
unsteady flow and gyroid heat exchange remain outside this comparison.
The production solver and default closure are unchanged.

Run in a fresh checkout with an unused output name.

```sh
python -m unittest tools.species_checks.test_water_radial
python -m tools.species_checks.water_radial --out runs/water_radial.json
```
