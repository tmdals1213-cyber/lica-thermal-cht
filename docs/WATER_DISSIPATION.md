# Pressure work, viscous heat and water viscosity

[Section solver](../lica_thermal/water_dissipation.py) · [Independent radial calculation](../tools/species_checks/water_dissipation.py) · [Results](../evidence/water_dissipation.json) · [Tests](../tools/species_checks/test_water_dissipation.py)

A steady 2 mm bore carrying 40 mg/s showed only **0.21 µK** of predicted
centreline warming from viscous dissipation. A separate volumetric heat
source producing a 25 K radial variation made the choice of temperature
for viscosity important. A single viscosity at the mixed temperature
underpredicted the radial reference pressure gradient by **14.42%** in
that deliberately heated case.

## Model boundary

This optional two-dimensional section assumes one straight, completely
developed axial flow, identical profiles on the two axial faces and no
axial temperature gradient. Water loses heat through the metal jacket.
Gravity, entrance effects, pressure-dependent properties, phase change,
compression and turbulence are outside this test. Pressure work and heat
rates in the numerical records refer to **one grid layer** of thickness h.
The independent reference reports W/m of axial length.

```python
from lica_thermal.water_dissipation import DissipativeBore
model = DissipativeBore(g, mass_kg_s=4.e-5)
T, wall, flux, flow, viscous_W, history = model.solve(outer_K, start_K=303.15)
```

Use the geometry and exterior temperature ordering in [BoreSection](WATER_RADIAL.md).
The default material law evaluates dynamic viscosity at each wet phase
centroid using the 0.2 MPa liquid table. The wall temperature is also checked
against the table bounds. Water density is fixed at 995.7 kg/m³. Conductivities
are fixed at 0.6144 W/(m K) in water and 15 W/(m K) in the jacket. The
temperature-dependent density, heat capacity and conductivity columns are
unused. Axial enthalpy inflow and outflow cancel. Each plane carries the
specified mass rate, with volumetric flow Q equal to mass rate divided by
the fixed density.

1. Solve the [axial momentum equation](WATER_BORE.md) at the current
   viscosity and prescribed Q. Each cut triangle shares the viscosity of
   its parent water cell.
2. Integrate `2 mu S:S = mu [(du/dy)^2 + (du/dz)^2]` on the same triangles.
   Sum by parent cell without scaling the heat to the target pressure work.
   Check the total against `Q times pressure drop` independently on every pass.
3. Add any prescribed heating per actual water volume. Solve the quadratic
   transverse energy balance and update the local viscosity. Check wall heat
   and exterior extraction against the sum of pressure work and added power.
4. Re-evaluate momentum and local heating on the current velocity with
   the updated viscosity. Require relative viscosity change, force residual
   normalized by peak applied load, and summed absolute heating change
   normalized by viscous power each at or below 10⁻⁹. Check dissipation
   separately even when external heating dominates the total.

## Reference without cut cells

Use radius R, bulk speed U, pressure gradient magnitude G, wall viscosity
mw and constant water conductivity k. The radial shear magnitude is
`G r / 2`, so the local heating is `G² r² / (4 mu(T))`. Define
`x = (r/R)²`, `g = G R² / (8 mw U)`, `C = mw U² / k` and
`D = s R² / (4 k)`, with s the prescribed volumetric heating. Integrate

- `H' = x mw / mu(T)` with H(0) = 0
- `T' = -D - 4 C g² H / x` with the regular limit at x = 0
- `(u/U)' = -2 g mw / mu(T)` with u(1) = 0

Primes denote differentiation in x. Shoot for centre temperature and g
so that T(1) equals 303.15 K and `2 g H(1) = 1`. Use adaptive DOP853
integration and repeat with a fivefold smaller maximum step. At constant
viscosity and zero added heat the exact temperature excess is
`C (1 - x²)` and `u/U = 2 (1 - x)`. The radial solution prescribes the
exterior jacket temperatures through `Tw - k (D + 2 C g) log(x) / ks`.
The numerical wall flux and wall temperature remain outputs.

For a separate comparison, use the mixed temperature from velocity-weighted
quadrature, then compute the pressure for that single viscosity. The exact
effective viscosity is `mw g = 1 / (2 integral[0,1] x / mu(T) dx)`.
This weighting gives more influence to the high-shear region near the wall.
The bulk-temperature estimate is a postprocessing comparison at fixed flow.

## Results and limitations

| Reference case | Radius | Mean speed | Extra heating | Centre rise | Pressure gradient | Change from wall viscosity | Bias using bulk viscosity |
|---|---:|---:|---:|---:|---:|---:|---:|
| Tube | 1 mm | 0.01279 m/s | 0 | 0.212 µK | 81.55 Pa/m | below 0.000001% | below 0.000001% |
| Heated tube | 1 mm | 0.01279 m/s | 61.44 MW/m³ | 25.00 K | 68.76 Pa/m | −15.69% | −14.42% |
| High shear | 5 µm | 30 m/s | 0 | 1.161 K | 7.56 GPa/m | −1.22% | −0.81% |

The high-shear case is a local numerical stress test with wall-based
Reynolds number 375. Do not extrapolate this pressure gradient over a
long channel at constant thermodynamic pressure. Its mass flow is
2.346 mg/s. The 1 mm cases have wall-based Reynolds number 31.9.
The 25 K rise comes almost entirely from the specified source.

Worst high-shear errors over the three centre offsets (0, 0),
(0.21, 0.37) and (0.5, 0.5) cells are shown below. Temperature RMS
uses water cell volumes and the exact centre rise. Heat-flux RMS uses
patch areas and the exact outward flux. Local heating compares
cell-averaged power density to the radial value at each centroid with
a volume-weighted relative L1 norm.

| Diameter / h | Pressure gradient | Temperature RMS | Wall flux RMS | Local heating |
|---:|---:|---:|---:|---:|
| 8.37 | 3.590% | 6.222% | 4.219% | 7.429% |
| 16.37 | 0.934% | 0.869% | 1.205% | 1.921% |
| 32.37 | 0.243% | 0.120% | 0.416% | 0.530% |

The finest pressure-gradient error reached 0.254% in the ordinary tube
and 0.208% with external heating. A single initial pass in the high-shear
case at 8.37 cells left a 2.58% refreshed force error and was rejected.
The tests also reject unresolved cut triangles and temperatures outside
the property table. The production two-stream solver is unchanged.
These numbers do not establish accuracy on other geometries or for
flow with axial thermal development.

Run from a fresh checkout with an unused result path.

```sh
python -m unittest tools.species_checks.test_water_dissipation
python -m tools.species_checks.water_dissipation --out runs/water_dissipation.json
```
