# Temperature-dependent water energy on a fixed flow field

This optional extension to [two-stream CHT](../lica_thermal/gyroid_cut_cht.py)
solves the steady energy equation with temperature-dependent heat capacity
and conductivity. The existing constant-property solve remains the default.

## Inputs and scope

```python
from lica_thermal.gyroid_cut_cht import solve
from lica_thermal.water_cht import WaterLaw

law = WaterLaw()
T, report = solve(grid, hot_flux, cold_local_flux, hot_K=363.15, cold_K=303.15,
                  water_law=law, solver="ilu_lgmres")
```

Supply conservative staggered face fluxes in the existing local inlet-to-outlet
frames. The cold stream is reflected by the original assembly. Each input
is a reference volume flow in m³/s. Multiplying by 995.7 kg/m³ gives the
prescribed mass flow on that face. To replay a known mass flow, divide
it by that reference density first. Each incoming face, including outlet
backflow, uses its own stream's inlet temperature.

The [built-in table](../lica_thermal/water_200kPa.json) covers 5 to 100 °C
at an assumed **200 kPa absolute**, with 5 K spacing. It is a single-phase
liquid test case. It was generated with CoolProp 8.1.0 using HEOS water
(IAPWS-95 thermodynamics). The off-grid rows also include the IF97 backend.
CoolProp is only needed to regenerate data. The solver uses SciPy monotone
cubic interpolation within the table. Values outside the interval are rejected.

The returned temperature field can be passed to `law.properties(T_water)`
on the active liquid cells to evaluate density, dynamic viscosity, thermal
conductivity and specific heat. Density and viscosity are diagnostic.
No momentum, pressure loss or pump operating point is recomputed.
This path excludes phase change, mixed-outlet recirculation, single-fluid
heating and external assembly hooks. It supports the existing per-patch
fouling resistance.

## Discretization

* The reference enthalpy is zero at the midpoint of the two inlet
  temperatures. Integrating the heat-capacity spline gives specific
  enthalpy H. Internal face advection transports mass rate times the
  upstream H. A Picard solve freezes H(T)/(T − Tref), using cp at
  coincidence. Incoming faces use the integrated H of the inlet.
  Outlet bulk temperature is the inverse of mass-weighted outgoing H.
* Each same-material thermal connection uses the sum of the two
  centroid-to-face distances divided by their respective conductivities.
  The embedded wall uses the existing phase-layer distances, separate
  water and solid conductivities and the shared triangular area.
* The solver rebuilds coefficients at each trial solution. It checks
  the scaled residual of this reassembled system against 1e−10 before
  acceptance. Relative stream mass error must be at most 1e−8. Heat and
  interface imbalances must each be at most 1e−7. A stalled solve raises
  an error. Each iteration requires a new assembly and linear solve.

## What was compared

The [report](../evidence/water_energy.json) and [checks](../tools/species_checks/test_water_energy.py)
separate quantitative comparisons from software fixtures.

1. At 19 midpoints, the largest relative error against HEOS was 0.043%
   for viscosity. Enthalpy increments differed by less than 0.00017%.
   The second formulation, IF97, gave a maximum relative difference
   below 0.053% across all quantities. Both use the same software package.
2. A single axial cell contains two fluid layers and a solid slab. With
   linear k and cp, a separate two-variable calculation uses the exact
   quadratic enthalpy and the series thermal resistance at the outlet
   temperatures. The two outlet temperatures agreed within 3e−10 K.
   This verifies the discrete balances.
3. The curved fixture contains two extruded circular passages on a
   10 × 14 × 10 grid with a 1 mm step. Prescribed volume fluxes are
   proportional to local apertures. Mass flows are 12 and 9.6 mg/s.
   The original solve gave 1.10428 W. Constant-property replay through
   the optional path agreed within 6e−14 K. With the water table, duty
   reached 1.11951 W in five iterations. Sparse direct and iterative
   temperatures agreed within 2e−11 K. The test includes a separate
   reversal on one stream face. The duty change is specific to this
   imposed flow and geometry.
4. An out-of-range inlet and an intentionally insufficient iteration
   budget remain recorded as rejections. The checks also cover leakage,
   nonconservative fluxes and extra interface resistance.

No full exchanger run, physical validation, grid-independence result or
variable-density flow claim follows from these tests.

## Reproduce

Use a fresh checkout with the [core dependencies](EXTENSIONS.md) and new
output paths. The last command is optional and uses CoolProp 8.1.0.

```sh
python tools/check_extensions.py --compiler gfortran
python -m unittest tools.species_checks.test_water_energy
python -m tools.species_checks.water_energy --out runs/water_energy.json
python -m tools.species_checks.water_table --out runs/table_check.json
```
