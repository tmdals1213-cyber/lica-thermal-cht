# Two water passages separated by a conducting cylinder

[Reproducible comparisons](../evidence/water_cylwall.json) cover an optional
steady section in `lica_thermal.water_cylwall`. The two interface temperatures
are unknowns. Only the innermost and outermost boundaries have prescribed
temperatures. Heat crosses the solid wall by conduction, with perfect thermal
contact on both sides. The water streams have independent pressure gradients.

## What the section measures

The four radii are 0.40, 0.75, 1.05 and 1.40 mm. Two fully developed laminar
streams carry 0.10 and 0.15 g/s in radial order. Each mass rate is divided by
995.7 kg/m³ to prescribe a volume rate. The cuts are extruded along the axis.
Each wet aperture carries the same volume at its inlet and outlet. Transverse
mass flux and velocity at the walls vanish.

Water conductivity is 0.6144 W/(m K). Only viscosity varies with temperature.
The water table at 0.2 MPa absolute uses monotone cubic interpolation between
5 and 100 °C. The pressure loss over 100 mm is the computed gradient times
0.1 m. It does not modify the property pressure. In the frozen control only,
the viscosity is evaluated at 50 °C in both passages.

The transverse temperature field sets viscosity and thus velocity. Axial
temperature gradients and viscous heating vanish in this limit. The specified
boundaries supply and remove the heat. There is no net stream enthalpy change.
The test cannot establish exchanger duty, outlet temperatures, developing
flow, variable-density pressure correction or transient stability.

## Independent solution

For layers $i=0,1,2$ with radii $r_i,r_{i+1}$ and conductivities $k_i$,

$$
R'_i=\frac{\log(r_{i+1}/r_i)}{2\pi k_i},\qquad
Q'=\frac{T_0-T_3}{\sum_i R'_i},\qquad
T_{i+1}=T_i-Q'R'_i .
$$

Positive heat travels toward larger radius. The same heat rate per metre
crosses each interface. Mean heat flux $Q'/(2\pi r_i)$ decreases in magnitude
as circumference increases. The [annular stress integral](WATER_ANNULAR_MU.md)
uses the logarithmic temperature profile in each water layer separately.
At fixed radius ratio, the pressure gradient scales with volume rate divided
by outer radius to the fourth power. Wall shear scales with the inverse cube
at fixed rate. Changing the reference quadrature from six to twelve points
per interval between table knots changes pressure and shear by less than
$9\times10^{-11}$ relatively. Both solutions use the same viscosity table.

| Boundary temperatures (°C) | Solid k (W/m K) | Viscosity | Heat (W/m) | Interface temperatures (°C) | Pressure loss (Pa, inner / outer stream) |
|---|---:|---|---:|---|---|
| 80 / 20 | 5 | local | 241.87 | 40.615 / 38.025 | 384.71 / 455.91 |
| 20 / 80 | 5 | local | −241.87 | 59.385 / 61.975 | 491.97 / 216.58 |
| 80 / 20 | 0.3 | local | 144.28 | 56.506 / 30.752 | 330.50 / 488.84 |
| 80 / 20 | 5 | frozen | 241.87 | 40.615 / 38.025 | 422.48 / 298.98 |

## Numerical comparison

Three clipped Cartesian meshes share straight interface chords. A one-to-one
match of endpoints, edge midpoints and reversed edges is required. A single
quadratic element conduction solve shares interface unknowns. The assembled
reactions on each side must cancel at every paired degree of freedom. Their
integral divided by the polygon perimeter gives the conservative mean flux.
Temperature means integrate quadratic traces by Simpson's rule. Each liquid
uses nine quadrature points per triangle for the viscosity-weighted axial
momentum equation. The unit-load solution is scaled to the specified mass
flow. The solid has a thermal matrix only.

The table gives the largest errors over four conditions, three centre shifts
in grid cells (0, 0), (0.21, 0.37), (0.5, 0.5) and both streams or interfaces
as applicable. The diameter is 2.8 mm. Temperature errors are absolute.
Flux RMS uses the length-weighted one-sided normal gradient at chord midpoints
compared with the exact circular mean. Jump RMS compares those two gradients
in a common radial direction, scaled by the same exact flux magnitude.

| Diameter / h | Heat | Interface T (K) | Mean flux | Pressure loss | Wall shear | Flux RMS | Jump RMS |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 28.37 | 0.3883% | 0.0551 | 0.3470% | 0.5214% | 0.3635% | 3.037% | 3.012% |
| 44.37 | 0.1684% | 0.0247 | 0.1515% | 0.2494% | 0.1769% | 1.053% | 1.176% |
| 64.37 | 0.0816% | 0.0117 | 0.0735% | 0.1204% | 0.0862% | 0.848% | 0.902% |

All 36 comparisons passed. Relative mass errors stayed below $5\times10^{-16}$.
Normalized thermal balance defects, including the sum of absolute paired
reaction mismatches, stayed below $8\times10^{-13}$. Local gradient jumps
remain measurable. A small global residual alone cannot certify a local flux.

Five separate stress probes record mesh failures. At 12 cells across the
diameter a diagonal can cross an entire layer. At 20 the cut interfaces do
not coincide. At 28.00000001 and 28.000001 the preliminary constant-viscosity
section failed its $10^{-9}$ normalized momentum check, with force defects
$7.44\times10^{-7}$ and $8.59\times10^{-9}$. At 28.001 the check passed.
Roundoff-sensitive probes may differ across platforms. The checks reject
unresolved cuts without removing small cells or relaxing tolerances.

## Reproduce from the repository root

```sh
python -m unittest tools.species_checks.test_water_cylwall
python -m tools.species_checks.water_cylwall --out build/cylwall_comparison.json
python tools/validation_status.py --check
```

Use a new output path each time. The JSON records signed relative errors
except for interface temperatures in K. The two shear entries for each stream
follow increasing radius. The one-sided samples are ordered by interface,
then by increasing layer index. Each sample uses its own section geometry.
