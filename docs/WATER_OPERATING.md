# Pressure-controlled flow in a heated or cooled tube

For fixed inlet and outlet pressures, temperature changes viscosity and
density, which change flow and thus heat input per kilogram. This optional
steady check asks when two mass rates can fit the same imposed drop. It
also shows how a coarse grid can add or lose a crossing even with an
accurate pressure solve.

## Model

[pressure_line](../lica_thermal/water_operating.py) wraps the existing
[bulk water line](WATER_MASSLINE.md). The outlet is the pressure datum.
The imposed static pressure difference determines positive mass flow
through a circular tube of length 100 mm and diameter 0.5 mm. The heat
rate is uniform per unit length. Positive heat enters the fluid.

At each trial mass rate the native projection corrects the face mass
fluxes using equal old and new densities in the steady limit. Those fluxes
carry the integrated enthalpy and enter the momentum audit. The two
half-segments at the ports are included. With area A, mass flux G and
specific volume v, the discretized pressure loss sums

    32 G (μ v)mid Δx / D² + (4/3) G² Δv.

Viscosity and density are evaluated at midpoint bulk enthalpy for drag,
and density at both segment ends for acceleration. The same 0.2 MPa
water table covers 5–100 °C. In the fixed-density comparison, 995.7 kg/m³
replaces density everywhere, including both ports. Viscosity and heat
capacity still vary with temperature. The inlet volume rate can therefore
differ between the fixed- and variable-density runs.

A bracketed scalar solve uses the projected inlet pressure minus the
target drop. It repeats the final trial and checks the pressure error
against 10⁻¹⁰ times the prescribed drop. Each inner solution must pass
the previous mass, energy and refreshed momentum checks. The entire
user-supplied mass interval must stay inside the enthalpy range. Each
call targets one crossing. Equal signs at the endpoints cannot exclude
a pair of roots or a tangent root.

## Independent comparisons

The [reference](../tools/species_checks/water_operating.py) varies the
outlet temperature instead of the inlet mass rate. With signed integrals
from inlet to outlet it uses

    H = ∫ cp dT
    ṁ = heat rate / H
    mean kinematic viscosity = ∫ (μ/ρ) cp dT / H
    Δp = 32 L (ṁ/A) mean kinematic viscosity / D² + (4/3) (ṁ/A)² (vout − vin).

Gauss–Legendre integration is split at the property knots. The calculations
share the property interpolants and bulk closure. The reference uses no
spatial pressure grid, native projection, enthalpy primitive or temperature
inversion. Changing from 16 to 8 points per subinterval changed reference
mass rates by less than 10⁻¹³ relative. As an additional analytic check,
a linear viscosity law with constant density and heat capacity gives
2.240777 mg/s at 120 Pa and +0.4 W. Holding viscosity at its inlet value
gives 1.840777 mg/s. An initial 3–6 mg/s bracket missed that analytic root.
The corrected test uses 2–6 mg/s.

[Recorded results](../evidence/water_operating.json) for the 128-cell grid
use the same geometry and ±1 W heat load. The first four cases use 155 Pa.

| Inlet, control | Reference mg/s | Computed mg/s | In → out µL/s | Computed outlet °C |
|---|---:|---:|---:|---:|
| 20 °C, heating | 3.996621 | 3.996635 | 4.0036 → 4.1119 | 79.804 |
| 80 °C, cooling | 4.042898 | 4.042958 | 4.1601 → 4.0508 | 20.882 |
| 20 °C, fixed density | 4.015433 | 4.015447 | 4.0328 → 4.0328 | 79.524 |
| 80 °C, fixed density | 4.125569 | 4.125625 | 4.1434 → 4.1434 | 22.067 |
| 80 °C, cooling at 149.70 Pa, lower flow | 3.240882 | 3.240315 | 3.3342 → 3.2404 | 6.262 |
| 80 °C, cooling at 149.70 Pa, higher flow | 3.411359 | 3.411878 | 3.5108 → 3.4127 | 9.958 |

## Two crossings and numerical failures

Reducing the flow removes more heat per kilogram. At sufficiently low
outlet temperature the rise in viscosity offsets the lower mass flux.
For 80 °C inlet and −1 W the independent curve has a local minimum of
149.58772 Pa near 3.32384 mg/s and 8.108 °C outlet, found by minimizing
over 5–20 °C outlet. At 149.70 Pa the two reference outlet temperatures
are 6.275 and 9.948 °C. Separate brackets of 3.19–3.325 and 3.325–3.7 mg/s
resolve both on the finer grids. The 3.19–5 mg/s interval has the same
sign at both ends on 64 cells.

| Axial cells | Lower flow error at 149.70 Pa | Higher flow error | Crossings found at 149.55 Pa in the two brackets |
|---:|---:|---:|---:|
| 8 | no bracket | +2.229% | 1 |
| 16 | −0.904% | +0.776% | 2 |
| 32 | −0.259% | +0.226% | 0 |
| 64 | −0.069% | +0.060% | 0 |
| 128 | −0.018% | +0.015% | 0 |

At 149.55 Pa, below the reference minimum, the 16-cell solve returns
3.26692 and 3.37684 mg/s. Both are discretization artifacts in the
tested region. Conversely, 8 cells miss the lower crossing at 149.70 Pa.
Across the 29 accepted grid cases at 155 and 149.70 Pa, peak Reynolds
number stayed below 30, relative mass error below 4.1×10⁻¹⁴, maximum
cell heat imbalance below 1.2×10⁻¹⁵ W and pressure mismatch below
1.6×10⁻¹² Pa. Tiny residuals alone do not identify the correct branches.
One momentum pass left a 75.04% refreshed defect in the lower-flow test.
One outer iteration and a bracket extending below the liquid temperature
range were also rejected.

This is a steady, locally developed, one-dimensional laminar closure.
It cannot establish dynamic stability, flow selection, measured device
performance or three-dimensional heat transfer. Heat duty is prescribed.
The bulk model omits radial structure, entry effects, viscous heating,
axial conduction and kinetic energy in the thermal balance. A coupled
wall or a second stream may change the pressure curve.

Run the [core build](EXTENSIONS.md) from a clean checkout before the
following checks. Choose a new report path.

```sh
python -m unittest tools.species_checks.test_water_operating
python -m tools.species_checks.water_operating --out runs/water_operating.json
```
