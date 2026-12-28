# Mass conservation in a heated laminar line

This optional check couples the native LICA pressure correction to the
existing water law. It tests the difference between specifying inlet
volume and specifying mass, then checks thermal expansion through the
line. The example represents a circular 0.5 mm diameter, 100 mm long tube
receiving a uniform +1 W or −1 W. The streams are independent. No
inter-stream heat rate or wall temperature is predicted.

## Model and checks

The axial grid has one degree of freedom per cross section. The transverse
dimensions passed to the native solver are a square of the same area A as
the tube. They only set the pressure-control volume. A locally parabolic
closure supplies drag and momentum flux. With G = ṁ/A, the pressure loss
over a dual segment of length ds is

    Δp = 32 μ G ds / (ρ D²) + (4/3) G² Δ(1/ρ).

The first term uses the bulk properties at the midpoint enthalpy and
the second uses the two end densities. Both port segments have half
length. The boundary conditions impose inlet mass flux and zero gauge
outlet pressure. Inlet pressure includes the inlet half-segment loss.
The peak bulk Reynolds number in the water comparison is below 29.

The line uses [WaterLaw](WATER_ENERGY.md) at a reference absolute
pressure of 0.2 MPa over 5–100 °C. The flow controller accepts either
ṁ or inlet Q. For Q it uses ṁ = ρ(Tin) Q once. The optional fixed-density
mode instead uses the selected constant at both ports and throughout
the line. Both modes update viscosity and integrate cp(T). Volume
flow at every face follows from ṁ / ρ(T). Density storage is zero for
a steady flow even with an axial density gradient.

1. Begin with inlet properties. Subtract the segment loss per length
   times a pseudo-time increment from the trial axial mass flux density.
   Hold the inlet face fixed. Apply TransientMassProjection with equal
   old and new local densities. Its pressure gradient corrects the mass
   flux. The increment is a scaling parameter with no physical time history.
2. At each axial face divide the cumulative prescribed heat by the corrected
   mass rate to get specific enthalpy relative to the inlet. Invert the
   integrated cp spline. Use the same projected mass fluxes and updated
   properties for the momentum audit. Reject leakage, nonconservative mass,
   energy imbalance or an unresolved pressure difference. The momentum
   norm is the largest segment defect divided by the largest refreshed
   absolute segment loss. The inlet half segment is reconstructed.
3. Repeat the pressure solve as needed. For the stated mass and heat
   inputs the steady bulk enthalpy is already fixed by conservation.
   The thermal field changes the required pressure. There is no pump
   curve feedback or unconstrained flow-rate prediction.

## Reference results

[Machine-readable results](../evidence/water_massline.json) include all
24 water cases. The reference integrates cp and cp μ/ρ in temperature
with Gauss–Kronrod quadrature split at each knot. It solves the endpoint
energy equation independently, sharing the input property interpolants.
A second test has linear density, constant viscosity and constant cp.
Its integrated friction uses the exact spatial mean specific volume
expressed as ln(ρin/ρout)/(ρin−ρout), the reciprocal of the logarithmic
mean density.

| Inlet and control | ṁ (mg/s) | Q in → out (µL/s) | Outlet °C | Reference loss (Pa) |
|---|---:|---:|---:|---:|
| 20 °C, fixed mass | 4.0000 | 4.0070 → 4.1153 | 79.754 | 155.182 |
| 80 °C, fixed mass | 4.0000 | 4.1159 → 4.0072 | 20.247 | 154.467 |
| 20 °C, fixed inlet volume | 3.9930 | 4.0000 → 4.1084 | 79.858 | 154.806 |
| 80 °C, fixed inlet volume | 3.8873 | 4.0000 → 3.8930 | 18.515 | 153.159 |
| 20 °C, fixed mass and 995.7 kg/m³ | 4.0000 | 4.0173 → 4.0173 | 79.754 | 154.169 |
| 80 °C, fixed mass and 995.7 kg/m³ | 4.0000 | 4.0173 → 4.0173 | 20.247 | 153.472 |

If the first two cases were forced to discharge the inlet volume at the
computed outlet density, the implied outlet mass errors would be −2.631%
and +2.713%. These are counterfactual errors. The projected relative mass
defect stayed below 9×10⁻¹⁵ and the maximum cell energy imbalance below
1.1×10⁻¹⁵ W. Across the six cases the largest absolute relative pressure
errors at 8, 16, 32 and 64 cells were 0.12221%, 0.03303%, 0.00858% and
0.00219%. The logarithmic case reached 1.8×10⁻⁷ relative error at 64 cells.

Restricting the heated 4 mg/s solve to one pass left a 65.617% refreshed
momentum residual on 32 cells. The check rejected that pass, the out-of-table
load and ambiguous input controls. Two passes sufficed for each water
comparison. Regression fixtures inject a mass leak and a pressure bias
and check pseudo-time scaling from 0.1 to 2 ms.

This is a reduced steady bulk balance with prescribed heat. It omits
radial property gradients, entrance effects, axial conduction, viscous
heating and kinetic energy in the thermal balance. It does not validate
variable-density 3D cut cells, transient density storage, or exchanger
performance. The [radial study](WATER_DISSIPATION.md) tests a different
limit. Production solvers are unchanged.

Run the [core build](EXTENSIONS.md) once in a fresh checkout, then use
an unused report path.

```sh
python -m unittest tools.species_checks.test_water_massline
python -m tools.species_checks.water_massline --out runs/water_massline.json
```
