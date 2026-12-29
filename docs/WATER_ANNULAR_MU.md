# Temperature-dependent viscosity between two concentric walls

[Optional solver](../lica_thermal/water_annular_mu.py) ·
[Independent radial integral](../tools/species_checks/water_annular_mu.py) ·
[Regression tests](../tools/species_checks/test_water_annular_mu.py) ·
[Recorded results](../evidence/water_annular_mu.json)

Swapping the two wall temperatures changes the pressure drop at fixed
mass flow. For radii of 0.5 and 1 mm, the radial reference gives 129.23 Pa
with the inner wall at 80 °C and the outer wall at 20 °C. Reversing them
gives 107.08 Pa. The inner wall carries 30.89% and 46.84% of the total drag,
respectively. Either ordering gives 110.95 Pa if viscosity is evaluated
everywhere at the arithmetic mean wall temperature of 50 °C.

## What the calculation holds fixed

One fully developed laminar stream carries 0.1 g/s. Density is fixed at
995.7 kg/m³ and conductivity at 0.6144 W/(m K). The assigned mass rate
divided by density fixes the volume rate. Integrated fluxes on corresponding
axial cut apertures are identical, with zero transverse flux and zero mass
storage. The pressure gradient is the force required for this flow. Pressure
loss refers to 100 mm. No pressure correction is needed for this invariant
section. The 0.2 MPa pressure of the water property table is a separate
thermodynamic reference.

The walls have fixed temperatures along the axis. Heat crosses the fluid
between them. Net axial enthalpy change is zero. The temperature determines
viscosity through the same water interpolation as the other water checks.
There is no return coupling from velocity to temperature here, since axial
temperature gradients and viscous heating are both zero in this model.
A real exchanger adds axial variation, conduction in the separating solid
and a second stream.

## Discretization

Use an existing [quadratic clipped section](WATER_ANNULUS.md). Both
Dirichlet walls enter one conduction solve. At nine positive quadrature
points in each triangle the code interpolates the quadratic temperature,
looks up viscosity, and weights the weak symmetric stress operator. In
this section the only shear stresses carrying axial momentum are
μ ∂u/∂y and μ ∂u/∂z. The assembly retains viscosity inside the divergence.
The integrated reactions give heat into the water and drag on each wall.
A nodal and quadrature bound check rejects temperature overshoots.
The work and balance tests use a relative tolerance of 1e-9. The velocity,
pressure and fluxes returned by this function are separate from the
constant-property fields on the input section.

```python
from lica_thermal.water_annulus import AnnularSection
from lica_thermal.water_annular_mu import solve

s = AnnularSection(inner_m=0.0005, outer_m=0.001, spacing_m=0.002/32.37,
                   mass_kg_s=1.e-4, shift_cells=(0.21, 0.37), quadratic=True)
result = solve(s, inner_K=353.15, outer_K=293.15)
drop_100mm_Pa = 0.1*result["gradient_Pa_m"]
```

## Independent comparison

For radii a and b write x = log(r/a)/log(b/a). The radial solution is
T = (1−x) Ti + x To. The signed heat entering through the inner wall per
unit length is 2πk(Ti−To)/log(b/a). With G = −dp/dx along the duct, the
radial shear is G(C/r−r)/2. No slip on both walls determines C.

```text
C = ∫ r/μ dr / ∫ 1/(μr) dr
Q = (π G / 2) ∫ (C−r²)²/(μr) dr
```

All integrals run from a to b. The reference splits the interval at the
water table temperatures. Changing quadrature order from 6 to 12 changed
the reference values by less than 2.3e-10 in relative terms. The comparison
uses the same property data, so it tests discretization and coupling only.

## Resolution and failures

The table gives the maximum absolute percentage errors across three centre
translations, two temperature orderings and a frozen-viscosity control.
The shear column includes both wall means. The nodal temperature comparison
includes the geometric mismatch between straight chords and circular walls.

| Gap (mm) | Cells across gap | Pressure | Wall shear | Heat rate | Max temperature error (K) |
|---:|---:|---:|---:|---:|---:|
| 0.5 | 4.093 | 0.444 | 0.283 | 0.491 | 1.095 |
| 0.5 | 8.093 | 0.127 | 0.085 | 0.132 | 0.309 |
| 0.5 | 16.093 | 0.034 | 0.023 | 0.034 | 0.076 |
| 0.2 | 1.637 | 6.194 | 3.641 | 2.207 | 10.330 |
| 0.2 | 3.237 | 0.073 | 0.048 | 0.078 | 0.372 |
| 0.2 | 6.437 | 0.019 | 0.013 | 0.020 | 0.098 |

All 54 principal solves conserve mass to within 3e-16 relative and balance
heat to within 8e-14. The narrowest coarse cuts still have substantial
pressure and nodal temperature errors. In separate stress probes the
geometry checks rejected an unresolved gap and a near-zero triangle.
A second thin triangle produced a relative force residual of 6.84e-9
during section setup. The 1e-9 limit rejected it before the variable
viscosity step. This comparison does not establish accuracy for local
wall gradients or unsteady three-dimensional flow.

The 30 °C tabulated viscosity differs from the rounded constant used by
the original section by about 0.00248%. One regression uses the identical
constant in both solves. A second uses the table and checks the exact
proportional pressure change for uniform viscosity.

## Reproduction

Run from the public repository root with BLAS and OpenMP limited to one
thread. Choose a fresh output file.

```sh
python -B -m unittest tools.species_checks.test_water_annular_mu
python -B -m tools.species_checks.water_annular_mu --out verification/annular_mu.json
python -B tools/validation_status.py --check
```
