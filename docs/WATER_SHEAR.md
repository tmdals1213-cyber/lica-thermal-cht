# Temperature, viscosity and flow between parallel plates

The optional [plate solver](../lica_thermal/water_shear.py) recomputes a
steady, fully developed laminar velocity profile for each fluid and feeds
both flux fields into the existing [cut-cell energy system](WATER_ENERGY.md).
It is restricted to straight planar passages. Native gyroid momentum,
pressure correction, IBM wall stresses and production results are unchanged.

```python
from lica_thermal.water_shear import solve_plates
from tools.species_checks.water_shear import Plates

g = Plates()
T, volume_flux, result = solve_plates(g, 363.15, 303.15, drive_Pa_m=(5., 7.))
T2, flux2, fixed = solve_plates(g, 363.15, 303.15, mass_kg_s=(2.e-6, 1.6e-6))
```

## Closure and balances

Supply one pair of positive pressure gradients G = −dp/dx along the two
streams or one pair of positive mass rates. Hot water flows towards +x
and cold towards −x. Returned fluxes are local inlet-to-outlet volumes
in m³/s. The existing assembly reflects the cold field. Density is fixed
at 995.7 kg/m³ in momentum-to-flow conversion and enthalpy transport.
The [water table](../lica_thermal/water_200kPa.json) is evaluated at a
reference pressure of 0.2 MPa absolute throughout. Local temperature sets
k and the integral of cp. Density from that table is diagnostic.

For each fluid row take the mean of **local dynamic viscosities** over x
and z. Area is constant along x. This approximation keeps transverse
gradients and removes axial changes of the velocity profile. Integrate
dτ/dy = −G across each row of actual fluid width d, including partial
wall rows. A common face traction is the velocity jump divided by
d_left/(2 μ_left) + d_right/(2 μ_right). Each stationary wall uses a
single half-row resistance. Solve the tridiagonal system at unit G.
Scale by the prescribed G or by the target rate divided by the unit
response. The pressure drop is G times the modeled length.

Check the pressure work per unit plan area against the sum of traction
times velocity jump. Use the identical face flux in every axial plane.
Both ports must match the momentum mass rate within 1e−10 relative.
Recompute viscosity from the solved temperatures and test the old
profile against the refreshed stresses. Require a relative viscosity
change and a maximum cell force imbalance divided by G times the gap
of at most 1e−9. The energy solve retains its 1e−10 scaled residual
and 1e−7 global and interface heat balance limits on every outer step.
There is no resolved pressure field, viscous heating, spanwise drag,
inlet development, cross-flow or variable-density continuity.

## Independent checks

See the [numerical record](../evidence/water_shear.json) and
[reference implementation](../tools/species_checks/water_shear.py).

* In a 2 mm gap at G = 15 Pa/m, prescribe T from 30 to 90 °C across
  the gap. Independently integrate 1/μ and y/μ by Gauss quadrature
  split at table knots. The lower stress equals G times the ratio of
  those first and zeroth moments. Integrate (τ_lower − G y)/μ for u
  and weight by the remaining gap for the flow per span. From 16 to
  128 rows the relative velocity L2 error falls from 0.6003% to
  0.00938%. The final flow error is 0.01343%. Peak absolute traction
  error divided by G times gap is 4.43e−6.
* A second reference switches viscosity from 0.3 to 1.2 mPa s at
  mid-gap. At 128 rows the relative velocity error is 0.01325%.
  The shared traction matches the quadrature to within 2e−14 of
  the total applied force per area. A uniform 32-row smooth case
  also agrees with the restriction of the existing staggered
  [symmetric stress operator](../lica_thermal/vof_flow.py) to u(y)
  within 3e−14 of peak speed.
* Independently exercise that full Cartesian stress operator on a
  free-slip cube [0, π]³. For cyclic coordinates (i,j,k), prescribe
  u_i = 2 sin(x_i) cos(2 x_j) − cos(x_k) sin(2 x_i) and
  μ = 0.001 (1 + 0.18 cos x + 0.12 cos y + 0.09 cos z).
  Compare the integrated force per volume on staggered faces with
  −5 μ u + (∇u + ∇uᵀ) ∇μ. The relative L2 errors at 5³, 10³ and
  20³ are 10.93%, 2.85% and 0.72%. Dropping the viscosity-gradient
  term in the **continuum** expression gives a 5.74% difference in
  this example. This is a stress comparison on uncut cells. No
  projection, pressure boundary or curved wall is tested here.

## Coupling fixtures and numerical failures

Two outer water layers are 4.4 and 4.1 cells thick. A steel sheet
separates them. The grid is 16 × 11 × 1 with spacing 0.4 mm. Each
reported mass rate and duty is for that 0.4 mm span of wide plates.
With fixed gradients of 5 and 7 Pa/m, the hot and cold rates move from
3.154 and 1.435 mg/s using inlet viscosities to 2.855 and 1.720 mg/s
after ten outer iterations. Duty moves from 0.08103 to 0.08323 W.
At fixed mass rates of 2 and 1.6 mg/s, pressure drops are 0.02282
and 0.04179 Pa after seven iterations. Replaying the pressure case by
its final mass rates recovers both drives within 2e−9 relative.

These checks establish the feedback and conservation behavior on a
coarse fixture. They give no performance estimate for an exchanger.
The [tests](../tools/species_checks/test_water_shear.py) also exercise
constant properties, geometry rejection, shared face flux and a forced
outer iteration limit. The first pressure-controlled energy solve with
all cells initialized at the midpoint overshot the hot inlet by 0.0624 K.
The old initialization still rejects this case. The plate path sets
`start_at_inlets=True` in [water_cht.solve](../lica_thermal/water_cht.py)
to initialize each fluid's enthalpy secant at its inlet. At the same
flux the first converged energy solution spans 303.1843 to 363.1487 K.
No temperature clipping or tolerance changes were used. The earlier
[water energy record](../evidence/water_energy.json) retains the source
hashes from revision 82dbdd2.

## Replay

Use new output paths and the [core dependencies](EXTENSIONS.md).

```sh
python -m unittest tools.species_checks.test_water_shear tools.species_checks.test_water_energy
python -m tools.species_checks.water_shear --out runs/water_shear.json
python tools/validation_status.py --check
```
