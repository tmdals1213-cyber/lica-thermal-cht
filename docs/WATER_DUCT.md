# Pressure and drag in a straight water duct

[ProjectedDuct](../lica_thermal/water_duct.py) connects the existing
[symmetric stress](../lica_thermal/vof_flow.py) to the exchanger's
[surface mass projection](../lica_thermal/gyroid_ibm.py). An optional
adapter also exercises the original LICA predictor. Both extensions
require a straight, rectangular water passage with complete Cartesian
fluid cells and a surrounding solid border. They leave the existing
gyroid predictor, projection and production defaults unchanged.

## Pressure check with the original predictor

The [native comparison](../evidence/native_duct.json) uses square water
passages of side 2 mm and length 4 mm. The mass flow is 0.4 mg/s, the
density is 995.7 kg/m³ and the constant viscosity is 0.7972 mPa s.
The bulk Reynolds number is about 0.25. The square-duct series gives a
fully developed pressure gradient of **0.56954 Pa/m**. A line fit over
the middle half of the duct, the inlet pressure multiplier divided by
length, and integrated wall drag divided by volume are separate readings.
The last uses a half-cell no-slip gradient at all four walls.

At 12 cells across the gap and a steady map increment of 0.125 ms the
three estimates were as follows. All columns have units of Pa/m.

| Stage input to the same pressure map | Interior slope | Port drop / length | Wall drag / volume |
|---|---:|---:|---:|
| Original native output | 0.68718 | 0.71575 | 0.28179 |
| Fluid increments, full end weights | 0.55470 | 0.57776 | 0.55537 |
| Fluid increments, half end weights | 0.55470 | 0.55466 | 0.55537 |

The original steady residual reached 2.9e−13 but its gradient error
against the series was 20.66%. In this full-cell duct the original
predictor updates values in the surrounding solid as well. The full
projection metric maps ghost predictor changes back onto physical
degrees of freedom. Retaining the constrained base field and applying
increments only to free faces reduced the slope error to 2.61%.
Weighting each open end face by half its Cartesian dual volume then
reduced the port versus drag discrepancy from 4.03% to 0.129%.
Neither change removes the actual wall constraint. The control isolates
these choices on an aligned duct. A general partial-aperture momentum
balance and curved wall traction remain open.

To reproduce the optional steady path, initialize the existing
`NativeGyroid` at reference dynamic viscosity divided by the fixed
density. Wrap that instance with `NativeDuctStage(native, duct, mu_ref,
mu_cells)` and pass it with `duct.op` to `gyroid_steady.solve`. Viscosity
is a fixed local-frame cell field for the duration of one steady solve.
The experimental increment includes −Δt [K(μ) − K(μ_ref)] u / (ρ h³)
on free faces. It uses the difference of two assembled stresses.
The constant part retains native ADI. The added term is explicit.
There is no time-accuracy or arbitrary-viscosity stability claim.

For water with a prescribed linear 30–90 °C profile in y, the 12-cell
adapter gave 0.33088 Pa/m against 0.34011 Pa/m from the independent
sine reference, a 2.72% error. Reducing the steady map increment from
0.5 to 0.125 ms reduced the difference to the **same-grid** Stokes
gradient from 0.219% to 0.0547%. The native comparison uses 4, 8 and
12 cells per side, four stage variants and two increments. It records
a SciPy scalar-division warning in the nonlinear stopping check.
The solver separately reevaluates the final fixed-point residual.
All 24 runs passed that 1e−7 test and the original mass and ghost checks.
These checks alone do not establish pressure accuracy in a heat exchanger.

## Independent Stokes reference

The [reference runs](../evidence/water_duct.json) use a 1 mm length.
Fully developed flow in this straight duct has zero convective
acceleration. The imposed mass rate sets the drive through the pressure
multiplier. The transverse velocity vanishes at the two port planes.
Side walls have no slip. The stress assembly reflects transverse velocity
oddly in zero-volume padding at each port. This retains half the shear
weight there. Local water viscosity is evaluated at each fluid cell.
The pressure operator enforces flux continuity on the original faces.

The viscous force is −K u with K = Dᵀ W D, including normal and shear
strains. Inject the integrated force once on free faces. GMRES solves the
steady fixed point of predictor and projection, removing the affine inlet
lift in each matrix-vector product. Recheck K u = Bᵀ p with the returned
pressure including inlet drive, and B u equal to the prescribed flux
constraints. Check pressure work against uᵀ K u, pressure force against
wall drag and the outlet against inlet mass. Reject any of these relative
defects above 1e−8 or a fixed-point velocity defect above 1e−10 of bulk
speed. A separate small simultaneous velocity-pressure solve uses the
same discrete K and B for a viscosity field varying in x, y and z.
Its pressure and velocity differences were below 4e−11 of the pressure
drop and bulk speed respectively. This is an algebraic comparison.

For the continuum cross-section reference, use the square-duct series
at constant viscosity. For μ(y), expand axial speed on the unit square
in sine modes in y. Integrate the stiffness and mass matrices weighted by
μ using Gauss quadrature split at spline knots. Diagonalize the matrix
pair. For each eigenvalue λ the unit-load solution of −v″+λv=1 with
zero endpoints has integral (1−2 tanh(√λ/2)/√λ)/λ in z. Weight by
the squared projection of the constant load and sum for conductance.
The 128- and 192-mode water gradients agree within 2e−7 relative.
The 128-mode constant-water check agrees with the series within 2e−7.

| Cells per side | Constant μ slope error | Prescribed μ(y) slope error |
|---:|---:|---:|
| 6 | 9.325% | 9.600% |
| 12 | 2.578% | 2.663% |
| 24 | 0.663% | 0.686% |

## Temperature feedback fixture

```python
from lica_thermal.water_duct import solve_ducts
from tools.species_checks.water_duct import Squares

g = Squares(4, 7, twin=True)
T, flows, report = solve_ducts(g, 353.15, 298.15, (4.e-7, 3.2e-7))
```

The [two-stream test](../tools/species_checks/test_water_duct.py) uses
the projected Stokes solve for each stream. Both mass rates stay fixed.
Each tuple in `flows` holds velocity, integrated volume flux in m³/s,
pressure and checks in that stream's inlet frame. The cold temperatures
are reflected in x when updating viscosity. Pass both projected fluxes
to the original [enthalpy and conductivity solve](WATER_ENERGY.md).
Use the same constant density throughout and the single-phase water table
at 0.2 MPa absolute. The pressure drop does not change table pressure.
Every iteration checks both port masses, interface transfer and total
heat balance. At the returned temperature require both the viscosity
change and reassembled momentum defect to be at most 1e−8.

On this coarse fixture the hot and cold drops went from 0.724 and
1.456 mPa at inlet viscosities to 1.001 and 0.834 mPa in five iterations.
The duty remained about 0.04047 W. The record includes the rejected
one-iteration run and a rejected partial cell. Momentum advection,
density feedback, curved cuts and turbulent transport are outside this
fixture. It does not estimate cooling-system performance.

## Reproduction

Use the [core environment](EXTENSIONS.md) and fresh output paths.

```sh
python -m unittest tools.species_checks.test_water_duct
python -m tools.species_checks.water_duct --out runs/duct.json
python tools/validation_status.py --check
```

The separate [native diagnostic](../tools/species_checks/native_duct.py)
requires a licensed original LICA source tree and gfortran. Supply the
directory containing src and an absolute compiler path. The example
selects one thread. Keep the build tree and original sources local.

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m tools.species_checks.native_duct --source "$LICA_ROOT" --compiler "$FC" --out runs/native_duct
```
