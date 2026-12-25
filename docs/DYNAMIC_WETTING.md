# Wall-relative contact angle on immersed surfaces

A translating finite drop can advance on one side and recede on the
other. The optional [dynamic law](../lica_thermal/vof_dynamic.py)
assigns a local angle to each resolved contact cell. The same rotated
normal enters geometric liquid transport, curvature and the capillary
pressure and momentum update. The existing constant-angle class remains
the default choice for a prescribed angle. A fully covered film has no
contact line and uses a [different reconstruction](WETTED_FILM.md).

## Assumption and sign

Let w point from solid to fluid and n from liquid to gas. Project n
onto the wall and normalize to obtain t, pointing out of the wet
footprint. All three directions use physical coordinates, including on
anisotropic cells. The signed speed and bounded trial law are

    U = (v_line − v_wall) · t
    cos θ = clip(cos θ₀ − U / Uₛ, cos θ_max, cos θ_min)
    n_prescribed = w cos θ + t sin θ

Positive U means advance and increases the angle measured through
liquid. Motion parallel to the line has no effect. Uₛ is a positive
speed scale. The examples use 0.02 m/s and bounds of 45° and 135° as
chosen inputs. These values have no material calibration. The model
has no contact-angle history, pinning dynamics or microscopic slip law.

## Explicit use

```python
from lica_thermal.vof_dynamic import DynamicWallAngle
from lica_thermal.vof_flow import ClosedTwoPhase

wet = DynamicWallAngle(grid, 90., speed_scale=.02, min_deg=45., max_deg=135.)
flow = ClosedTwoPhase(grid, projection, phases, [0., 0., 0.],
                      sigma=.072, wetting=wet)
with wet.motion(line_velocity, wall_velocity):
    alpha, u, p, log = flow.advance(alpha, u, dt, step=step)
```

Velocities are in m/s. Pass XYZ vectors, one vector per cut cell in
`grid.partial` mask order, or a grid array with a final XYZ dimension.
The context freezes the relative velocity through a step and clears it
on exit. The tangent follows each reconstruction. The wall velocity
input affects only the contact-angle condition. It does not move the
immersed solid or prescribe shear in the momentum equation.

When a line velocity is unavailable, a separate option estimates it
from the incoming staggered velocity field. Use this context in place
of the motion context above, once per step.

```python
with wet.from_flux(flow.flux(u)):
    alpha, u, p, log = flow.advance(alpha, u, dt, step=step)
```

Each component uses the sum of the two signed face volume rates divided
by the sum of their open areas. Pass the old solenoidal rates in m³/s
with a common positive coordinate convention. A missing aperture pair
is rejected. This explicit estimate samples near-wall fluid motion.
Actual contact-line displacement can differ, especially near a no-slip
wall or during phase change. The bounds, speed extrema and angle errors
in `wet.last` refer to the latest curvature evaluation with contact.

## Kinematic comparisons

On an inclined plane with unequal cell dimensions, the eight signed
motion cases include equal velocities, wall motion alone, common frame
shifts and both angular bounds. The maximum prescribed-angle error
was below 4 × 10⁻¹⁴ degrees. At a 90° equilibrium angle, ±0.01 m/s
gives 120° for advance and 60° for recession.

For a 90° spherical cap, the second comparison translates its circular
footprint on a plane or rotates it about the center of a spherical
support. At contact-cell center azimuth φ the ideal outward speed is
0.01 cos φ m/s in both cases. A centered difference of signed
distance checks this speed independently. The solver computes the
tangent from volume fractions and the triangulated wall. This is a
prescribed-motion snapshot, with no inferred spreading trajectory.

| Support | Grid width in cells | Contact cells | Mean absolute angle error | Maximum |
|---|---:|---:|---:|---:|
| Plane | 24 | 52 | 0.416° | 1.221° |
| Plane | 32 | 68 | 0.365° | 1.395° |
| Plane | 48 | 100 | 0.395° | 1.503° |
| Sphere | 24 | 52 | 0.554° | 1.832° |
| Sphere | 32 | 68 | 0.379° | 1.307° |
| Sphere | 48 | 100 | 0.460° | 1.390° |

All 440 samples had the expected sign. The errors include geometric
sampling and did not fall monotonically with grid refinement. The
constant 90° comparison in the data measures the difference from this
assumed speed law. It cannot establish which law fits real droplets.

## Coupled checks and limits

The 24-cell cases start from the same 90° cap and zero velocity. For
each support, static and velocity-dependent choices at 70°, 90° and
110° produced identical first-step fields. By the fourth 100 µs step
both volume fractions and velocity fields differed. The maximum
absolute liquid volume defect was below 5.3 × 10⁻²³ m³.

The nominally stationary 90° cap on the sphere also developed a
numerical velocity. At the fourth step the inferred local target
spanned 89.36° to 90.28°. This is a sensitivity to residual currents.
The tests establish the sign and solver coupling. They do not validate
the inferred line speed, an experimental angle or a product coating.

After the [core build](EXTENSIONS.md), write to a new result path.

```sh
python -m unittest tools.vof_checks.test_dynamic_wetting
python -m tools.vof_checks.dynamic_wetting --out runs/dynamic_wetting.json
```

[Reproduction](../tools/vof_checks/dynamic_wetting.py) ·
[Regression checks](../tools/vof_checks/test_dynamic_wetting.py) ·
[Values and source hashes](../evidence/dynamic_wetting.json)
