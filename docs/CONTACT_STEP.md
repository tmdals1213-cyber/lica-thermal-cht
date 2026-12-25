# Small translations of a spherical drop

The speed obtained from two VOF fields can be very sensitive to how
those fields were initialized. For a prescribed 0.005-cell translation
on the 32-cell plane, changing only the sphere volume calculation
reduced mean speed error from 24.93% to 0.56% of the imposed speed.
The wall contact estimator, PLIC kernel and time step were unchanged.

## Optional initialization

```python
from lica_thermal.vof_ball import sphere_fraction
from lica_thermal.vof_footprint import FootprintAngle

previous, log0 = sphere_fraction(grid, previous_center, radius)
alpha, log1 = sphere_fraction(grid, center, radius)
wet = FootprintAngle(grid, 90., speed_scale=.02, min_deg=45., max_deg=135.)
line, speed = wet.measure(previous, alpha, elapsed)
```

Centers and radii are in metres relative to the grid's lower corner.
The ball is truncated by the box and the immersed solid. Each fraction
is relative to **open cell volume**. A positive level means fluid.
The field is also a direct initial condition for `grid.advance` or
`ClosedTwoPhase.advance`. For evolving flow, initialize once and use
accepted solver fields for subsequent [history](FOOTPRINT.md).
Recreating the prescribed sphere at every time is only a reference
experiment. The time integrator and the previous column sampler keep
their existing behavior.

## Integrating a sphere over a cut cell

Translate to the center and scale lengths by the sphere radius. The
vector field F(x) = x / (3 max(1, |x|³)) is continuous across the unit
sphere. Its divergence equals one inside and zero outside. Integrating
the outward flux over the open cell boundary therefore gives the
overlap volume in radius units.

- Full Cartesian faces are rectangles. Cut faces use the same diagonal
  and linear edge intersections as the VOF grid. Six tetrahedra supply
  the internal wall triangles with normals pointing out of fluid.
- On each oriented polygon, use the projection of the sphere center
  onto the face plane as a fan origin. Split each directed edge at its
  sphere intersections. Inside the disk, the contribution is the
  signed plane distance times the oriented triangle area divided by 3.
- Outside the disk, the inverse-square field contributes the fan's
  signed solid angle divided by 3. For an intersecting plane, replace
  the inner circular sector with the linear field's integral. With
  absolute plane distance z and oriented sector angle φ, subtract
  φ (1 − z)² (2 + z) / 6 for z < 1 before applying the plane sign.
  Sum all faces, then multiply by the radius cubed.

A ball can cut the Cartesian box and still cover all or none of its
open part. The code checks all positive vertices and cut-edge crossings.
It certifies inclusion by convexity and exclusion by a separating plane.
Ambiguous cases use the face integral. Fractions outside [0, 1] by more
than 10⁻⁹ fail. Smaller repairs are counted and reported in volume
and fraction units.

## Independent volume checks

For an oblique plane at distance R cos θ from the center, the cap
height is H = R (1 − cos θ). The exact volume is π H² (R − H/3).
The checks use unequal grid spacings and both sides of the plane. For
the nine completed pairs, total relative error was below 10⁻¹⁴.
The sum of the complementary volumes agreed with the whole ball to
within 10⁻¹⁴ of a box volume in every cell.

**One grid construction failed.** At the original 90° plane, a nodal
level was within 3 × 10⁻¹⁹ m of zero. The existing PLIC grid check
rejected the input before initialization. A separate set shifted the
plane and center 41 µm along X and completed at 40°, 70°, 90°, 110°
and 140°. The original rejection remains in the data.

The raw face sum also exceeded the fraction tolerance in five tiny
cuts across two spherical-support checks. Classifying pure regions
first resolved all five. The largest remaining correction across these
two cases was below 1.3 × 10⁻¹³ of open volume. The checks retain both
the raw and screened outcomes.

A second integration on a horizontal plane computes disk/rectangle
areas from circular segments, then integrates along the vertical axis.
Intervals split at edge and corner tangencies. Peak fraction difference
from the boundary integral was below 6 × 10⁻¹² for the six planar
motion pairs. On the spherical support, the volume exceeds the exact
smooth-sphere lens reference by 0.101%, 0.057% and 0.025% on the
24, 32 and 48 grids. The support itself is triangulated.

## Motion comparisons

The reference speed is U cos φ at each current crossing azimuth φ,
with U = 10 mm/s. Errors are unweighted mean absolute differences
divided by U. The original input uses 32 Gauss points per horizontal
axis and integrates the liquid height above the wall. The new input
uses the same ball and the same cut geometry.

| Plane grid width | 0.005 cell, original | 0.005 cell, new | 0.1 cell, original | 0.1 cell, new |
|---|---:|---:|---:|---:|
| 24 | 4.55% | 0.89% | 1.04% | 1.09% |
| 32 | 24.93% | 0.56% | 1.69% | 0.70% |
| 48 | 11.89% | 0.32% | 0.80% | 0.36% |

On the 32-cell plane at 0.005 cell, the peak error fell from 118.62%
to 1.40% of U. Four targets hit the imposed angle limits with the old
input and none with the new input. The small worsening on the coarsest
grid at 0.1 cell illustrates the residual reconstruction error.

### Remaining dependence on wall position

The 32-cell sphere still gives a mean error of 7.62% for 0.1 cell of
rotation. Of 68 crossings, the 24 in newly occupied cells averaged
16.65% error. The other 44 averaged 2.69%. Moving the support and
drop together along Y changes the cuts while retaining the relative
physical motion.

| Vertical shift in cells | New crossing cells | Mean error |
|---:|---:|---:|
| −0.15 | 2 | 0.55% |
| −0.05 | 2 | 0.63% |
| 0 | 24 | 7.62% |
| +0.05 | 6 | 1.00% |
| +0.15 | 4 | 0.86% |

This sensitivity survives improved initialization. The comparison does
not isolate the effects of the local wall normal, contact detection
and changes of the fit stencil from one another.

### Time-window check with actual VOF transport

A prescribed uniform face velocity advects the initialized cap for 12
steps and reverses for 12 steps. The 32-cell grid has 0.005 cell of
travel per step and a fixed 90° condition. At the first reversed step,
four- and eight-step differences still gave the old direction at all
68 crossings. The one-step difference got every sign right over 24
steps. Its largest step-mean error was below 0.58% of U. The largest
absolute liquid volume defect was below 1.1 × 10⁻²² m³. The solver
keeps a single interval by default. This test prescribes velocity and
does not validate momentum feedback, contact-angle kinetics, or a
material-specific coating process.

After the [core build](EXTENSIONS.md), write to an unused file.

```sh
python -m unittest tools.vof_checks.test_contact_step
python -m tools.vof_checks.contact_step --out runs/contact_step.json
```

[Initializer](../lica_thermal/vof_ball.py) ·
[Reference generation](../tools/vof_checks/contact_step.py) ·
[Checks](../tools/vof_checks/test_contact_step.py) ·
[Values and source hashes](../evidence/contact_step.json)
