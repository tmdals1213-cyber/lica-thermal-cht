# Separating near-wall shear from motion of a contact line

A liquid can move away from the wall while its contact circle stays fixed.
The optional [depth estimator](../lica_thermal/vof_depth.py) uses liquid
volume changes in several cell layers to estimate motion at the wall.
The [original](FOOTPRINT.md) and [paired](CURVED_CONTACT.md) estimators
remain available and unchanged.

## Prescribed motion with an independent speed reference

A sphere of radius R = 6.25 mm intersects a spherical support of radius
W = 32 mm at 90 degrees. The distance between centers is
`L = sqrt(W² + R²)`. In support-centered coordinates the current liquid
center is (0, L, 0). The preceding shape follows from rotating each
spherical shell of radius r by an angle

```
theta(r) = −dt [U + G (r − W)] / W
```

about the Z axis using the convention that the liquid center direction
on that shell is `(sin(theta), cos(theta), 0)`. The inverse twist is a
volume-preserving map on the smooth exterior domain. The angular shift
is constant on each shell. At the wall the shear term vanishes. At
current ring azimuth phi the exact outward speed is `U cos(phi)`.
For U = 0 the circle stays fixed, including when G is nonzero.

The [reference generator](../tools/vof_checks/wall_shear.py) uses a
5 ms interval. It obtains old vertical intervals by locating the minimum
and both roots of the rotated sphere equation at each horizontal
quadrature point. It checks the stationary condition and the residual
and derivative direction at each root. Integration clips liquid columns
against the grid's triangular support. The current fraction uses the
[ball initializer](CONTACT_STEP.md). The speed estimator receives only
the two fields, elapsed time and mesh geometry.

### Mean absolute speed error in mm/s

All rows below use G = 20 per second and 48 Gauss points per horizontal
axis per cell. n is the number of cells across 24 mm. Each current
crossing receives equal weight. These errors include geometry and
initialization effects as well as finite-time differencing.

| n | U (mm/s) | Original | Paired | Depth |
|---|---|---|---|---|
| 24 | 0 | 1.523 | 1.535 | 0.129 |
| 32 | 0 | 4.387 | 4.839 | 0.045 |
| 48 | 0 | 1.559 | 1.576 | 0.051 |
| 24 | 10 | 1.483 | 1.508 | 0.157 |
| 32 | 10 | 3.477 | 4.899 | 0.073 |
| 48 | 10 | 1.553 | 1.607 | 0.062 |

The [full report](../evidence/wall_shear.json) includes opposite shear,
reversed motion and longer displacements. All 12 cases at 0 or ±10 mm/s
completed. Of six larger displacements, three were rejected. At n = 32
the 0.3 and 0.5 cell fits were ill-conditioned. At n = 48 and 0.5 cell
the depth or bracketing samples were insufficient. No fallback result
replaces a rejected sample.

### Geometry and quadrature limits

* The represented current volume exceeds the smooth sphere-minus-lens
  volume by 0.101%, 0.057% and 0.025% for n = 24, 32 and 48. The relative
  volume differences between the two prescribed snapshots are below
  1e−5 across the 18 cases. This compares initializations only.
* At n = 32, quadrature orders 24, 48 and 96 give pinned errors of
  0.090, 0.045 and 0.047 mm/s. With U = 10 mm/s the corresponding errors
  are 0.128, 0.073 and 0.081 mm/s. Under rigid rotation the normalized
  volume L1 difference against direct ball integration drops from
  7.14e−5 to 4.22e−6. A nonzero sampling error remains.
* For pinned **planar** shear at n = 32 the mean error is 0.183 mm/s.
  The existing two-row method gives 0.041 mm/s. The depth estimate has
  a larger peak error than the paired estimate (1.887 vs 1.609 mm/s).
  Use the dedicated planar control where applicable. No grid-independent
  accuracy or experimental validation is claimed.

## How the optional method works

```python
from lica_thermal.vof_depth import DepthFootprintAngle

wet = DepthFootprintAngle(grid, 90., speed_scale=scale, min_deg=45., max_deg=135.)
line, speed = wet.measure(previous, current, elapsed)
with wet.from_history(previous, current, elapsed):
    curvature = wet.curvature(current)
```

Use accepted histories on a fixed cubic mesh with one smooth wall,
an equilibrium angle of 90 degrees and an approximately linear speed
profile over the first few layers. The original footprint checks still
apply. The new path extrapolates to zero depth as follows.

1. For cells mixed at both times, use a cut cell's own wall patch or
   the closest patch centroid for full cells. Project the Youngs normal
   of the mean field into the wall tangent plane. With that direction
   held fixed, invert both fractions to give the signed PLIC displacement.
2. In unit-cell coordinates write the plane as `n · x = d(n)`. At fixed
   volume, the first variation integrates `delta d − delta n · x` to zero
   over the section. Hence the gradient of the unnormalized offset with
   respect to n gives the section centroid. Six offset evaluations with
   centered differences of 1e−4 estimate the centroid at the mean fraction.
   Project the distance to the patch centroid onto its wall normal.
3. Fit signed displacements in cell widths using the basis
   `1, u, u², y, uy, u²y`, where u is along the contact line and y is
   wall depth. Use samples within 3.6 cells along the line and less than
   2.3 cells deep. Weight by open volume, the smallest phase fraction
   across both snapshots and a Gaussian along the line. Divide the wall
   intercept in metres by elapsed time.
4. Require at least eight samples, two-sided support, near-wall samples
   and depth span of at least 0.75 cell. Reject deficient rank, condition
   number above 100, residuals above 0.35 cell or displacement above
   0.75 cell. Assignment by a nearby patch can fail near multiple walls.

## Functional checks

[Ten tests](../tools/vof_checks/test_wall_shear.py) include the centroid
of a known plane, exact polynomial recovery, rejection cases, planar PLIC
transport and a separate single force step with prescribed histories.
On the n = 24 pinned sphere the peak change in the target angle falls
from 7.00° to 1.13°. The maximum change in velocity from the zero-history
control falls from 4.04e−5 to 6.60e−6 m/s. This uses a 10 µs momentum
step from rest. Long-time coupling, moving walls, microscopic slip,
material calibration and actual coating performance remain open.

## Reproduce

Use a fresh checkout, the [core dependencies](EXTENSIONS.md) and a new
report path. The report records numerical rejections without changing
their criteria.

```sh
python tools/check_extensions.py --compiler gfortran
python -m unittest tools.vof_checks.test_wall_shear
python -m tools.vof_checks.wall_shear --out runs/wall_shear.json
```
