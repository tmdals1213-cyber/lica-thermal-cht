# Inferring contact-line speed from two VOF fields

The new option uses the change in the wetted footprint on a fixed
immersed wall. A single snapshot of nearby fluid velocity can give a
false advancing or receding signal when the fluid shears over a
stationary contact line. A single row of volume fractions can have
almost the same bias. The second row is useful in the planar shear
test below, but increases error in uniform translation.

## Using the solver

```python
from lica_thermal.vof_footprint import FootprintAngle
from lica_thermal.vof_flow import ClosedTwoPhase

wet = FootprintAngle(grid, 90., speed_scale=.02, min_deg=45., max_deg=135.)
flow = ClosedTwoPhase(grid, projection, phases, [0., 0., 0.],
                      sigma=.072, wetting=wet)
line, speed = wet.measure(previous, alpha, elapsed)
with wet.from_history(previous, alpha, elapsed):
    new_alpha, new_u, p, log = flow.advance(alpha, u, dt, step=step)
```

Use the previous **accepted** VOF field and its elapsed time in
seconds. The new step size can be different. Retain both snapshots if
the new step fails. At startup, choose a prescribed velocity with
`wet.motion(...)` or use equal snapshots for zero initial speed if the
line is stationary. Each measured speed is in m/s at `line.position`
in metres, indexed by `line.cut_ids` in the grid's partial-cell order.
Positive speed means advance. Only the normal component in the wall
plane is observable. The [angle law](DYNAMIC_WETTING.md) projects this
motion relative to any supplied wall velocity. The example scale and
angle limits are assumptions. The wall geometry stays fixed.

## Measuring motion

1. Reconstruct each snapshot at the same equilibrium angle to avoid
   feeding the unknown speed into the measurement. Intersect the
   volume-preserving PLIC planes with wall triangles. Weight segment
   midpoints by physical length in each cell. An anchor before angle
   rotation alone cannot supply a measured intersection.
2. Center a local chart on each current sample. Let x point along the
   contact line and y point out of the wetted area, both in the wall
   plane. Fit y = a + b x + c x² at each time using the same axes.
   Coordinates are scaled by the largest grid spacing h. Fits use
   length and distance weights within 3.25 h. This permits the line
   to enter a different set of cut cells.
3. Estimate normal speed as h (a_now − a_old) /
   (elapsed √(1 + b_now²)). The estimate is a lagged difference. Use
   the nearest measured velocity vector during the next sweeps,
   preserving the measurement at every sampled cell.

The code rejects missing or poorly bracketed fits, incompatible
orientations, large fit residuals, shifts above 0.75 h and new
contacts beyond the measurement band. These checks cannot identify
every ambiguous match. Use a single resolved footprint away from box
boundaries. Splitting, coalescence, nucleation and moving solids are
outside the tested range.

### Optional planar shear correction

Use `two_rows=True` in both calls for a flat wall facing +Y in a single
cut row of cubic cells with a 90° reference angle. Both rows must
resolve the footprint. The first row has open depth d. At 90° the
vertical reconstructed plane depends on projected area. Reconstruct
the first full row's footprint in the same chart, then interpolate
its speed along the line. Extrapolating a linear profile from the two
mean heights d/2 and d + h/2 gives

    U_wall_line = U_cut + (U_cut − U_upper) d / (d + h)

Here U_wall_line is the inferred contact speed at wall height in the
grid frame. A wall velocity, if supplied, is subtracted separately.
The one-row path remains the default for this class. Existing static
and face-flux options are unchanged.

## Independent kinematic comparisons

A 6.25 mm radius cap translates on a plane or rotates about the center
of a 32 mm radius spherical support. The exact normal speed at current
azimuth φ is U cos φ, with U = 10 mm/s. We integrate the cap volume
above the triangulated wall at both times. The data also give the
finite-interval signed distance on the ideal plane or sphere so the
time offset can be assessed independently. Error below is the mean
absolute speed difference divided by U, averaged equally over cells.

| Support | Grid width | Travel 0.005 h | Travel 0.1 h | Travel 0.3 h |
|---|---:|---:|---:|---:|
| Plane | 24 | 4.55% | 1.04% | 1.53% |
| Plane | 32 | 24.93% | 1.69% | 1.51% |
| Plane | 48 | 11.89% | 0.80% | 0.86% |
| Sphere | 24 | 1.41% | 0.80% | 1.76% |
| Sphere | 32 | 0.89% | 7.74% | 2.92% |
| Sphere | 48 | 0.71% | 0.46% | 0.74% |

Identical snapshots gave exactly zero speed. All 1,320 signed samples
in this table agreed in direction, including 124 newly occupied line
cells. Direction alone is insufficient. On the 32-cell plane, reducing
travel to 0.005 h produced a peak error of 118.6% of U. Increasing
volume quadrature from 32 to 64 points per horizontal axis lowered the
mean error from 24.93% to 6.44%. At 0.1 h on the 32-cell sphere, the
mean changed only from 7.74% to 7.55%. Here 24 of 68 current samples
were in new cells. The source of the remaining bias is unresolved.

### Pinned line in a linear shear

The analytic deformation x(t) = x(0) + 20 t (y − H) leaves the entire
wall circle at y = H stationary. We evaluate a 5 ms interval ending
at a hemispherical cap. Velocity increases with height, so using the
mean cut-row velocity gives an erroneous contact speed. Holding the
reconstruction angle fixed at 90° also turns a change in inclination
into apparent movement. These are prescribed fields with 64-point
quadrature per horizontal axis.

| Grid width | Open depth | Face velocity MAE | One row MAE | Two rows MAE |
|---|---:|---:|---:|---:|
| 24 | 650 µm | 4.118 mm/s | 4.113 mm/s | 0.148 mm/s |
| 32 | 150 µm | 0.957 mm/s | 0.957 mm/s | 0.041 mm/s |
| 48 | 150 µm | 0.957 mm/s | 0.957 mm/s | 0.028 mm/s |

The two-row correction reduced the error by 95.7–97.0% relative to
one row in these cases. The open depth varies independently of grid
width. These data cannot establish an order of convergence.

## Solver checks

Uniform flow advected the cap by 0.1 h in one geometric VOF step.
The table compares recovered speeds with the exact translation at
the new azimuth. The second row mildly increased the error on all
three grids.

| Grid width | Face velocity | One row | Two rows |
|---|---:|---:|---:|
| 24 | 1.62% | 0.99% | 1.59% |
| 32 | 1.18% | 0.55% | 0.59% |
| 48 | 1.20% | 0.35% | 0.37% |

A further transport step used the two-row angle. The maximum absolute
liquid volume defect over both steps was below 2.2 × 10⁻²² m³.
A separate 10 µs momentum check on each support used prescribed
history and zero initial flow to isolate the capillary response.
The volume fraction stayed fixed and the velocity field changed.
This tests coupling only. It does not establish long-time stability,
microscopic slip or a contact-angle law for a real coating.

After the [core build](EXTENSIONS.md), use a fresh output path.

```sh
python -m unittest tools.vof_checks.test_footprint
python -m tools.vof_checks.footprint --out runs/footprint.json
```

[Reference generation](../tools/vof_checks/footprint.py) ·
[Checks](../tools/vof_checks/test_footprint.py) ·
[Values and source hashes](../evidence/footprint.json)
