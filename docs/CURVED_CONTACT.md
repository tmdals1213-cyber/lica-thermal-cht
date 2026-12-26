# Contact speed when the line crosses a cut-cell row

A rotating liquid cap on a spherical support exposes a bias when the
contact line changes grid rows. The optional [paired estimator](../lica_thermal/vof_paired.py)
uses both liquid volumes in each shared mixed cell. The original
[footprint estimator](FOOTPRINT.md) remains the default.

## Independent kinematic comparison

The liquid sphere has radius 6.25 mm. Its center rotates around the center
of a fixed solid sphere of radius 32 mm at distance `hypot(R, RW)`.
The two smooth spheres meet at 90 degrees. We prescribe a reference speed
`U = 0.01 m/s` at the pole. At the current ring azimuth phi the exact
outward speed is `sign(travel) U cos(phi - azimuth)`. The
[sphere initializer](CONTACT_STEP.md) integrates the ball on the discrete
wall. The reference uses the smooth wall and includes the effect of the
wall approximation in the reported error. No analytic position, radius,
rotation axis or true speed enters the estimator.

Distances below use the cubic mesh width `h = 24 mm / n`. Values are
unweighted means of absolute errors at the same current crossings,
normalized by U. The [full data](../evidence/curved_contact.json)
also give the peak error and the exact finite-interval secant error.

| n | Travel / h | Rotation direction | Original | Paired |
|---|---|---|---|---|
| 24 | 0.1 | X | 0.852% | 0.757% |
| 32 | 0.1 | X | 7.618% | 0.822% |
| 32 | −0.1 | X | 7.618% | 0.822% |
| 32 | 0.1 | 37° from X | 8.172% | 0.846% |
| 32 | 0.6 | X | 1.736% | 2.286% |
| 48 | 0.1 | X | 0.430% | 0.481% |
| 48 | 0.6 | X | 1.269% | Missing bracketing samples |

At n=32 and 0.1 h, the original line occupies two rows before rotation.
The average radial offsets of those crossings from the liquid sphere
are −0.00354 h and −0.02442 h. All 68 final crossings lie in the second
row, with mean offset −0.02428 h. Of these, 24 are in newly occupied
cells. Their mean speed error drops from 16.65% to 0.72% with pairing.
Over the full ring, peak error drops from 24.04% to 2.53%.
The exact secant itself differs from instantaneous speed by 0.30% on average.

In a diagnostic control, we keep cell membership, azimuths and segment
lengths and substitute smooth-wall geometry into the original displacement
fit. Replacing only the wall normals and outward tangents leaves 7.59%
mean error. Moving the crossings onto the two exact rings while retaining
the measured directions gives 0.33%. This points to position bias as the
main source of error at this row transition.

## Optional method and restrictions

```python
from lica_thermal.vof_paired import PairedFootprintAngle

wet = PairedFootprintAngle(grid, 90., speed_scale=scale, min_deg=45., max_deg=135.)
line, speed = wet.measure(previous_alpha, current_alpha, elapsed)
with wet.from_history(previous_alpha, current_alpha, elapsed):
    curvature = wet.curvature(current_alpha)
```

Use the same wetting object when passing the lagged history to transport
or momentum. Both snapshots must be accepted fields on the same fixed
cubic grid. The estimator assumes near-rigid motion and an equilibrium
angle of 90 degrees.

1. Retain the original two-way matching, chart and displacement checks.
   Keep cut cells whose fractions still lie in (1e−7, 1−1e−7) at both
   instants, including cells whose PLIC has left the wall triangle.
2. Project the Youngs normal of the average field onto the wall tangent
   plane and normalize. Use that common direction for both open-volume
   inversions. With unit-cell coefficient vector v and PLIC offsets d,
   signed advance is `(d1 − d0) / norm(v / dx)` in metres.
3. At each current crossing use nearby cell centers within 3.6 h,
   consistent wall and tangent directions and at least one sample within
   1.75 h. Fit a quadratic in the along-line coordinate divided by h.
   The original Gaussian fit now weights each sample by open volume
   fraction times the smallest liquid or gas fraction across both times.
   Its intercept estimates the signed displacement. Divide by elapsed time.
4. Reject unbracketed or ill-conditioned fits, large residuals and motion
   above 0.75 h. A missing stencil raises an error. No estimate is inserted.

The [24 comparisons](../tools/vof_checks/curved_contact.py) include six
vertical offsets of the support. Pairing improves 13 cases, increases error
in 10 and rejects one. The n=48 results and the offset scan demonstrate
why this mode stays optional. These samples do not establish convergence.
A pinned planar shear case at 20 per second still gives 0.956 mm/s mean
spurious motion with pairing. The existing flat-wall two-row estimate
gives 0.041 mm/s. Through-depth variation requires separate treatment.

## Functional checks

[Tests](../tools/vof_checks/test_curved_contact.py) exercise one planar
PLIC sweep with prescribed history and a separate spherical cap force
step from rest. In the latter, the transferred speed differs by less than
2e−18 m/s, continuity is below 3e−16 and the maximum velocity response
to changing the history is 1.78e−4 m/s. The liquid fraction is unchanged
in this step from rest. Neither check validates long-time spreading,
moving solid geometry, slip or a calibrated material law.

## Reproduction

From a fresh checkout with the [core dependencies](EXTENSIONS.md), use
an unused output path. The report preserves the missing-stencil rejection.

```sh
python tools/check_extensions.py --compiler gfortran
python -m unittest tools.vof_checks.test_curved_contact
python -m tools.vof_checks.curved_contact --out runs/curved_contact.json
```
