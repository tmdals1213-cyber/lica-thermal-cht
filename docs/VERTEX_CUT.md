# An immersed wall through an isolated grid vertex

The [original 90° oblique cap](CONTACT_STEP.md) failed during grid
construction. Its nearest nodal level was 2.6782 × 10⁻¹⁹ m. One
Cartesian cell contained only 2.5582 × 10⁻⁴⁷ of its box volume as
fluid. When the grid requested a half-filled reconstruction, subtraction
near a unit coordinate gave 0.226021 instead of 0.5. The existing
rejection was appropriate.

Two independent precision problems affect this case. Reconstructing
inside that corner loses spatial resolution. Its neighbor can also send
a swept volume far below the resolution of a fixed 47-step inversion.
The second problem can corrupt a local update even when the global
liquid sum appears unchanged.

## Use

Rebuild PLIC from the [current sources](EXTENSIONS.md) in a fresh
checkout. The CPU library has an additional entry point. Old binaries
will fail the source identity check.

```python
from lica_thermal.vof import PLIC
from lica_thermal.vof_wetting import embedded_grid, WallAngle

kernel = PLIC("build/plic_002", 2)
grid = embedded_grid(kernel, nodal_levels, spacing, vertex_mode="roundoff")
print(grid.vertex_report)
wetting = WallAngle(grid, 90.)
```

The grid supplies its kernel to the existing transport and wall-angle
routines. Positive nodal levels indicate fluid.

| Mode | Geometry policy | Sweeps |
|---|---|---|
| `strict` (default) | Original handling of zero and nonzero nodes | Existing fixed iteration path |
| `local` | Keep all nonzero values and permit an isolated zero | Dilate small corners and resolve relative slab volume |
| `roundoff` | Additionally set selected interior nodes to exactly zero | Same as local |

The last mode only considers nodes straddled by opposite signs along
each of the three grid axes. The magnitude must be at most 32 machine
epsilons times the **smallest** magnitude among all 26 neighbors. The
decision is made on the shared field, before either cells or faces
are cut. Input arrays stay intact. The grid report records exact and
changed node counts and the largest absolute change in level units.
Choosing this mode changes geometry. Use it when such levels represent
roundoff. Both new modes reject multiple zeros in one cell. Extended
zero edges, aligned faces and topology changes are outside this scope.

## Local reconstruction

For a single positive corner with value p, an edge to a negative
value q crosses at fraction p/(p − q). Products of these ratios give
simplex measures without differencing nearly coincident coordinates.
When the largest ratio in the cell is below 1/64, multiply all ratios
by a common power of two L so the largest is between 1/4 and 1/2.
Adding (L − 1)p to each signed value implements this dilation in all
incident tetrahedra. All other corners remain negative.

The original kernel inverts the dilated open volume. Divide its
volume by L³. Liquid and slab fractions are invariant. Convert the
returned plane distance back about the original vertex. A single
absolute double near one cannot encode an arbitrarily small offset.
The 10⁻¹⁶ size test lost as much as 0.5 in reconstructed fraction
when re-evaluating that rounded offset. Use the local occupancy and
flux results for transport. Correct fluxes alone do not guarantee
that a tiny wall triangle is representable.

## Swept volume

Measure the strip inward from the minimum open coordinate on its
own side. For requested donor fraction b, use 47 + max(0, 1 −
exponent(b)) bisections, with the Fortran binary exponent. For three
positive tetrahedron vertices, sum positive pieces to avoid cancellation
in one minus the outside volume. Check the resulting total slab volume
against the request to relative tolerance 2 × 10⁻¹⁰ before normalizing
the liquid contribution. An unresolved slab fails explicitly. The
original occupancy and absolute flux bounds still apply.

## Independent comparisons

- Eight corner orientations, three axes, two normal signs, three
  liquid fractions and five sizes gave 720 tests. The reference
  tetrahedron has volume δ³/(6 abc) for edge slopes a, b and c.
  Along each axis the swept liquid fraction follows directly from the
  overlap of two end intervals in cumulative volume coordinates.
  Peak relative open-volume error was below 8 × 10⁻¹⁶. Absolute
  occupancy and swept liquid errors were below 1.2 × 10⁻¹⁴.
- In the wedge y < 0.5 + 0.25 x with liquid z < α, every x strip has
  fill α. For swept fractions from 10⁻⁴ to 10⁻⁴⁸, peak fill error was
  below 4 × 10⁻¹⁵ with relative inversion. A further 1,536 random
  complementary sweeps closed to within 2.8 × 10⁻¹⁴ of the request.
- For each sign of the oblique wall, test the original input, exact
  vertex and offsets of ±10⁻¹⁶, ±10⁻¹⁴, ±10⁻¹⁰ and ±10⁻⁶ times the
  smallest cell spacing. The roundoff mode completed all ten pairs.
  Complementary volumes and shared open areas agreed within
  4 × 10⁻¹⁶ of a box volume or face area. The largest wall normal
  component error was below 1.1 × 10⁻¹¹. Only the original and the
  two ±10⁻¹⁶ cases changed a nonzero node.
- Local mode rebuilt 0.4999999999999981 in the original corner. Wall
  construction still rejected its vanishing triangle, also at the
  ±10⁻¹⁶ offsets. Roundoff mode changed one original node by
  2.6782 × 10⁻¹⁹ m. The two hemisphere volumes then agreed with the
  analytic values within 10⁻¹⁴ relative error. Reconstructed contact
  perimeters were 0.85% and 1.45% short. Mean curvatures remained
  6.17% and 6.48% high.

## Actual transport with prescribed circulation

A four-cell closed loop uses a Courant number of 0.2. Both variants
use corner dilation. One retains the old absolute slab inversion to
isolate its effect. At the 10⁻⁸ offset the old path returned a liquid
volume more than 500 million times the requested volume on one face.
At 10⁻¹⁴ and 10⁻¹⁶ the directional update failed its bounds check.
Relative inversion preserved the requested bounds to floating-point
precision in all five cases. The local liquid balance defect was below
4 × 10⁻¹⁷ of the corner volume without a repair.

The imposed loop rate decreases with corner volume. These are local
stress tests. They cannot establish a useful time step at fixed
physical velocity, long-time stability, or a material wetting law.

```sh
python -m unittest tools.vof_checks.test_vertex_cut
python -m tools.vof_checks.vertex_cut --out runs/vertex_cut.json
```

[Geometry and scaling](../lica_thermal/vof_vertex.py) ·
[PLIC kernel](../src/plic3d.f90) ·
[Comparison cases](../tools/vof_checks/vertex_cut.py) ·
[Regression tests](../tools/vof_checks/test_vertex_cut.py) ·
[Values, stops and hashes](../evidence/vertex_cut.json)
