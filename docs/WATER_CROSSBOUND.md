# Keeping inlet temperatures bounded in annular heat transport

Seven [earlier marches](WATER_CROSSMARCH.md) failed the source-free temperature
bound in the very first slab. The water became colder than every prescribed
temperature despite heating at the inner wall. This option retries the
heat solve with positive normal thermal resistances on a subset of the
triangles. The [measurements](../evidence/water_crossbound.json) keep the
failed baseline separate from the retries.

## Use and reproduce

```python
import numpy as np
from lica_thermal.water_annulus import AnnularSection
from lica_thermal.water_crossbound import BoundedMu
from lica_thermal.water_crossmarch import solve

section = AnnularSection(inner_m=0.0008, outer_m=0.001, spacing_m=0.002/16.37,
                         mass_kg_s=0.0001, shift_cells=(0.21, 0.37), quadratic=True)
model = BoundedMu(section)
inlet = np.full(model.flow.n, 303.15)
walls = np.tile([353.15, 303.15], (32, 1))
first = model.advance(0.01/32, inlet, walls[0])
trace = first['energy']['correction']['passes']
result = solve(model, np.linspace(0., 0.01, 33), inlet, walls)
```

Run from the repository root and choose an unused output path.

```sh
python -B -m unittest tools.species_checks.test_water_crossbound
python -B -m tools.species_checks.water_crossbound --out verification/crossbound_001.json
python -B tools/validation_status.py --check
```

The example uses the problematic coarse mesh to exercise the correction.
Use a transverse refinement study for quantitative heat rates. The original
`CrossMu` and `CrossHeat` retain their earlier behavior.

## Isolating the effect of conduction

The 10 mm passage has an outer radius of 1 mm and a 0.5 or 0.2 mm gap.
The inlet and outer wall are at 303.15 K, the inner wall at 353.15 K.
The volume flow is the imposed 0.1 g/s divided by the fixed density of
995.7 kg/m³. Specific heat and conductivity remain fixed at
4180 J/(kg K) and 0.6144 W/(m K). The first-slab diagnostic freezes dynamic
viscosity at the inlet temperature in the 0.2 MPa liquid table. Axial
flow is then identical at both ends. The recovered transverse flux is zero.

Eliminating the RT0 heat flux from the mixed equations on the smallest meshes
gives the response of triangle temperatures to a unit increase of either
wall or the uniform inlet. For the 0.3125 mm test slab, B is the signed
triangle-edge incidence, M the assembled flux matrix and E the wall
indicator. Each entry in D uses the positive triangle volume flow q.

```text
D = diag(rho cp q / (k dx))
S = B inv(M) transpose(B)
(S + D) T = B inv(M) E T_wall + D T_in
```

The diagnostic solves for the action of the inverse. The dense matrix is
restricted to 700 triangles. Positive off-diagonal entries in S alone do
not prove an actual temperature excursion. The unit wall response tests
the full map. With grid offset (0.21, 0.37) and 16.37 cells across the
diameter, the minimum inner-wall weights are −0.003409 and −0.012192.
Multiplying by the imposed 50 K difference reproduces the roughly 0.170
and 0.610 K undershoots. A positive axial diagonal and exact energy balance
can coexist with a negative temperature response.

## Optional retry

Each source-free backward step first solves the unchanged RT0 system.
The allowed interval spans all inlet triangles and both walls. When an
outlet value misses that interval by more than 1e-9 K, mark the offending
triangles and their immediate face neighbors. On the marked elements replace
each local three-by-three flux block by a diagonal matrix with entries

```text
R_e = distance from triangle centroid to edge line / edge length
    = 2 area / (3 edge length²).
```

The dimensional resistance is R_e divided by k dx. The same flux unknown
still belongs to both owners of an internal edge, with opposite signs.
Reassemble the mixed operator and solve the whole slab again, including
both wall duties. No temperature is clipped. A persistent violation expands
the patch. After four local retries a final all-diagonal solve is allowed.
If that solve violates the bound the step fails. In the diagonal limit
internal edges have positive two-point conductance. Center-to-center
directions on cut triangles need not be normal to the faces, so the
approximation can lose accuracy.

The patch starts empty on every call. With local viscosity enabled,
each nonlinear iteration uses the bounded heat solution to update triangle
viscosity and the P2 axial velocity. The [momentum checks](WATER_CROSSMU.md)
and [conservative handoff](WATER_CROSSMARCH.md) remain active. The reported
Fourier residual tests the matrix used on that pass. It cannot measure
the approximation error introduced by changing the matrix.

## What changed and what still requires refinement

The 18 frozen first-slab cases combine two gaps, three transverse grids
and three grid shifts. Nine needed correction. All 18 met the temperature
bound after at most two retries. No correction was needed at 64.37 cells
across the diameter. The condensed and mixed solutions of the six smallest
meshes agreed within 6e-14 K. For the narrow gap and offset (0.21, 0.37),
only 21 of the 54 offending triangles were obtuse. Selecting elements by
angle alone would miss part of the problem.

The following first-slab comparison uses the same offset and a 512-ring
reference at frozen viscosity. Positive heat enters the fluid.

| Narrow gap | Inner duty (W) | Outer duty (W) |
|---|---:|---:|
| Radial reference | 1.350265 | −0.000563 |
| 16.37 cells, original | 1.192615 | −0.002676 |
| 16.37 cells, corrected | 1.187401 | −0.002600 |
| 32.37 cells, corrected | 1.334562 | −0.000952 |
| 64.37 cells, original accepted | 1.361514 | −0.000603 |

The coarse correction makes the inner-wall error slightly larger. Its
purpose is to preserve bounds and heat balance. A better resolved section
is still needed to predict wall heat transfer.

All seven previously rejected coupled marches completed with local viscosity
feedback and at most three local retries per energy solve. None required
the all-diagonal fallback. Each comparison uses a separate 512-ring
calculation with the **same axial step count**. Errors below are the
corrected cut result minus that reference.

| Gap (mm) | Diameter cells | Slabs | Pressure loss error | Bulk outlet error (K) |
|---|---:|---:|---:|---:|
| 0.5 | 16.37 | 16 | +1.19% | −0.350 |
| 0.5 | 16.37 | 32 | +1.23% | −0.357 |
| 0.5 | 32.37 | 64 | +0.41% | −0.089 |
| 0.2 | 16.37 | 16 | +6.30% | −0.952 |
| 0.2 | 16.37 | 32 | +6.37% | −0.957 |
| 0.2 | 32.37 | 32 | +0.83% | −0.259 |
| 0.2 | 32.37 | 64 | +0.85% | −0.262 |

The largest normalized mass check was below 4.7e-13. Overall heat
mismatch was below 5.4e-15 W. The stricter local bound check does not
extend the underlying liquid property range. An out-of-table predictor
still fails. The correction excludes volumetric heat sources, midpoint
time centering, variable conductivity, variable density, multi-material
interfaces and 3D momentum coupling. These are limited annular numerical
comparisons with no experimental or application accuracy claim.
