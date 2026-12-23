# Continuous films on immersed floors

Use this optional geometry only when **every column remains wetted**.
A thin film can share a cut cell with the floor even when there is liquid
between every point of the floor and the gas. In that case a contact-angle
rotation can incorrectly place a contact line in a fully covered cell.

```python
from lica_thermal.vof_film import WettedFilm
from lica_thermal.vof_flow import ClosedTwoPhase

film = WettedFilm(grid)
flow = ClosedTwoPhase(grid, projection, phases, [0., 0., 0.],
                      sigma=.072, wetting=film)
eta, eta_x, eta_z, kappa = film.geometry(alpha)
```

Choose an open Cartesian box or an immersed floor built with
`embedded_grid` and nodal levels `y - H(x,z)`. The height points in +y.
The vertical extent of the floor must fit in the box. The top layer must
contain gas only. Height reflects at the lateral walls, imposing zero
outward slope. On a rotating floor, supply the solid triangles to
`SpinningWall` separately as in the [coupling fixture](../tools/vof_checks/film_reference.py).
The standard contact-angle path for droplets is unchanged.

## Geometry

For column footprint A and open cell volume V, compute the area-mean
surface elevation η and signed curvature κ in physical coordinates.

```text
Hmean = Ly - sum_y(V) / A
η     = Hmean + sum_y(α V) / A
n     = normalize(−ηx, 1, −ηz)
κ     = −[(1+ηz²) ηxx − 2 ηx ηz ηxz + (1+ηx²) ηzz] / (1+ηx²+ηz²)^(3/2)
```

Centered differences give slopes and curvature. The existing PLIC sweep
still determines each plane offset from the individual cell volume. It
uses the new normals for advection, reconstructed area and surface stress.
The pressure jump uses column curvature, averaged across horizontal
neighbors. The solver still transports the full 3D VOF fraction.

The model checks for dry columns, inverted liquid fractions, liquid at
the vent and a local tangent plane intersecting either floor triangle.
These are rejection conditions. The model cannot identify subcell holes,
detached droplets hidden in a mixed cell, film rupture or contact-line
motion. It does not switch wetting models automatically. The minimum
clearance is a reconstruction diagnostic. Track `film.last` and
`marangoni_incomplete_gradient_cells` on each accepted step.

## Reproduce

After the [core build](EXTENSIONS.md), use a fresh output file.

```sh
python -m unittest tools.vof_checks.test_film
python -m tools.vof_checks.film_reference --out runs/film.json
```

The [recorded comparison](../evidence/film_reference.json) contains three
separate checks.

1. A flat surface at 2.62 mm covers a curved floor at 2.35 ± 0.09 mm.
   The cut layer has a 1 mm vertical spacing. On 24 × 24 columns, the
   90° wall-angle orientation alone flagged 576 contact candidates.
   The continuous-film path found zero contacts and zero speed after a
   pressure and momentum step. The PLIC area error was below 10⁻¹⁰ relative
   to the 12 × 12 mm footprint. The droplet solver excludes this outer
   boundary configuration, so the old-path comparison covers orientation only.
2. Add a 60 µm cosine product with a 12 mm period along each axis.
   Input fractions use exact horizontal integrals. The reference curvature
   is differentiated analytically at cell centers. With fixed vertical
   spacing the relative L2 errors are as follows.

   | Horizontal grid | 12² | 16² | 24² | 32² | 48² | 64² |
   |---|---:|---:|---:|---:|---:|---:|
   | Curvature error | 4.473% | 2.539% | 1.136% | 0.640% | 0.285% | 0.160% |

   The measured order on horizontal doubling is 1.98–2.00 for this
   geometry operator. The test does not establish flow convergence.
3. A separate box runs for 30 µs with a flat rotating floor at 0 and
   ±20 rad/s, evaporation, solution transport, viscosity and thermal and
   solutal surface stress. Reversing spin reverses the torque. Halving
   the time step from 10 to 5 µs at +20 rad/s changes the transferred mass
   by about 0.0058%. All four runs close the liquid mass balance to within
   4 × 10⁻⁹ of the transferred mass. This is a short feedback check.

The last example starts at 0.289 cells of liquid depth. All 144 active
columns lack a vertical liquid neighbor. The missing derivative is recorded
and set to zero. The temperature and composition profiles through the film,
wall shear and drying time still need vertically resolved reference cases.
No real coating recipe or full spin cycle has been tested here.
