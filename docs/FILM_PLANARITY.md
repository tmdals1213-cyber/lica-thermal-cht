# Lateral symmetry in a planar film benchmark

The three short runs rejected in the [vapor study](FILM_VAPOR.md) used
stationary no-slip walls on both sides of x and z. The gas moves vertically
when phase transfer changes volume. Sidewall shear makes that motion vary
across a column array. The planar transport law requires the free surface
to stay level to roundoff. All three rejections were reproduced with the
original walls and the same time steps.

## Choose the boundary condition

For a spatially uniform slab with no lateral wall drag, the existing
flow solver accepts the following choices.

```python
from lica_thermal.vof_film import WettedFilm
from lica_thermal.vof_flow import ClosedTwoPhase
from lica_thermal.vof_phase import AirWater, VentedPhaseChange

flow = ClosedTwoPhase(grid, projection, phases, [0, 0, 0],
                      sigma=.072, wetting=WettedFilm(grid),
                      slip_axes=(0, 2), scale_pressure_corrections=True)
water = AirWater(298.15, .8, flat_film_conduction=True,
                 flat_film_jump=True, flat_film_vapor=True)
solver = VentedPhaseChange(flow, water)
```

This is a separate boundary value problem. On each lateral pair the
normal velocity remains zero and the tangential wall shear term is
absent. The floor and high-y vent are unchanged. Use the default
`slip_axes=()` for solid, stationary no-slip sidewalls. If those walls
are essential and the surface changes shape, the planar closure has
left its scope. Changing the wall physics to get past a rejection would
change the case.

The [flat-film gate](../lica_thermal/vof_film.py) now attaches diagnostics
to `FilmPlanarityError`, a subclass of `ValueError`. Inspect
`exc.diagnostics` for floor and liquid-level spans, the limit, wet vent
cell count and the number of occupancy differences against the first
column. The height limit remains 64 floating-point spacings at the full
grid depth. No surface has been flattened or liquid volume edited.

## Discrete references

A uniform-gas velocity mode vⱼ = sin(πj/Nᵧ) on vertical faces has a
discrete viscous decay rate λ = 8ν sin²(π/(2Nᵧ))/Δy² with both lateral
pairs set to symmetry. The backward Euler amplitude is 1/(1 + Δt λ).
Each adjacent no-slip sidewall along axis k adds a resisting acceleration
2ν vⱼ/Δk² at the initial instant. The test uses a 5 × 8 × 4 grid with
unequal spacings of 40, 30 and 70 µm and a 4 µs step. The mode is a
viscous predictor before projection.

* Across the four choices of lateral walls the maximum relative error
  in the discrete stress action was below 4.7 × 10⁻¹⁵.
* With lateral symmetry the maximum implicit velocity error was
  3.88 × 10⁻¹⁴ m/s and the projected speed was below 2.6 × 10⁻¹⁴ m/s.
  With four no-slip sidewalls the projected speed reached 0.04484 m/s
  for this unit-amplitude manufactured mode.

A separate check imposes uniform signed latent flux J in the mixed row.
Integrating volume continuity upward from the base gives zero velocity
below the source and J (1/ρₗ − 1/ρ_g) / L above it. Positive J denotes
condensation. Four grid offsets and two signs matched this reference to
within 1.2 × 10⁻¹⁴ relative error. The source row is derived from the
actual volume fractions because the immersed floor shifts with the grid.

## Coupled diagnostics at 100 ns

The trace replays geometric transport from the incoming velocity. The
first step creates a volume lift. On the second step viscous stress acts
on the total incoming velocity. With no-slip sides the peak solenoidal
speed then reaches 1.8–5.9 × 10⁻¹⁰ m/s. Height differences first appear
on the third transport sweep. The floor stayed level, occupancy matched
across columns and no vent cell became wet. The level span alone crossed
the guard. The differences are tiny and do not indicate physical film
breakup.

| H/Δy | Requested steps | Rejected no-slip step | Height span / spacing at grid depth | Symmetric mean latent flux, W/m² |
|---|---:|---:|---:|---:|
| 4.05 | 4 | 4 | 93 | 35.483 |
| 4.05 | 8 | 6 | 81 | 36.286 |
| 4.25 | 8 | 7 | 65 | 27.418 |

A single symmetry pair still left a rejection at 4.05 with eight steps
in either orientation. On this build the three traces with symmetry
on both pairs retained zero measured level span. The exact step at which
roundoff crosses the guard can vary across builds.

All 42 intervals with both lateral pairs set to symmetry finished with
the original mass, volume and heat checks. Three further evaporation
controls also completed. The 39 intervals completed under both boundary
conditions differed in mean flux by at most 1.37 × 10⁻⁷ W/m² over this
short interval. Rejected intervals have no full-duration averages.

At 4.05 the mean changed from 36.715 to 36.937 W/m² on increasing from
16 to 32 steps. At 4.25 it changed from 27.487 to 27.522 W/m². The
initial uniform vapor profile follows the previous half-cell scaling,
which varies with Δy. These time-step comparisons establish neither
grid convergence nor an evaporation rate for a real coating. The early
diffusion layer and the near-face transfer switch still need resolution.

After the [core build](EXTENSIONS.md), use a new result path.

```sh
python -m unittest tools.vof_checks.test_film_planarity
python -m tools.vof_checks.film_planarity --out runs/film_planarity.json
```

[Reproduction](../tools/vof_checks/film_planarity.py) ·
[Boundary controls and numerical references](../evidence/film_planarity.json)
