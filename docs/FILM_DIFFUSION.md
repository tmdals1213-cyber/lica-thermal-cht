# Through-film diffusion of a nonvolatile solute

The default [solution transport](COATING.md) scales each open face by the
smaller adjacent liquid fraction. At a horizontal free surface, the last
partly filled layer can still have a fully wet lower face. Scaling that
face by the upper layer's liquid fraction can reduce normal transport.
The optional rule below uses the actual liquid thickness in both cells.

```python
from lica_thermal.coating import SolutionLaw

law = SolutionLaw(1.e-9, 0., .8, flat_film_diffusion=True)
```

Use this law with `transport_solute` or `SolutionPhaseChange`. At each
internal wet y face, the implicit coefficient in kg is

```text
layer_i = alpha_i V_open_i / (dx dz)
K_y     = dt rho D A_open / ((layer_lower + layer_upper) / 2)
```

Both layers must be wet. The solid and gas boundaries have zero solute
flux. Advection, lateral diffusion, energy and vapor transport are unchanged.
The same coefficient enters both the implicit solve and the face mass audit.

Use only for a flat floor, a level fully covering film, one contiguous liquid
segment per column, an empty gas vent and a full internal aperture. The option
uses the [continuous film](WETTED_FILM.md) geometry checks and rejects a sloped
or diffuse surface. It is unsuitable for an evolving nonuniform spin profile.

The step log reports `film_liquid_layers` and `film_largest_depth_fraction`.
`film_depth_gradient_available` means two wet layers or more. A tiny sliver
can supply the second unknown while the other cell holds almost all the
liquid. Always check the largest fraction and refinement sensitivity.

## Independent reference

A stationary film with H = 100 µm, D = 10⁻⁹ m²/s and no solute flux at
either end has the following solution for height y measured from the floor.

```text
w(y,t) = 0.20 + 0.10 cos(π y/H) exp(−π² D t/H²)
```

The [reference script](../tools/vof_checks/film_diffusion.py) integrates the
cosine over each liquid segment. The runs end at 0.4 s with Dt/H² = 0.04.
The 3 × 3 horizontal footprint is fixed. N = H/dy is the number of nominal
spacings across the film. The floor lies a fraction s of a spacing above
the lower face of the first wet cell. For integer N and 0 < s < 1, the
film intersects N+1 wet cells.

Errors below are liquid-volume-weighted relative L2 norms on cell means
after subtracting the uniform 0.20 component. The matched backward Euler
(BE) reference replaces the exponential by `(1 + π² D Δt/H²)^(-steps)` to use the
same 24 time steps on the continuous spatial mode. The exact-time columns
retain the exponential. These are separate comparisons.

| N at s = 0.25 | Default, matched BE | Centroids, matched BE | Default, exact time | Centroids, exact time |
|---:|---:|---:|---:|---:|
| 2  | 19.006% | 11.449% | 19.306% | 11.484% |
| 4  | 8.719% | 3.573% | 8.871% | 3.676% |
| 8  | 2.635% | 0.789% | 2.750% | 0.980% |
| 16 | 0.498% | 0.170% | 0.675% | 0.449% |
| 32 | 0.090% | 0.037% | 0.367% | 0.352% |

The [full record](../evidence/film_diffusion.json) includes five offsets,
a single-layer limit and a time study. With eight aligned cells, the
semi-discrete decay rate is D [2 N sin(π/(2 N))/H]². Against that mode,
halving the step from 6 to 48 total steps gave orders 0.974 to 0.993.
All shifted-grid runs kept the peak relative solute defect below 1.3 × 10⁻¹⁴.

## Resolution limits

* At N = 1 and s = 0.05 the larger cell holds 95% of the liquid. The
  matched BE error **increased from 41.84% to 70.95%**. Those two means
  capture only 10.44% of the original cosine variance. Keep this case
  when testing future changes.
* With one wet layer the mean is exactly 0.20 for all times. Relative
  cell-mode errors are undefined and recorded as null. Taking that mean
  as the free-surface value gives a bias of +6.74 percentage points at
  0.4 s. No within-layer gradient can be measured.
* Even at N = 8 and s = 0.25, the centroid solution has a 0.98% cell-mean
  error but an 11.35% error when represented as a piecewise constant
  field. The latter includes unresolved variance. The record also gives
  the top-cell bias against both the exact cell mean and the exact surface.
* The [vented evaporation test](../tools/vof_checks/test_film_diffusion.py)
  checks one coupled step for balance and activation only. No temperature
  profile, moving contact line, evaporation rate or equipment accuracy
  is established by the diffusion reference.

## Reproduce

After the [core build](EXTENSIONS.md), choose a new output path.

```sh
python -m unittest tools.vof_checks.test_film_diffusion
python -m tools.vof_checks.film_diffusion --out runs/film_diffusion.json
```
