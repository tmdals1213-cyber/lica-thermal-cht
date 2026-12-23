# Heat conduction across a stationary liquid film and gas layer

A mixed cell stores a single temperature with the heat capacity of both
phases. The default vented solver mixes the two conductivities by volume
before applying a harmonic face mean. A horizontal interface places part
of the path in each phase. The alternative below adds those resistances
in series along y. It leaves the x and z coefficients unchanged.

```python
from lica_thermal.vof_phase import AirWater, VentedPhaseChange
from lica_thermal.film_heat import normal_resistance

props = AirWater(298.15, .8, flat_film_conduction=True)
solver = VentedPhaseChange(flow, props)
# For a fixed, source-free conducting layer with a known temperature field
path = normal_resistance(flow.grid, alpha, props, flow.phases)
interface_K = path.interface_temperature(temperature_K)
```

The same property works in the solution solver. It is independent of
[solute diffusion](FILM_DIFFUSION.md). Both opt-in models require a level
surface, a flat floor, a sharp column of liquid and a gas layer at the top.
The vertical thermal operator also checks the shared horizontal apertures.
Use the existing general path for curved droplets and nonuniform films.

## Where the cell temperature lies

Let d denote each phase's length in an open cell. R = d/k is its
resistance per area and C = ρ cp d is its heat capacity per area.
With constant upward flux the temperature is linear in each phase.
Integrating this profile against heat capacity gives the two resistances
between the temperature node and the lower and upper faces.

```text
R_lower = (C_l R_l/2 + C_g (R_l + R_g/2)) / (C_l + C_g)
R_upper = (C_l (R_g + R_l/2) + C_g R_g/2) / (C_l + C_g)
K_face  = dt A_open / (R_upper[below] + R_lower[above])
```

The sum of the two resistances equals R_l + R_g. The upper reservoir uses
only the last cell's upper resistance. An imposed wall flux is an external
heat input to the first open cell. For the last wet cell the diagnostic
temperature is T_cell + q_up (R_lower − R_l), where q_up is the upward
conductive flux to the gas cell above. A constant temperature gives zero
flux. Reconstruct the path after any geometry change.

A latent heat source can produce a flux jump. The estimate assumes
continuous heat flux and is **only a diagnostic**. The vapor equilibrium
law still takes its temperature from the existing cell field. Enabling the
option changes the conduction matrix and the matching balance audit.

## Verification

After the [core build](EXTENSIONS.md), use a new output path.

```sh
python -m unittest tools.vof_checks.test_film_thermal
python -m tools.vof_checks.film_thermal --out runs/film_thermal.json
```

The [benchmark](../tools/vof_checks/film_thermal.py) uses the vented
solver's actual implicit scalar and thermal coefficients with motion
and evaporation disabled. Both layers have thickness H = 100 µm. We vary
H/dy and the cut positions while keeping both physical lengths fixed.
The gas boundary is held at 298.15 K. Cell references are independent
heat-capacity-weighted integrals of the exact profiles.

* With a lower heat flux of 2600 W/m² the exact interface temperature is
  308.15 K. Across 11 grids the series operator's largest cell and
  reconstructed interface errors were each below 2 × 10⁻¹¹ K. The largest
  relative heat defect was below 1.4 × 10⁻¹². This checks the steady
  piecewise-linear profile built into the resistance formula.
* A separate transient uses an insulated floor. Let ξ be height from the
  floor divided by H. The liquid mode is 10 cos(a ξ) and the gas mode is
  10 cos(a) sin[b(2−ξ)] / sin(b), both relative to the reservoir in K.
  The decay rate is λ = α_l (a/H)² with α = k/(ρ cp). Flux continuity
  requires k_l a tan(a) = k_g b cot(b) and b = a sqrt(α_l/α_g).
  The first root gives λ ≈ 0.61308 s⁻¹. Evaluate at λt = 0.4 with 24
  backward Euler steps. The table gives the largest absolute error in
  cell temperature against exponential decay. The last column uses
  (1 + 0.4/24)⁻²⁴ for the same continuum mode to isolate time stepping.

| H/dy | Default (K) | Series (K) | Series, matched time step (K) |
|---:|---:|---:|---:|
| 4.25 | 0.1960 | 0.02340 | 0.001291 |
| 8.25 | 0.1193 | 0.02244 | 0.000342 |
| 16.25 | 0.0733 | 0.02221 | 0.000097 |
| 32.25 | 0.0482 | 0.02215 | 0.000026 |

At H/dy = 8.25 the series error falls from 0.0864 K at 6 steps to
0.00588 K at 96 steps. The interface estimate is sensitive to cancellation
of spatial and temporal errors. At H/dy = 8.05 its transient bias
increases from +0.0060 K to +0.0212 K even though the maximum cell error
decreases. See the [complete measurements](../evidence/film_thermal.json).

## Coupling limits

The same record includes eight separate one-step evaporation probes using a
heated floor and relative humidity 0.8. The initial gas is either still or
has a closed 0.001 m/s circulation in four faces. All four circulation cases
passed the local mass and energy checks. With still gas, three of four
trials were rejected by the existing pressure projection, including both
series trials. Rejected trials have no accepted thermal or evaporation result.
A nearly vanishing projected flux makes the relative continuity criterion
difficult to satisfy. The pressure solver and its thresholds are unchanged.
Check the reported states on each machine. This experiment does not
establish evaporating-film accuracy, spinning-film stability or drying time.
