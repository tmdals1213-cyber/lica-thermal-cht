# Latent heat and vapor equilibrium on a flat film

The last wet cell stores a heat-capacity-weighted mean temperature. Near
saturation, a small difference between this mean and the interface value can
reverse the calculated direction of mass transfer. In a weak condensation
probe, a 0.0384 K bias in a steady calculation turned an imposed +10 W/m²
latent flux into an inferred −36.98 W/m². The sign convention here is positive
for condensation. The comparison uses a constructed profile and a prescribed
gas resistance.

## Using the option

```python
from lica_thermal.vof_phase import AirWater, VentedPhaseChange

properties = AirWater(298.15, 0.8, flat_film_conduction=True, flat_film_jump=True)
pc = VentedPhaseChange(flow, properties)
```

Supply a compatible closed flow, a flat floor and a single planar liquid
layer below a vented gas. Both options default off. The jump requires
[series conduction](FILM_THERMAL.md). The equilibrium temperature enters
the existing vapor law for face and mixed-cell exchange. The gas diffusion
length, saturation correlation, species activity and surface-tension law
are unchanged. The step log includes min_interface_K and max_interface_K.
The separate [pressure option](PRESSURE_REFINEMENT.md) was enabled for both
sides of the one-step comparisons.

## Heat balance

Fluxes point upward. Write J for latent heat released per unit area and
time. The liquid and gas fluxes satisfy q_g − q_l = J. For a liquid segment
and a gas segment inside the last wet cell j, define R_l and R_g as their
thickness divided by conductivity and C_l and C_g as their heat capacity
per unit area. Integrating linear temperature profiles on the two sides gives

    a = 0.5 C_l R_l / (C_l + C_g)
    b = 0.5 C_g R_g / (C_l + C_g)
    T_j = T_i + a q_l − b q_g

Let c be the resistance through the gas segment plus the lower half of the
next dry cell, and D+ = c + a − b. The temperature in that dry cell is
T_(j+1) = T_i − c q_g. Eliminating the two fluxes gives

    q_g = (T_j − T_(j+1) + a J) / D+
    T_i = T_(j+1) + c q_g

Eliminating the interface from the neighboring finite-volume equations
adds fractions a/D+ and b/D− of the signed latent energy to the upper and
lower nodes. D− is the sum of the upper resistance of the previous node and
the lower resistance of j. If the floor has prescribed flux and no lower
neighbor, the lower share is zero. The remaining energy goes to j. The
three shares sum to one. Phase mass remains on its original stencil.

[The exchange solver](../lica_thermal/vof_phase.py) holds the advected
geometry fixed in the thermal conductance and interface reconstruction
during one coupled iteration sequence. Updated phase volumes determine
storage. The existing iterative and conservation checks remain active.
[The local balance](../lica_thermal/phase_balance.py) reconstructs the
jump from the column liquid volume change independently of the solver's
iteration history. It reuses the same spatial resistance model.

## Stationary comparisons

Each phase is 100 µm deep. The gas boundary is at 298.15 K. With prescribed
bottom heat flux q_l and jump J, the exact interface temperature is the gas
boundary temperature plus (q_l + J) times the full gas resistance.
The benchmark integrates the two profiles in physical depth and compares
every cell with the finite-volume solution.

| Check | Scope | Observed result |
|---|---|---|
| Prescribed jump | 15 grids × −1200, 0, +10 and +1200 W/m² | Maximum cell error below 2.8 × 10⁻¹² K |
| Equilibrium vapor mass fraction | Same 60 profiles | Maximum absolute error below 7.0 × 10⁻¹⁵ |
| Fixed remote humidity | Three grids with two heat and humidity pairs | Maximum jump error below 3.7 × 10⁻¹¹ W/m² |

The fixed-humidity reference solves the scalar energy balance with a
100 µm stagnant gas diffusion path and the same water equilibrium function.
The numerical comparison independently uses the affine response of the
finite-volume conduction solve. It checks the coupling algebra. It does
not calibrate the vapor law.

The earlier continuous-flux diagnostic also recovers the stationary
interface temperature when paired with its own lumped source in this
particular prescribed-flux problem. The two errors cancel at the surface.
At H/Δy = 4.25 and J = +1200 W/m² the original cell error still reaches
0.01765 K. Applying that diagnostic to the exact cell averages produces
a −0.01727 K surface bias.

## One-step checks and limitations

The vented VOF probes use the existing half-cell vapor length, so their
gas resistance differs from the stationary comparison. The initial gas
fraction gives a known instantaneous driving force. The finite-step result
can differ as vapor, temperature and storage change.

At H/Δy = 4.25 with initial J = +10 W/m² and a 50 ns step, the existing
series-conduction path using the wet temperature gave −381.16 W/m².
The optional path gave +9.851 W/m². At 12.5 ns it gave +9.962 W/m².
All 15 optional single-step probes passed their balance checks. The prior
series-only path rejected the aligned weak-condensation case at the
planarity check on this build. The record preserves the failure without
assigning a transfer value.

H/Δy = 4.001 exposes strong sensitivity. The optional flux changed from
+1.35 to +5.53 W/m² as the step fell from 100 to 12.5 ns. In this shifted
grid the wet cell contains 0.1% gas and 99.9% liquid. The two fluxes
describe different time intervals. A [fixed-duration follow-up](FILM_VAPOR.md)
tests gas diffusion and the transition between mixed and face exchange. Curved drops, dry contact lines, long-time evaporation
and product coating performance remain outside the evidence.

After the [core build](EXTENSIONS.md), run the checks with a fresh output path.

```sh
python -m unittest tools.vof_checks.test_film_jump
python -m tools.vof_checks.film_jump --out runs/film_jump.json
```

[Benchmark code](../tools/vof_checks/film_jump.py) ·
[Numerical results and source hashes](../evidence/film_jump.json)
