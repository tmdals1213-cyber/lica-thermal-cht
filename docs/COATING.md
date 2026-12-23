# Transport of one nonvolatile liquid component

The opt-in [solution solver](../lica_thermal/coating.py) couples dissolved
mass to the existing vented VOF and momentum update. The baseline code paths
are unchanged. All quantities use SI units.

The optional [Marangoni coupling](MARANGONI.md) also uses the updated
liquid mass fraction and temperature to drive surface stress.

For a horizontal layer, [through-film diffusion](FILM_DIFFUSION.md) can
use the liquid centroid spacing in y. The equations below show the default.

## Equations and limits

Let M = ρₗ V α be the cell's total liquid mass, S the nonvolatile mass,
and w = S/M in a wet cell. Per accepted interval the update is

```text
S_new = S_old − sum(outward F_l w_upwind,new)
              + sum(K_face (w_neighbor,new − w_new))
F_l   = ρₗ × integrated PLIC liquid volume
K_face = Δt ρₗ D A_open min(α_left,α_right) / Δx
μ_liquid = μ_base(shear rate) exp[β (w − w_ref)]
```

Only solvent crosses the phase boundary. The transport step uses the PLIC
face integrals before solvent displacement and the final carrier storage after
evaporation or condensation. The existing implicit scalar operator solves for
w. The same step passes the concentration field into the implicit stress
solve, including rotating-wall traction and any shear-dependent base law.
The volume-fraction subsweeps share one outer solution transport step.

This wet-solution approximation uses constant density and thermal properties,
a prescribed diffusivity and, by default, the existing air/water saturation law. The
initial viscosity is matched by choosing w_ref equal to the initial liquid
mass fraction. The concentration cap is an input validity limit. A retry can
reduce the timestep, but the algorithm cannot advance through solidification.
The optional correction below modifies equilibrium vapor pressure. Dry-solid
evolution remains outside this model.

## Use

Given a configured ClosedTwoPhase flow, AirWater properties and ThermoState,
the following example uses illustrative parameters only.

```python
from lica_thermal.coating import SolutionLaw, SolutionPhaseChange, SolutionState
from lica_thermal.coating import dry_equivalent_m

law = SolutionLaw(diffusivity_m2_s=1e-9, log_viscosity_slope=4.0,
                  max_mass_fraction=0.60, reference_mass_fraction=0.10)
pc = SolutionPhaseChange(flow, thermal, law)
z = SolutionState.from_thermal(initial, flow, fraction=0.10)
z, pressure, record = pc.advance_limited(z, 5e-5, step=0)
elapsed_s = record["accepted_dt_s"]
h_eq = dry_equivalent_m(z.solute_kg, flow.grid.dx, dry_density_kg_m3=1200.)
```

Save the solute inventory together with all ThermoState fields and the next
step index on restart. The y-axis column diagnostic h_eq sums all nonvolatile
mass above a footprint, including any suspended drops. It cannot distinguish
material on the substrate from material in flight.

## Reproduce the component checks

After the [core build](EXTENSIONS.md), use these commands from the repository
root. The report writer refuses to overwrite an existing file.

```sh
python -m unittest tools.vof_checks.test_coating
python -m tools.vof_checks.coating_check --out runs/coating_check.json
```

All 13 original composition tests passed in the earlier 130-test core suite. The original
[117-test record](../evidence/extension_checks.json) remains available.
See [the additional numerical results](../evidence/coating_checks.json).

In the 0.15 ms rotating fixture the matched case conserved total solute to
reported precision. The maximum local solute residual was 5.94 × 10⁻²² kg
or less. Its peak viscosity multiplier reached 1.000000018. The final torque
was indistinguishable from passive transport. The separate contrast case
sets w_ref to zero, changing the starting viscosity. Its torque increase
demonstrates stress coupling and cannot quantify the effect of evaporation.
The tests also place the wall and interface in the same cut cell to exercise
one-step feedback with equal initial viscosity. None of these small fixtures
establishes wafer-scale coating uniformity or calibrated material behavior.

## Optional ideal solution and reference cases

Set `solute_to_solvent_molar_mass_ratio` on SolutionLaw to the dimensionless
solute/solvent molar mass ratio R. Leaving it at None retains pure-water
equilibrium. For a binary solution of a non-dissociating, nonvolatile solute
the ideal model uses [Raoult's law](https://goldbook.iupac.org/terms/view/15349).
It scales the saturation **partial pressure** by the solvent mole fraction
`(1-w) R / ((1-w) R + w)` before converting to vapor mass fraction.
The reservoir humidity remains unchanged.

The predictor transports the initial solute with the integrated PLIC liquid
flux and diffusion. The thermal iteration holds the resulting activity fixed.
The final inventory solve starts from the original mass. A shared-face source
reads liquid-side activity, and a mixed-cell source reads its local value.
The predictor adds a scalar solve per attempted interval. Reduce the timestep
and check sensitivity when composition changes quickly. A polymer solution
would need its own activity data and a valid property range.

```sh
python -m unittest tools.vof_checks.test_solvent_activity
python -m tools.vof_checks.coating_reference --out runs/new_reference.json
```

The [record](../evidence/coating_reference.json) covers two limited checks.

- In a stationary, full cut tube, a no-flux cosine mode decays as
  `exp(-π²Dt/L²)`. The volume-weighted L2 error relative to the exact
  fluctuation falls from 2.315% to 0.605% to 0.153% for 8, 16 and 32 axial
  cells as the timestep also decreases by factors of four. The cross section
  stays fixed. At 16 cells, time refinement against the semidiscrete solution
  gives orders 0.96 and 0.98. This isolates diffusion without advection.
- With w = 0.25 and R = 3, the equilibrium relative humidity is 90%.
  Both interface stencils give evaporation at 85%, no net transfer at 90%
  and condensation at 95% in a single 0.2 ms step. These checks establish
  the equilibrium limit and direction, leaving transient rates uncalibrated.
