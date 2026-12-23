# Transport of one nonvolatile liquid component

The opt-in [solution solver](../lica_thermal/coating.py) couples dissolved
mass to the existing vented VOF and momentum update. The baseline code paths
are unchanged. All quantities use SI units.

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
a prescribed diffusivity and the existing air/water saturation law. The
initial viscosity is matched by choosing w_ref equal to the initial liquid
mass fraction. The concentration cap is an input validity limit. A retry can
reduce the timestep, but the algorithm cannot advance through solidification.
There is no solvent activity correction or dry-solid evolution.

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

All 13 added tests passed in the 130-test core suite. The original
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
