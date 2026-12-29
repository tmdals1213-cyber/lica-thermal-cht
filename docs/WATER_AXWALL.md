# Axial development in two annuli with a conducting sleeve

[Optional solver](../lica_thermal/water_axwall.py) ·
[Radial comparison](../tools/species_checks/water_axwall.py) ·
[Tests](../tools/species_checks/test_water_axwall.py) ·
[Results including rejections](../evidence/water_axwall.json)

At the same two pressure drops, replacing a uniform 50 °C viscosity with
each stream's temperature-dependent bulk viscosity changed the calculated
inner flow by **+16.6%** and the outer flow by **−27.5%**. The heat rate
changed by **−0.69%**. These are results for a small verification case.
The two outlet temperatures are sensitive to the changes in flow even when
the total heat transfer changes little.

## Model and controls

Two fully developed laminar water streams enter at the same end of a 40 mm
section at 80 and 20 °C. The radii are 0.40, 0.75, 1.05 and 1.40 mm. A solid
sleeve with conductivity 5 W/(m K) separates the streams. The smallest and
largest radial boundaries are insulated. Both fluid-solid interfaces have
perfect thermal contact. All quantities follow increasing radius within a
section and increasing axial position along the passages.

The [transverse conduction check](WATER_CYLWALL.md) supplies the cut geometry
and interface matching. The new calculation resolves how both temperatures
develop downstream. The energy equations retain only transverse conduction
and axial advection, with no viscous heating. In a fluid,

$$
\rho c_p u\,\partial_x T=\nabla_\perp\cdot(k\nabla_\perp T).
$$

The solid has zero advection. Density, heat capacity and liquid conductivity
are fixed at 995.7 kg/m³, 4180 J/(kg K) and 0.6144 W/(m K). At fixed mass
rate, the temperature field sets the pressure loss. Under pressure control,
the two rates also change the temperature field.

Each pressure loss is a local developed-flow approximation. The cross-section
provides a resistance factor $D_j$ from an axial Stokes solve normalized by
mass rate and viscosity. The bulk temperature is a velocity-weighted average.

$$
\Delta p_j=D_j\dot m_j\int_0^L\mu(T_{b,j}(x))\,dx,\qquad
T_{b,j}=\frac{\int_{A_j} u_j T_j\,dA}{\int_{A_j}u_j\,dA}.
$$

The integral uses the trapezoid rule on the axial stations. The viscosity
table for single-phase water at 0.2 MPa absolute covers 5 to 100 °C and
uses monotone cubic interpolation. Pressure losses do not change the
property pressure. The frozen control uses the same table at 50 °C.

For prescribed losses, the initial rates use the separate inlet viscosities.
Every iteration solves the thermal problem, checks conservation, and scales
each rate by the target loss divided by the calculated loss. Both relative
pressure errors must be at most $10^{-9}$. Each stream has an invariant
velocity shape scaled by its own rate, equal inlet and outlet aperture
fluxes and zero transverse flow. This closure omits transverse viscosity
variations and axial stress corrections. It cannot validate a 3D pressure
projection, variable density, entrance hydrodynamics or turbulence.

## Discretization and conservation

The clipped triangles use quadratic elements with shared interface unknowns.
The axial transport matrix integrates $\rho c_p u N_iN_j$ with a 4 × 4
Gauss rule on the collapsed triangle. Column sums are checked against
independent velocity weights. With this matrix $B$ and the assembled
transverse conductivity matrix $K$, the axial backward Euler step is

$$
(B+\Delta x K)\,T_{i+1}=B T_i .
$$

The inlet specifies separate uniform water temperatures. Solid interior
nodes have zero advective weight. One factorization serves all axial steps
at a given pair of rates. The two solid boundary reactions independently
measure the heat passed through the sleeve. Both are checked against the
two changes in stream enthalpy at every step and after integration. Positive
heat leaves the inner stream. The energy defects use the smaller heat
capacity rate times the inlet contrast as scale, with a unit contrast
used internally for the zero-temperature-difference limit.

## Independent numerical reference

The circular calculation uses the analytical annular Poiseuille profile
integrated over concentric control volumes. It checks the integrated flow
against the exact annular conductance. Logarithmic radial resistances include
the sleeve and adjacent fluid half rings. Diagonalization of the symmetric
capacity-scaled tridiagonal system gives the continuous axial solution.
A second evaluation propagates the same modes by backward Euler to isolate
transverse error. No cut mesh or computed heat-transfer coefficient enters
the reference. The property table is shared.

Changing the radial count from 80 to 160 per passage shifts duty by 0.00034%
and the larger outlet difference by 0.000101 K. Changing the pressure
integral from 64 to 128 Gauss points shifts pressure by less than
$7\times10^{-9}$ relatively. At 0.10 and 0.15 g/s the reference gives
12.39264 W, outlets of 50.353 and 39.765 °C and losses of 145.164 and
164.834 Pa. Those unrounded losses define the pressure-controlled test.
The independent forward solution therefore gives known target rates, without
assuming that a converged pressure iteration alone proves accuracy.

### Fixed flow

The table shows maximum absolute errors across both passages and the sampled
shifts. The coarse and fine axial sweeps at 24 and 48 steps use a single
shift (0.21, 0.37) in grid cells. At 96 and 192 steps the shifts also include
(0, 0) and (0.5, 0.5). The final column compares heat with the radial solution
using the same axial step size.

| Diameter / h | Steps | Heat | Outlet (K) | Pressure | Heat at matched steps |
|---:|---:|---:|---:|---:|---:|
| 28.37 | 96 | 0.390% | 0.1155 | 0.634% | 0.0920% |
| 44.37 | 96 | 0.339% | 0.1005 | 0.382% | 0.0413% |
| 64.37 | 24 | 1.196% | 0.3546 | 0.701% | 0.0200% |
| 64.37 | 48 | 0.613% | 0.1818 | 0.408% | 0.0200% |
| 64.37 | 96 | 0.318% | 0.0943 | 0.263% | 0.0204% |
| 64.37 | 192 | 0.170% | 0.0503 | 0.188% | 0.0204% |

### Fixed pressure

At 64.37 cells across the outer diameter and 192 axial steps, the shifted
cut (0.21, 0.37) gives the following results.

| Viscosity | Inner / outer flow (g/s) | Inner / outer outlet (°C) | Heat (W) | Iterations |
|---|---|---|---:|---:|
| Frozen at 50 °C | 0.08598 / 0.20679 | 45.312 / 34.424 | 12.46755 | 1 |
| Separate bulk temperatures | 0.10024 / 0.14995 | 50.448 / 39.754 | 12.38214 | 14 |

The latter run has a maximum pressure residual below $4\times10^{-10}$,
yet the larger rate error against the reference is 0.239%. The pressure
test at 28.37 cells uses 96 axial steps. The two finer sections use 192.
All 27 accepted runs kept final relative mass defects below $4\times10^{-16}$
and the maximum normalized balance defect across iterations below
$5\times10^{-13}$.

### Limits and rejected cases

The three 28.37-cell cases at 192 steps exceeded the inlet temperature
bounds by 0.00135 to 0.00432 K at the first step. A 600-step probe reached
0.12636 K at the second step. Smaller axial steps resolve a sharper inlet
layer. Quadratic interpolation on the coarse transverse mesh can overshoot
even when bulk enthalpy balances. A nodal excursion over $10^{-9}$ K rejects
the solution without clipping. Both finer sections passed at 192 steps.
This check does not bound the field between nodes.

Separate probes rejected unresolved layers, mismatched interface cuts,
a normalized momentum defect of $8.59\times10^{-9}$ above the $10^{-9}$
threshold, and an intentionally limited one-iteration pressure solve
with a 30.59% residual. The evidence preserves every rejection. These tests
address an idealized steady co-current problem. Experimental validation
and representative exchanger geometry remain separate work.

## Reproduce from the repository root

```sh
python -m unittest tools.species_checks.test_water_axwall
python -m tools.species_checks.water_axwall --out build/axwall_comparison.json
python tools/validation_status.py --check
```

Choose a new output path. The JSON records signed relative errors except
for absolute-temperature differences in kelvins.
