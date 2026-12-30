# Heat transport across annular cut triangles

[Solver](../lica_thermal/water_crossheat.py) · [Manufactured solution](../tools/species_checks/water_crossheat.py) · [Checks](../tools/species_checks/test_water_crossheat.py) · [Numerical evidence](../evidence/water_crossheat.json)

## Question and scope

How much does the axial sampling of the source and wall temperatures affect
the wall duty when a change in viscosity redistributes flow across a gap?
The optional test uses the same triangles as [the transverse flux
reconstruction](WATER_CROSSFLUX.md). It marches the energy equation on a
stationary extruded section. The axial coordinate is spatial. There is no
physical time integration.

The tube is 40 mm long with outer radius 1 mm and inner radius 0.5 or
0.8 mm. The mass flow is 0.1 g/s. The constant reference values are
995.7 kg/m³, 4180 J/(kg K) and 0.6144 W/(m K). A single volume rate
$Q=\dot m/\rho$ sets both axial profiles. Enthalpy is $c_p(T-T_{ref})$.
Only viscosity varies. [The section solver](WATER_ANNULAR_MU.md) uses the
0.2 MPa single-phase table and shape-function temperatures at triangle
quadrature points, with prescribed inner and outer wall temperatures.
The wall pair changes linearly from (353.15, 293.15) to (313.15, 333.15) K.
The computed energy field does not update those velocity profiles.

## Discretization

Each call to CrossHeat.advance takes two no-slip axial P2 velocity fields,
the axial step, inlet temperatures by triangle, two prescribed wall
temperatures and a volumetric heat source by triangle. All inputs are SI.
For the default backward scheme, evaluate the walls and source at the
downstream station. For midpoint, evaluate them at the slab centre.
Conductivity is constant, axial diffusion and viscous heating are omitted.
The midpoint rule is centred in space and can oscillate for stiff modes.
It does not guarantee monotonicity.

For one slab the stage temperature is
$\theta_s=\alpha\theta_1+(1-\alpha)\theta_0$, with $\theta=T-T_{ref}$.
The choices are $\alpha=1$ and $1/2$. Let $B$ map uniquely oriented
edge fluxes to signed triangle outflows and $M$ be the RT0 mass matrix.
The conductive edge unknown $j$ is in K, with power $k\Delta x j$.
The weak Fourier law is

$$M j - B^T\theta_s = -\theta_{\mathrm{wall}}.$$

The wall vector is zero on interior edges. Exterior edges have their own
conductive degrees of freedom and zero advective flow. Each shared edge
uses one upstream triangle for both owners. The triangle energy balance is

$$
\rho c_p (q_1\theta_1-q_0\theta_0+
\sum_e q_{e,\mathrm{out}}\theta_{s,\mathrm{up}})
+ k\Delta x (Bj)_i = \dot q_i A_i \Delta x .
$$

The recovered transverse edge rates already include the slab length.
Wall duty is positive into the fluid. The post-solve audit sums the signed
advective and conductive edge powers in every triangle, and checks the two
walls and the inlet-to-outlet enthalpy change separately. The mass checks
include every triangle, Cartesian cut-cell and the redundant constraint.
The imposed density cancels out of continuity. A change to variable density
would require consistent mass fluxes in momentum and energy.

## Independent reference

Write $s=\log(r/a)/\log(b/a)$ for inner radius $a$ and outer radius $b$.
The prescribed exact temperature $T=(1-s)T_i(x)+s T_o(x)$ is radially
harmonic. Its radial conductive heat can be large even when the net wall
input is zero. The analytical inner duty is
$2\pi k L\langle T_i-T_o\rangle/\log(b/a)$, and the outer duty has
opposite sign.

The independent [radial quadrature](../tools/species_checks/water_crossflux.py)
integrates circular Stokes flow using viscosity moments to get the
cumulative volumetric fraction $F$. The source uses
$u=Q F_r/(2\pi r)$ and $v=-Q F_x/(2\pi r)$, hence
$\dot q=\rho c_p(u T_x+v T_r)$. It uses no discrete cut flux or energy
residual. The centred derivative increments are one ten-thousandth of the
gap and length. At the exit the analytic wall schedule extends across the
derivative stencil. The source is interpolated from 513 radial samples.
Centroids just outside the true circle due to chordal clipping use the
nearest wall radius. The evidence counts these samples.

The reference bulk temperature comes from integrating $T\,dF$ by parts
with 96 Gauss points. Using 160 changes the end-to-end duty by less than
$4\times10^{-12}$ W. Halving both derivative increments and radial spacing
at 32.37 cells, four slabs and shift (0.21, 0.37) changes the computed
enthalpy gain by less than $2\times10^{-6}$ W. This tests quadrature
sensitivity. The two solutions share the same water property law.

## Results and limits

Midpoint axial sampling, four slabs. Values are maxima across three grid
offsets. RMS uses the outlet volume rate per triangle at each station and
equal weighting of the four station means of squared error.

| Gap (mm) | Cells across diameter | RMS (K) | Outlet RMS (K) | Maximum absolute inner duty error (W) |
|---|---:|---:|---:|---:|
| 0.5 | 16.37 | 0.2961 | 0.1518 | 0.0457 |
| 0.5 | 32.37 | 0.0818 | 0.0450 | 0.0052 |
| 0.5 | 64.37 | 0.0221 | 0.0123 | 0.0014 |
| 0.2 | 16.37 | 0.6822 | 0.4655 | 0.2394 |
| 0.2 | 32.37 | 0.1810 | 0.1083 | 0.0612 |
| 0.2 | 64.37 | 0.0473 | 0.0294 | 0.0270 |

Entries are rounded up. The narrow gap at the coarsest spacing has only
1.64 cells through the gap. Its enthalpy gain ranges from 0.0847 to
0.3542 W across offsets despite tight conservation. At 64.37 cells it
ranges from 0.2111 to 0.2135 W against 0.21223 W. The wide-gap reference
is 2.26897 W. Agreement in net gain alone can hide two large wall errors.

The axial comparison at 32.37 cells, shift (0.21, 0.37), reveals a distinct
bias. At four slabs, downstream sampling halves the integrated analytical
inner duty for this linear schedule. It samples a mean wall difference of
10 K instead of 20 K. The JSON separates the analytical stage integral
from the further numerical mismatch. Midpoint integrates the linear drive
exactly. It does not always give smaller temperature errors. For the narrow
gap, the four-station RMS is 0.177 K with midpoint and 0.091 K with
backward. The backward outlet error is larger (0.123 versus 0.105 K).
One slab or a single temperature norm is a poor selection criterion.

The negative control omits $v T_r$ from the reference source while retaining
transverse transport. For the narrow gap, RMS decreases to 0.089 K, but the
inner duty error changes from +0.060 W to −0.144 W. For the wider gap the
same omission changes the error from −0.005 to −0.175 W. Keep the wall
balance check even when the temperature field looks accurate.

The 40 main report rows include two repeated four-slab anchors. Across
these rows the largest absolute triangle energy defect was below
$6.5\times10^{-17}$ W and the integrated imbalance below
$1.3\times10^{-14}$ W. The maximum normalized mass check was below
$1.1\times10^{-12}$. The three separate stress probes still reject a gap
crossed by a diagonal, an unresolved triangle, and a momentum force
residual above the original limit. No tolerance was relaxed.

This is a manufactured comparison with prescribed local profiles. The
discrete recovery imposes continuity, without a transverse momentum equation
or a 3D pressure correction. Two-way viscosity feedback, solid walls,
general exchanger geometry, unsteady flow and experimental validation
remain separate tasks.

## Reproduction

Use a fresh output path.

```sh
python -m unittest tools.species_checks.test_water_crossheat
python -m tools.species_checks.water_crossheat --out build/crossheat_comparison.json
python tools/validation_status.py --check
```
