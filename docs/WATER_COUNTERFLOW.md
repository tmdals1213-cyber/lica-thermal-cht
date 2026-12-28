# Two pressure drops and one heat duty

[Model](../lica_thermal/water_counterflow.py) ·
[Checks](../tools/species_checks/test_water_counterflow.py) ·
[Recorded results](../evidence/water_counterflow.json)

For this one-dimensional water model, increasing the prescribed conductance
UA from 0.12 to 0.20 W/K **reduced heat duty by 3.93% at fixed pressure
drops**. Holding both mass rates at their 0.12 W/K values instead increased
duty by 4.82%. The difference is large compared with the grid errors below.
The three conductances are sample points. They do not locate an optimum.

## Operating conditions

Two round passages each have length 100 mm and diameter 0.5 mm. Water enters
at 80°C and 20°C. Static pressure drops in the respective flow directions are
135 and 155 Pa, each with zero outlet gauge. The property lookup uses the
same single-phase [0.2 MPa water law](WATER_ENERGY.md) on each side over
5–100°C. It evaluates viscosity, density and heat capacity at each stream's
own temperature. Gauge pressure changes do not modify the property table.

The following values come from independent temperature collocation. Each
pair lists the hot stream first. The last row prescribes both mass rates
and reports the pressures required to maintain them.

| UA (W/K) | Δp (Pa) | Mass rates (mg/s) | Outlets (°C) | Minimum local gap (K) | Duty (W) |
|---:|---:|---:|---:|---:|---:|
| 0.035 | 135 / 155 | 4.47507 / 3.68584 | 43.638 / 64.202 | 15.798 | 0.681219 |
| 0.120 | 135 / 155 | 3.70743 / 3.77223 | 26.472 / 72.629 | 6.472 | 0.830351 |
| 0.200 | 135 / 155 | 3.30520 / 3.55174 | 22.315 / 73.697 | 2.315 | 0.797709 |
| 0.200 | 139.801 / 153.483 | 3.70743 / 3.77223 | 23.888 / 75.162 | 3.888 | 0.870395 |

At fixed pressures the hot stream cools further, its average resistance
increases and its mass rate falls by 10.85%. The cold rate falls by 5.85%.
Outlet temperatures alone can mislead. The two outlets are at opposite
ends and local hot temperature exceeds local cold temperature everywhere.
In the fixed-rate comparison the hot side needs 4.80 Pa more pressure.
Replaying the two inferred pressures with 128 cells recovers both rates and
the corresponding duty within 0.0008% relative error.

### Which property matters here?

With density held at 995.7 kg/m³ on both sides and viscosity still varying,
the duty falls from 0.837820 to 0.803806 W (−4.06%). Freezing viscosity at
each inlet in the independent solver while retaining variable density gives
0.581497 and 0.580686 W (−0.14%). With both viscosity and density frozen,
mass rates stay fixed and the corresponding duties are 0.593114 and
0.593377 W. Each control changes the operating point. The effects overlap
and cannot be added to assign a contribution to each property.

## Discrete equations and checks

Let x run from 0 to 1 in the hot flow direction. The cold inlet is at 1.
F is cumulative heat removed from the hot stream in watts with F(0) = 0
and Q = F(1). The bulk enthalpies relative to their own inlets obey

    h_h = −F / m_h                 h_c = (Q − F) / m_c
    g = T_h − T_c                  F_i − F_(i−1) = UA (g_i + g_(i−1)) / (2 N)

Here m denotes mass rate. A sparse Newton step uses the integrated cp
spline and dT/dh = 1/cp. Its last column accounts for the dependence of
all cold temperatures on Q. Thermal conductance is uniform per length.
There is no specified uniform heat source.

Each trial pair of positive mass rates uses the [single-line friction
stencil](WATER_MASSLINE.md) and two native mass projections. In each flow
direction the pressure balance between adjacent pressure stations is

    Δp = 32 Δs G (μ/ρ)_mid / D² + (4/3) G² Δ(1/ρ),   G = m / area.

The midpoint uses pressure-station enthalpies. Both port half intervals
are included. The steady storage term is zero. The same corrected face
mass rates reconstruct the enthalpy fluxes and refresh momentum. Volume
flow is m/ρ at that face. Fixed density overrides all density evaluations,
including inlet estimates. The projection pseudo-step has no physical
time meaning. The outer solve varies log rates from the two isothermal
Poiseuille estimates to match pressures. It finds a local solution only.

The returned hot and cold arrays each run from inlet to outlet. Reverse
the cold array to compare temperatures at the same x. The cellwise audit
compares hot loss, cold gain and the conductance times mean local gap.
Across 25 grid runs the largest relative mass defect was below 2.2×10⁻¹⁴,
the relative pressure mismatch below 1.5×10⁻¹⁴ and the largest local heat
discrepancy below 1.8×10⁻¹⁵ W. Maximum bulk Reynolds number was 32.2.

## Independent comparisons and failures

* Constant properties give the Poiseuille rates and counterflow ε–NTU
  solution. With capacity ratio one, ε = NTU/(1+NTU). At 128 cells the
  relative duty errors were under 10⁻¹¹ for equal capacity rates and
  10⁻⁶ for unequal capacity rates.
* [Temperature collocation](../tools/species_checks/water_counterflow.py)
  solves dT/dx = −UA g/(m cp) for each stream in the common coordinate,
  with two integrated friction states and acceleration evaluated at the
  endpoints. The duty is the integral of UA g. This shares the property
  interpolants and physics, with a separate spatial method and no use of
  the enthalpy inverse or pressure projection. Changing collocation tolerance
  from 2×10⁻⁹ to 2×10⁻⁸ changed rates and duty by less than 3×10⁻¹⁰ relative
  in the five pressure cases.
* At 0.20 W/K with variable density, the absolute duty error in percent
  fell from 0.42556 to 0.11148, 0.02849, 0.00719 and 0.00181 on 8, 16,
  32, 64 and 128 cells. All five 128-cell cases were within 0.002% in
  both rates and duty and 0.0001 K in outlet temperatures.
* At 0.20 W/K the initial two-cell trial exceeded the liquid table and
  the four-cell trial reversed the local temperature difference. Both
  were rejected. These trial failures give no evidence of physical flow
  reversal. A single heat update left 2.64×10⁻⁴ W of cell residual on 32
  cells. A single pressure trial also failed. The frozen-viscosity
  reference needed inlet-based rate guesses to avoid a Newton trial
  outside the liquid table. The code never extrapolates the table.

This is a steady, locally developed laminar bulk comparison with supplied
UA. The model omits axial conduction, entrance effects, radial variation,
viscous heating and kinetic energy in the thermal balance. It does not
resolve the wall or predict UA, select a stable branch or validate the
performance of a three-dimensional exchanger. A geometry change could
alter conductance and hydraulic resistance together.

Use a [fresh core build](EXTENSIONS.md) and a new output path.

```sh
python -m unittest tools.species_checks.test_water_counterflow
python -m tools.species_checks.water_counterflow --out runs/water_counterflow.json
```
