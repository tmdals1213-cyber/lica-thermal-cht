# Fully developed flow and heat transfer on annular cuts

[Section solver](../lica_thermal/water_annulus.py) ·
[Independent comparison](../tools/species_checks/water_annulus.py) ·
[Tests](../tools/species_checks/test_water_annulus.py) ·
[Recorded data](../evidence/water_annulus.json)

A 0.2 mm water gap on a 61.8 µm Cartesian grid has only 3.237 cells across
it. The worst pressure-drop error across three translations fell from
10.67% with linear elements to 0.073% with quadratic elements. The worst
mean Nusselt-number error fell from 2.48% to 0.044%. Both calculations used
the same polygonal boundaries. The quadratic solution added edge unknowns
and the peak local heat-flux error still reached 12.83%.

## Problem and controls

An outer radius b of 1 mm surrounds a concentric inner radius a of 0.5 or
0.8 mm. Both walls are stationary and impermeable. Flow is steady, laminar
and fully developed. Each section carries 0.1 g/s. Water density is fixed
at 995.7 kg/m³, dynamic viscosity at 0.0007972 Pa s, conductivity at
0.6144 W/(m K) and specific heat at 4180 J/(kg K). The hydraulic diameter
is 2(b − a). The two nominal bulk Reynolds numbers are 53.24 and 44.36.

In each thermal calculation one wall is insulated. The active wall has
uniform temperature around its perimeter and the same axial temperature
slope as the mixed bulk. Their difference is +2 K for the recorded cases.
Heat input per unit length is an output. The heat-transfer coefficient is
derived from this input and the actual cut perimeter. Heating the other
wall is a separate boundary-value problem. The tests also reverse heat flow.

```python
from lica_thermal.water_annulus import AnnularSection

s = AnnularSection(inner_m=.0008, outer_m=.001, spacing_m=.002/32.37,
                   mass_kg_s=.0001, shift_cells=(.21, .37), quadratic=True)
r = s.solve(active='inner', wall_minus_bulk_K=2.)
print(s.momentum['gradient_Pa_m'], r['Nu'], r['duty_W_m'])
```

## Equations on the cut section

[DevelopedBore](WATER_BORE.md) clips both axial face triangles at each
aperture. The signed field is min(r − a, b − r). The two boundary loops
must each be connected, with degree two at each boundary vertex. Geometry
checks compare the original tetrahedral cuts and the transverse mesh.

For positive pressure gradient magnitude G, the momentum problem is
−μ ∇²u = G with u = 0 at both walls. The unit-gradient solution is scaled
to volume rate V = ṁ/ρ. The two axial faces of every cell have identical
integrated flux and transverse flow vanishes. No pressure correction is
needed under this constraint. The reported 100 mm pressure drop is G
times 0.1 m. Only one extruded layer is discretized.

The default uses the linear section solve. With `quadratic=True`, both
velocity and temperature have a shared degree of freedom at each edge
midpoint. Exact midpoint quadrature integrates the stiffness and volume
flow on each straight-sided triangle. The quadratic mass matrix integrates
products of velocity and temperature basis functions. Corner basis
functions can have negative thermal weights. The net transported volume
must be positive on every wet aperture.

Let θ = Tw − T. Normalize axial enthalpy increase to 1 W/m and solve

    −k ∇²θ = u / V
    θ = 0 at the active wall,    ∂θ/∂n = 0 at the insulated wall
    R = ∫ u θ dA / V,            Qʹ = (Tw − Tb) / R
    dTb/dx = Qʹ / (ṁ cp),        h = 1 / (P R),    Nu = h Dh / k

Here R is per-length resistance in m K/W and P is the active cut perimeter.
The returned temperature differences are scaled to the requested duty.
Wall reactions from constrained equations give integrated shear forces
and heat rates. The raw gradients are evaluated independently along the
inward normal at each segment midpoint. They are left unscaled to expose
local error. The comparisons use length-weighted RMS and the largest
absolute segment error relative to the exact active-wall flux or shear.

## Independent radial solution

With C = (b² − a²)/ln(b/a), integration of axial momentum gives

    G = 8 μ V / {π [b⁴ − a⁴ − C (b² − a²)]}
    u(r) = G [b² − r² − C ln(b/r)] / (4 μ)
    τi = G (C/a − 2a)/4,        τo = G (2b − C/b)/4

Define F(r) as the fraction of volume flow between a and r. For unit
heat input the radial heat rate crossing r equals the fraction of
flow still to heat. That fraction S is 1 − F for inner heating and F
for outer heating. Integrating radial conduction and averaging the
temperature drop with the velocity profile gives

    R = ∫[a,b] S(r)² / (2 π k r) dr

The reference integrates the analytic velocity primitive and evaluates
this last integral with Gauss quadrature. Changing from 48 to 24 points
changed Nu by less than 5×10⁻¹⁴ relative.

| a/b | Δp over 100 mm (Pa) | Inner / outer shear (Pa) | Nu for inner / outer heating | Duty for inner / outer heating (W/m) |
|---:|---:|---:|---:|---:|
| 0.5 | 161.832 | 0.47095 / 0.37139 | 6.18101 / 5.03653 | 23.861 / 38.886 |
| 0.8 | 2122.013 | 2.21028 / 2.05140 | 5.57849 / 5.23654 | 86.141 / 101.075 |

## Grid and interface sensitivity

The following values are maximum absolute relative errors in percent for
shifts (0, 0), (0.21, 0.37) and (0.5, 0.5) in cell units. Each pair is
linear / quadratic. Wall metrics include both choices of active wall.

| a/b | Gap cells | Δp | Mean shear | Nu | Wall flux RMS | Wall flux peak |
|---:|---:|---:|---:|---:|---:|---:|
| 0.5 | 4.0925 | 6.82 / 0.413 | 8.30 / 0.269 | 2.47 / 0.310 | 11.67 / 4.69 | 28.04 / 31.43 |
| 0.5 | 8.0925 | 1.81 / 0.117 | 2.20 / 0.079 | 0.591 / 0.088 | 5.14 / 1.65 | 11.08 / 12.61 |
| 0.5 | 16.0925 | 0.474 / 0.031 | 0.576 / 0.022 | 0.139 / 0.023 | 2.58 / 1.05 | 5.38 / 11.09 |
| 0.8 | 1.637 | 43.75 / 5.62 | 40.88 / 3.10 | 5.08 / 2.05 | 28.82 / 16.80 | 67.77 / 56.59 |
| 0.8 | 3.237 | 10.67 / 0.073 | 11.21 / 0.048 | 2.48 / 0.044 | 7.79 / 2.30 | 23.66 / 12.83 |
| 0.8 | 6.437 | 2.79 / 0.019 | 2.93 / 0.013 | 0.660 / 0.013 | 2.80 / 0.71 | 8.59 / 5.43 |

At 3.237 cells across the gap the two spaces have 684–708 and 2340–2436
nodes including prescribed values. This compares accuracy on identical
cuts. Runtime and memory at equal cost remain untested. A smaller mean
error can coexist with a larger peak error. For a/b = 0.5, the maximum
local flux error increased on all three grids.

Across 36 flow and 72 thermal solves, relative mass and total heat
defects were below 3×10⁻¹⁶ and 8.2×10⁻¹⁴ respectively. These algebraic
checks do not bound the spatial errors in the table.

### Numerical failures and limits

* A gap no wider than one grid diagonal is rejected before clipping.
  A cut at 16.00000001 cells across the outer diameter produced an
  unresolved triangle for a/b = 0.5 with zero shift.
* At 16.000001 cells the quadratic mass defect was 2.2×10⁻¹⁶ while the
  force defect reached 6.84×10⁻⁹, exceeding the 10⁻⁹ limit. At 16.00001
  cells the outer heating case overshot the wall by 3.50×10⁻⁷ of the
  bulk difference and was rejected. The 16.001-cell probe passed. Near
  these cuts the first failing check may depend on the sparse backend.
* No entrance development, property feedback, wall conduction, axial
  conduction or viscous heating is included. This comparison establishes
  a fluid-side resistance for these fully developed conditions only.
  Coupling through a solid and applications to three-dimensional passages
  require separate tests.

After a [fresh core build](EXTENSIONS.md), choose an unused report path.

```sh
python -m unittest tools.species_checks.test_water_annulus
python -m tools.species_checks.water_annulus --out runs/water_annulus.json
```
