# Wall temperature profiles at a heated annulus inlet

A smaller temperature excursion on the first slab did not predict a more
accurate outlet temperature. The [48 comparisons](../evidence/water_crossramp.json)
separate a change in the applied heating from a change in axial spacing.

## Prescribed walls and water properties

`slab_walls` integrates each continuous piecewise linear wall temperature
over each slab, splitting the integral at all interior knots. It returns
the two length averages. Both profiles must span the march, with all values
inside the liquid table. This preserves the integral of the prescribed
temperature. The heat rate still depends on the solution.

The optional `march` passes the averages to the existing
[conservative march](WATER_CROSSMARCH.md). Here the mass flow is 0.1 g/s,
the volume flow is mass flow divided by 995.7 kg/m³, and the heat capacity
and conductivity are fixed at 4180 J/(kg K) and 0.6144 W/(m K). The local
triangle temperature sets viscosity at all three momentum quadrature points
from the 0.2 MPa liquid table. The axial solve normalizes the velocity to
the prescribed flow. Transverse fluxes enforce continuity. The heat balance
uses backward axial differencing, upwind transverse enthalpy and RT0 heat
fluxes. [BoundedMu](WATER_CROSSBOUND.md) retries a failed temperature bound
using local resistance changes and a fresh energy solve. No temperature is
clipped.

Water enters at 303.15 K. The outer wall stays at 303.15 K. The outer
radius is 1 mm and the length is 10 mm. The standard mesh has 16 equal
slabs. Only the first of these is halved in the split case.

| Case | Inner wall | First slab (mm) | First mean (K) |
| --- | --- | ---: | ---: |
| Step | 353.15 K from the inlet | 0.625 | 353.150 |
| Ramp | 303.15 to 353.15 K over 2.5 mm, then constant | 0.625 | 309.400 |
| Split | Same physical ramp | 0.3125 | 306.275 |

For each case the [independent radial calculation](WATER_CROSSMARCH.md)
uses the same axial widths and a separate antiderivative of the wall
profile. For a unit ramp of length R starting at zero, the integral to x
is x²/(2R) up to R and x − R/2 thereafter. Increasing the reference from
512 to 1024 rings changed the reported bulk temperatures by less than
0.00076 K, inner duties by less than 0.00034 W and pressure losses by
less than 0.00023 Pa. The reference shares the axial discretization.

## What changed

The two gaps, three cases, two transverse resolutions and three grid
offsets give 36 first-slab runs. Another 12 runs cover the full length at
a shift of (0.21, 0.37) cells. The table uses this shift and a 0.2 mm gap.
The first two diagnostics are maxima over energy calls on the first slab,
including iterations. The last three columns compare full-length results
with their own 512-ring reference. Positive heat enters the water.

| Cells per diameter | Case | Raw excursion (K) | Corrected area (%) | Bulk error (K) | Inner duty error (W) | Pressure loss error (%) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 16.37 | Step  | 0.53358 | 19.98 | −0.952 | −0.285 | +6.30 |
| 16.37 | Ramp  | 0.06670 | 19.98 | −0.960 | −0.312 | +6.31 |
| 16.37 | Split | 0.03810 | 36.91 | −0.961 | −0.313 | +6.35 |
| 32.37 | Step  | 0 | 0 | −0.255 | −0.066 | +0.81 |
| 32.37 | Ramp  | 0 | 0 | −0.246 | −0.070 | +0.82 |
| 32.37 | Split | 0.00046 | 9.20 | −0.246 | −0.071 | +0.84 |

The ramp changes the input. At 16.37 cells per diameter it reduced the
initial excursion eightfold while leaving the outlet error near 0.96 K.
At 32.37 cells per diameter splitting the ramp's first slab triggered a
correction at all three offsets for this gap. The unsplit ramp needed none.
For the wider 0.5 mm gap at the same shift and 16.37 cells per diameter,
splitting increased the first excursion from 0.00173 K to 0.01085 K.
A shorter slab also changes the relative weights of axial advection and
transverse conduction. Refining just the inlet cannot guarantee bounded
temperatures.

Corrections occurred in 21 of 36 inlet runs and 7 of 12 full runs.
All 48 finished with at most two retries per heat solve. The largest
corrected region covered 49.2% of the section and 53.9% of the volume
flow. Peak normalized mass imbalance was below 6.8e-13, the shared slab
enthalpy discrepancy below 3.6e-15 W and the overall energy imbalance
below 5.4e-15 W. A forced iteration limit checks the rejection path
separately. This comparison covers fixed-density laminar sections with
prescribed temperatures. Wall contact, variable density, full 3D stress,
pressure correction and application accuracy remain open.

## Reproduce

Choose a new file for every run.

```sh
python -B -m unittest tools.species_checks.test_water_crossramp
python -B -m tools.species_checks.water_crossramp --out crossramp_001.json
python -B tools/validation_status.py --check
```

```python
import numpy as np
from lica_thermal.water_annulus import AnnularSection
from lica_thermal.water_crossbound import BoundedMu
from lica_thermal.water_crossramp import march

section = AnnularSection(inner_m=.0008, outer_m=.001, spacing_m=.002/32.37,
                         mass_kg_s=.0001, shift_cells=(.21, .37), quadratic=True)
model = BoundedMu(section)
result = march(model, np.linspace(0., .01, 17), np.full(model.flow.n, 303.15),
               [0., .0025, .01],
               [[303.15, 303.15], [353.15, 303.15], [353.15, 303.15]])
```
