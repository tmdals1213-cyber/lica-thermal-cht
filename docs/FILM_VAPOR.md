# Vapor diffusion across the last wet cell

In the fixed-depth benchmark at H/Δy = 4.001 the top wet cell is **99.9%
liquid and 0.1% gas**. Moving the bottom cut while keeping both phase
depths fixed puts the thin gas segment above the liquid. The old normal
diffusion link shrinks in proportion to the gas fraction, even though
the entire horizontal face above the segment is open to gas. With fixed
vapor fractions and no flow, the computed steady flux at this offset
was only 0.399% of the exact flux.

## Use

```python
from lica_thermal.vof_phase import AirWater, VentedPhaseChange

prop = AirWater(298.15, .8, flat_film_conduction=True,
                flat_film_jump=True, flat_film_vapor=True)
pc = VentedPhaseChange(flow, prop)
```

Use an unbroken, level liquid layer, a planar floor and gas above. This
optional path builds on the [heat jump](FILM_JUMP.md) and defaults off.
The trials also use [pressure refinement](PRESSURE_REFINEMENT.md). The
flow, vent, phase storage, pressure support and lateral diffusion retain
their existing definitions. The test concerns water and a gas of constant
density. It does not establish performance on curved surfaces, moving
contact lines, spinning wafers or an actual coating fluid.

## Geometry and coupling

Let d be the gas thickness within an open cell, A the horizontal area
and D the gas diffusivity. The new normal diffusion coefficient between
two gas-bearing cells is ρ D A / ((d₁ + d₂)/2). The vent uses d/2. A
mixed-cell interface uses d/2 from the interface to the gas centroid.
In the narrow face switching band the existing upper receiver retains
the source. Its distance is the remaining lower gas depth plus half the
upper gas depth. A lower pocket inside this band has no direct source.
Its local vapor value can be inaccurate even with the correct net flux.

A short path makes the thermal and vapor iteration stiff. The optional
path starts at weight 0.25 and applies scalar Aitken relaxation to the
vector of signed local and face transfer residuals. The weight is bounded
between 0.01 and 1. The 40-iteration limit and the physical acceptance
criteria are unchanged. The fixed-weight controls use the new geometry
with weight 0.75. Two hit the iteration limit and one left the valid
temperature range of the saturation law.

The [balance audit](../lica_thermal/phase_balance.py) recovers latent
energy from the integrated volume lift divided by (1/ρₗ − 1/ρ_g) and
multiplied by latent heat. It also reports the liquid volume estimate
and checks the liquid balance. The two estimates differed by at most
3.37 × 10⁻²⁰ J per column in the accepted probes. Subtracting two liquid
fractions close to one and then evaluating transfer through a short
gas path amplified roundoff. Replaying that calculation gave a maximum
total latent defect of 5.69 × 10⁻¹⁶ J. The expansion-based replay gave
at most 8.79 × 10⁻²⁰ J. Both results are recorded.

## Fixed-interface comparison

A stationary gas slab of depth H = 100 µm has vapor mass fraction 0.020
at the interface and 0.021 at the vent. Its steady profile is linear.
Across 14 grids the maximum absolute relative flux error of the new
path was below 10⁻⁸. At H/Δy = 4.000099 the remaining gas pocket still
had a mass-fraction error of 0.000125.

For startup the entire slab initially has the vent value. Set
Fo = D t / H² and λₙ = (nπ)². Integrating the Dirichlet sine series
gives the mean transfer up to t divided by the steady transfer.

    F = 1 + (1/3 − Σ 2 exp(−λₙ Fo) / λₙ) / Fo,   n ≥ 1

For the comparison with identical time discretization replace the
exponential by (1 + λₙ Fo / M)⁻ᴹ for M backward Euler steps. The table
shows signed errors in the mean transfer for M = 32 and D = 2.5 × 10⁻⁵ m²/s.

| H/Δy | Duration | Original vs continuous | Gas centroid vs continuous | Gas centroid vs matched time |
|---|---|---:|---:|---:|
| 4.001 | 100 ns | −98.60% | −87.46% | −87.41% |
| 16.001 | 100 ns | −99.63% | −57.66% | −57.49% |
| 64.001 | 100 ns | −99.82% | −7.48% | −7.12% |
| 4.001 | 10 µs | −99.80% | −19.86% | −19.54% |
| 64.001 | 10 µs | −99.10% | −0.45% | −0.062% |

At 100 ns the diffusion length √(D t) is about 1.58 µm. Even the finest
cells here are about 1.56 µm high. Recovering the steady resistance alone
cannot resolve that initial transient.

## Short coupled checks

All requested intervals end at 100 ns. The uniform initialization uses
the same vapor field as the prior single-step trial. Its +10 W/m² scale
defines the initial half-cell driving difference. The linear control
uses this scale to set a spatial slope. Neither imposes the final flux.
Positive flux indicates condensation.

| Uniform initialization, eight steps | Original mean W/m² | New mean W/m² |
|---|---:|---:|
| 4.000099, face | 9.964 | 9.963 |
| 4.000101, mixed | 0.157 | 10.373 |
| 4.001, mixed | 1.539 | 11.321 |

The difference across the switching threshold fell from 9.807 to 0.411
W/m². The remaining discontinuity matters. At 4.001 the new mean was
11.270 W/m² for one step and 11.321 for eight. With linear initialization
it was 10.299 for eight. These are sensitivity checks of the coupled
solver. The fixed-slab reference above excludes motion and latent feedback.

Of 42 new coupled intervals in the main comparison, 39 reached 100 ns.
The planarity guard rejected uniform startup at 4.05 with four and eight
steps and at 4.25 with eight. No interval average was assigned to partial
runs. All 42 original intervals and three extra evaporation controls
finished. The [sidewall comparison](FILM_PLANARITY.md) reproduces the
three rejections and checks a separate lateral symmetry setup. Longer
coupled calculations remain unverified.

After the [core build](EXTENSIONS.md), use a new output path.

```sh
python -m unittest tools.vof_checks.test_film_vapor
python -m tools.vof_checks.film_vapor --out runs/film_vapor.json
```

[Gas paths](../lica_thermal/film_vapor.py) ·
[Reproduction](../tools/vof_checks/film_vapor.py) ·
[Results with source hashes and rejected cases](../evidence/film_vapor.json)
