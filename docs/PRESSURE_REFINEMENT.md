# Pressure correction near rest

A predictor that is almost entirely a pressure gradient leaves very little
circulating flow after projection. The relative continuity test then compares
two small quantities. In three of the four initially still
[film probes](FILM_THERMAL.md), the last native pressure solve performed zero
iterations. The absolute right-hand side had fallen below the PCG early
return threshold even though the relative continuity test still failed.

## Optional path

Pass `scale_pressure_corrections=True` to `ClosedTwoPhase` in
[vof_flow.py](../lica_thermal/vof_flow.py). The default is off. This affects
only closed residual solves. The predictor solve, PLIC fluxes, open vent
projection, physical phase sources and native solver are unchanged.

Let Q* be the initial face volume flux and e the current sum of outgoing
volume fluxes per cell. After the usual component compatibility check,
multiply the signed correction RHS by 2^s with

    s = clamp(exponent(max |Q*|) - exponent(max |e|), 0, 500)

Here exponent is the binary exponent from frexp. Divide both the returned
pressure increment and all three integrated face corrections by 2^s before
accumulation. The projection log reports the largest s as max_pressure_shift.
Keep the original three solves, native relative tolerance 2e-14 and both
checks on the reconstructed physical flux Q and fluid volume V.

    max |e| <= 3e-12 max |Q|
    max (dt |e| / V) < 1e-12

A zero correction that leaves either criterion unmet still fails. Scaling
cannot rescue every small first solve, recover underflowed data or ensure
that disconnected pockets with disparate flux scales all benefit.

## Discrete reference

On a 3 × 9 × 3 staggered mesh with a half-height bottom cut, prescribe a
nonuniform pressure p and a divergence-free four-face gas loop Q0. Construct
each predictor velocity from its shared area A and adjacent cell masses.

    u* = Q0 / A + dt A (p_R - p_L) / ((m_L + m_R) / 2)

The exact projected fields are Q0 and p up to a constant. This construction
uses no numerical pressure solution. The pressure amplitudes are 1 and 2^-60
Pa, with loop amplitudes 1, 2^-18 and 0 times the peak gradient flux.
The small amplitude tests numerical scaling. Across the six optional solves
the maximum face flux error divided by peak predictor flux was 1.29e-15 or
less. The maximum gauge-adjusted pressure error divided by pressure range
was below 5.27e-13. The weak-loop case at the smaller pressure failed the
default continuity test. A zero predictor and a deliberately ineffective
correction are separate guard tests.

## One-step coupling checks

The original [temperature fixture](../tools/vof_checks/film_thermal.py)
uses a 100 µm liquid layer, a 100 µm gas layer and two thermal conductance
models. The still cases below report max |e| / max |Q| on the closed solve.
Each rejected row records the last attempted residual only. No downstream
transfer or temperature is inferred for a rejected state.

| dt (µs) | Conductance | Default | Optional | Last PCG iterations, default → optional |
|---:|---|---:|---:|---:|
| 0.10 | Original | 1.27e-12 | 1.27e-12 | 25 → 25 |
| 0.10 | Series | 9.66e-12 rejected | 1.46e-16 | 0 → 26 |
| 0.05 | Original | 1.19e-11 rejected | 2.07e-16 | 0 → 25 |
| 0.05 | Series | 5.88e-12 rejected | 9.31e-17 | 0 → 25 |

For those three rejections the norm of the bridge mass difference divided by
dt² ranged from 4.25e-30 to 9.52e-30. This proxy precedes native conversions
and compatibility corrections. The [PCG implementation](../src/pressure_projection.f90)
returns early below 1e-28. Individual iteration counts close to roundoff may
depend on the build.

All four circulating controls retained their transfer and balance values.
The integrated option agreed with the isolated scaling candidate on all eight
probes. The largest absolute local sensible energy and vapor defects were
3.82e-20 J and 4.64e-30 kg or less. The largest recorded volume source
residual was below 1.14e-19. These one-step checks leave long-time behavior,
interfacial latent heat and physical evaporation rates open.

## Reproduction

After the [core build](EXTENSIONS.md), use an unused output filename.

```sh
python -m unittest tools.vof_checks.test_pressure_refinement
python -m tools.vof_checks.pressure_refinement --out runs/pressure_refinement.json
```

[Source hashes, solver traces and reference errors](../evidence/pressure_refinement.json)
accompany the [original film results](../evidence/film_thermal.json).
