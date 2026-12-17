# Gyroid water–water CHT: method and current findings

Final campaign checkpoint, 2026-12-17 KST: all jobs and reporting ended,
six nodes free. The [completed review](../results/review.json)
contains current results and evidence. Matched n72 at each 0.36 kg/h:
baseline Q=5.967139 W / sum dp=4.403559 Pa; uniform 4 mm M2 Q=11.296015 W /
sum dp=9.384859 Pa. Heat +89.30%, hydraulic cost +113.12%. Grid Q changes
are below 0.5%, but pressure changes 7.87%/16.63%. Thermal gain persists;
the pressure comparison is not grid-independent.

Update 2026-12-17: pressure factor metadata no longer materializes L/U copies,
and completed stream pressure objects are freed before the next stream.
The n72 M2 thermal failure was caused by3519 exactly isolated zero equations
from roundoff-sized solid fragments (total~7.15e-17 of solid volume). Only
uncoupled zero rows/columns with zero source are removed, their temperatures
remain undefined. Existing material coupling and energy/mass guards are unchanged.
The saved n48 M2 result was reproduced to5.68e-14K; both n72 recoveries completed.

PCG+AMG is experimental; completed recovery used memory-fixed direct LU.
PCGN48/72 native steady-map checks passed, but PCG48b random-predictor comparison
failed its strict velocity tolerance. Whole-solve speed and robustness remain
unverified, so no production switch was made. Some
coarse-grid cut-cell pointwise multipliers are nonunique/ill-conditioned even
when velocity and internal-port pressure functionals agree. No pointwise
pressure accuracy claim is made from those tests.

Current objective: absolute heat transfer Q and effectiveness at matched flow, with pressure and pumping ratios reported independently. The six-node microstructure extension is described in [NEXT_WORK.md](NEXT_WORK.md). D3 remains a valid heat-increase candidate.


Updated 2026-12-16 (Asia/Seoul). The long-core temperature solve is complete.
Geometry screening and selected-candidate refinement are a finite PBS chain;
they are not yet a demonstrated optimum. Live status and result tables:
http://127.0.0.1:8769/ → 해석 방법 · 분석.

## What is solved

Two isolated counterflow water passages exchange heat through a steel Gyroid
separator. Inlets are 49.5 and 8.8 °C; the outer enclosure is insulated. The
short core is 16 mm long, the long core 32 mm, with 4 mm extensions at each
end. Each passage carries a prescribed total mass flow, while the velocity
profile and required pressure are solved. No heat-transfer coefficient is imposed.

For steady, incompressible, constant-property laminar flow:

\[
\nabla\cdot u=0,\qquad
\rho(u\cdot\nabla)u=-\nabla p+\mu\nabla^2u.
\]

The two fluids and solid share one conservative energy system:

\[
\rho c_pu\cdot\nabla T=\nabla\cdot(k_f\nabla T),\qquad
\nabla\cdot(k_s\nabla T)=0,
\]

with temperature/normal heat-flux continuity at the fluid–solid interfaces.
Water: ρ=995.7 kg/m³, μ=0.0007972 Pa s, cp=4180 J/(kg K), k=0.6144 W/(m K).
Steel k=15 W/(m K). This adapter does not include SST/EARSM, temperature-dependent
properties, radiation, or physical transient evolution.

## How the geometry enters the numerical calculation

The Cartesian grid is split into six conforming tetrahedra per cell. A
piecewise-linear representation of the analytic level set supplies actual
occupied volumes, aperture areas/centroids and interface patches. Original
LICA staggered-grid momentum/ADI is coupled to surface-intercept ghost
interpolation and a conservative aperture-flux pressure projection. Steady
Newton–Krylov solves the native projected momentum fixed point; its numerical
increment is not elapsed physical time. A phase-volume finite-volume energy
system couples hot fluid, cold fluid and solid, with a first-order interface
thermal-layer closure.

Tiny modified-geometry fragments can produce an identically zero mass equation.
Only exact `0=0` rows are eliminated; all occupied-cell mass balances are still
checked. Undefined pressure cells are flagged in checkpoints and cannot carry
flux through a pressure measurement station. D1's affected volume is only
1.354e−9 of each passage. Nonzero equations and conservation tolerances remain
unchanged; larger unresolved volumes cause rejection.

The graded M4 geometry exposed a further rank deficiency at n48. Removing
one exactly duplicate row in an independent diagnostic did not restore a
conservative projection. M4 was therefore stopped without accepting any
flow/thermal result or relaxing the mass guard. Its geometry audit alone
does not establish flow solvability; M1–M3 screening completed independently.

The thermal linear system now uses diagonal scaling, ILU and LGMRES. This
changes linear algebra, not the energy equation. Bounded ILU fill avoids the
large direct LU factors. See the [SciPy ILU documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.linalg.spilu.html).

## Completed results

At 48 cells per 8 mm reference period (h=0.1667 mm):

| Core | Each stream kg/h | Heat Q W | Effectiveness % | Sum Δpt Pa | Q / sum Δpt W/Pa |
|---|---:|---:|---:|---:|---:|
| 16 mm | 0.09 | 2.231941 | 52.477 | 0.809861 | 2.75596 |
| 32 mm | 0.09 | 2.703400 | 63.562 | 1.604509 | 1.68488 |
| 16 mm | 0.18 | 3.635692 | 42.741 | 1.848065 | 1.96730 |
| 16 mm | 0.36 | 5.946617 | 34.954 | 4.779931 | 1.24408 |
| 16 mm | 0.72 | 10.133932 | 29.783 | 13.388301 | 0.75692 |

Doubling core length raises heat transfer by about 21.1%, but nearly doubles
pressure loss. At fixed flow, heat per ideal hydraulic power falls about 38.9%.
Increasing flow raises total heat transfer while reducing effectiveness and
heat per pressure loss. Thus maximizing Q alone differs from maximizing Q/Phyd.

Pressure values are preliminary discrete-model predictions. The short-core
0.09 kg/h sequence gives Q=2.217884/2.228051/2.231941 W and sum Δpt=
1.041006/0.873485/0.809861 Pa at n=24/36/48. From 36 to 48, Q changes +0.175%,
but pressure loss changes −7.28%. Small heat differences do not establish
pressure convergence. The square-duct pressure-gradient check has about 20.7%
error at n12 and 10.1% at n24; the completed n48 check has 4.95% error. Formal
grid uncertainty and experimental validation are not claimed.

The iterative n48 short-core result differs from direct LU by at most
1.135e−9 K and 9.25e−12 relative heat. Its peak process RSS was 1.215 GiB,
versus about 25.6 GiB for the old full direct run. Thermal-only recovery of
the previously memory-stopped long core took 696 s with peak RSS 1.991 GiB;
the saved converged velocity fields were reused and hash checked. These
timings exclude the already completed flow calculations.

## Pressure and performance definitions

Each stream uses signed flow-weighted total pressure
`pt = p + ρ|u|²/2` at two internal stations 2 mm from each port, including
backflow signs. Station flow rates must agree. Both losses must be positive.

`Q = m_dot cp ΔT`, `epsilon = Q/(C_min ΔT_in)`,
`Phyd = Σ(delta_pt * volume_flow)`, `Q/Σdelta_pt [W/Pa]`, and `Q/Phyd`.

Phyd is ideal fluid pumping work across these stations, excluding external
manifolds, the remaining end extensions, pump inefficiency and electrical
losses. Q/Phyd is not a thermodynamic efficiency, is not bounded by one, and
must not be described as an electrical COP. All comparisons retain the same
station convention.

## Bounded geometry study: screening and selected refinement complete

The four modified-Gyroid candidates retain the envelope, ports and 0.09 kg/h
flow. Interior level-set width is fitted to match n24 baseline material and
fluid volumes within 1e−7 relative. Ports remain unchanged. Two connected,
separated passages and at least two cells of guaranteed separator-distance
lower bound are checked before solving. These are modified level sets, not
necessarily exact minimal surfaces or constant-thickness walls.

| Candidate | Second harmonic | Axial repeat ratio | Width modulation |
|---|---:|---:|---:|
| D1 | +0.15 | 1.0 | +0.0005666283 |
| D2 | −0.15 | 1.0 | −0.0012597979 |
| D3 | 0 | 1.5 | −0.0098620108 |
| D4 | +0.10 | 1.5 | −0.0090900790 |

All four n24 cases completed. Relative to the same n24 baseline:

| Candidate | Q change % | Sum pressure-loss change % | Q/Phyd change % |
|---|---:|---:|---:|
| D1 | −0.039 | +0.895 | −0.926 |
| D2 | −0.100 | +0.733 | −0.827 |
| D3 | +3.552 | +94.617 | −46.792 |
| D4 | +3.516 | +97.512 | −47.590 |

D3 was selected by the predeclared maximum-Q rule. Its Q is 2.296655 W,
epsilon 53.9916%, and sum pressure loss 2.025977 Pa. n36 and n48 refinement
completed; n48 Q=2.311098 W and sum dp=1.607986 Pa. The baseline and D3 are the n24 Pareto
alternatives among this finite set. **None of these four candidates improves
Q/Phyd at the same flow.** Adding more axial repetitions raises the thermal
effectiveness modestly while strongly increasing hydraulic cost. This is an
observed trade-off, not a successful pumping-efficiency optimization.

The accepted candidate with highest Q is selected for n36 then n48
refinement. Its physical shape parameters remain fixed;
material volume is not refitted between grids. Pressure loss, Q/Phyd and
Pareto dominance are reported separately, including unsuccessful candidates.
Fine-grid comparisons use the baseline at the same grid and flow. An increase
at n24 is only a screening result, not proof of an improved design.

Source and receipts: `lica_thermal/gyroid_cut.py`, `gyroid_ibm.py`,
`gyroid_cut_cht.py`, `thermal_linear.py`, `gyroid_performance.py`;
`verification/gyroid_iterative_001.json`, `gyroid_design_constraints_001.json`;
`reports/gyroid_design_study/summary.json` is a downloaded snapshot. The live
dashboard receives the remote summary after selection and after final jobs.
