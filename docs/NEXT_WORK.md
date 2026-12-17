# Next study: directional gyroids and flow distribution

Recommended next objective: improve **absolute heat transfer under a specified
pumping-power budget**, using directional rather than uniformly finer gyroids,
then include inlet/outlet distribution geometry. This builds directly on the
existing implicit geometry/IBM/CHT code and exposes flow maldistribution that a
heat-transfer-only surrogate would miss. No next campaign is launched by this plan.

1. **Finish the numerical prerequisite.** Reproduce PCG48b's direct-reference
   discrepancy without relaxing its 1e-9 m/s threshold. Distinguish pressure
   linear-solve tolerance from spatial pressure accuracy. Benchmark complete
   steady solves against direct LU: Q, total-pressure loss, mass/energy balance,
   native residual, peak RSS and wall time. Promote AMG only if all stated checks pass.
2. **Resolve pressure resolution first.** Compare baseline/M2 on n48/72 and,
   after measured memory feasibility, n96 (3,612,672 background cells). Preserve
   exact shape parameters, ports, fluid properties and flux definitions. Report
   Q and Δpt convergence separately. Stop on inadmissible cut geometry/rank loss.
3. **Test directional refinement.** Bring existing M3 to n72 before proposing
   new variants. Screen a small set of axial/transverse pitch ratios while
   constraining envelope, solid volume, minimum wall/channel dimensions and
   separate passage connectivity. M4's failed rank/flux diagnostic remains
   rejected until resolved; a valid geometry plot alone is insufficient.
4. **Add physical distribution geometry.** Compare uniform prescribed ports
   with finite manifolds/distributors feeding the same core. Quantify flow
   maldistribution, stagnant volume, local temperature extremes, exchanger Q,
   and whole-device Δpt. Introduce and verify this geometry capability before
   claiming it is already supported by the current Gyroid-only driver.
5. **Compare at two operating constraints.** (a) Same flow and inlet temperatures;
   (b) same ideal hydraulic power, solving for each design's operating flow.
   Plot Q versus hydraulic power and identify non-dominated designs. Include
   outlet temperature targets; do not optimize only Q/Δp or imply a pump-electric
   efficiency without a pump model.

Use independent cases across the six nodes; the current native code is OpenMP,
not an implemented distributed-memory solver for one case. Start with 16 threads
per case and measured memory caps; keep at least 120 GiB free disk and stop before
approaching node memory limits. Case duration is a consequence of resolution and
convergence, not a reason to force a fixed multiday runtime. Resource bounds and
receipts remain active even though the user authorizes long runs.

Immersion-fluid exchangers are a later extension: change to actual dielectric
fluid properties, then assess viscosity/temperature dependence and operating
conditions. Sea/river-water cooling adds fouling/corrosion and intake/outfall
engineering; it should not be represented by merely relabeling the present water
case. First establish a reliable reusable water/solid/water design workflow.
