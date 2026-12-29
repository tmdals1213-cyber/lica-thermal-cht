# Where does the water go when viscosity changes across the gap?

[Optional recovery](../lica_thermal/water_crossflux.py) ·
[Circular reference](../tools/species_checks/water_crossflux.py) ·
[Regression tests](../tools/species_checks/test_water_crossflux.py) ·
[Results and rejections](../evidence/water_crossflux.json)

Two axial sections can have equal mass flow and different velocity profiles.
Simply connecting their axial rates leaves individual cut cells unbalanced.
In a 0.5 mm gap, the circular reference predicts that up to **12.46% of the
throughflow** crosses an intermediate cylinder over the prescribed 40 mm
length. The corresponding peak length-averaged radial velocity is only
**0.067 mm/s**. The direction is outward when heating switches from the inner
wall to the outer wall.

## Scope

This is a steady kinematic test. The water density is 995.7 kg/m³ and the
mass flow is 0.10 g/s at every station. Two concentric annuli are tested
separately. The outer radius is 1 mm. The inner radius is 0.5 or 0.8 mm.
The inner and outer wall temperatures vary linearly from 80 and 20 °C at
the inlet to 20 and 80 °C at the outlet.

At each station the [annular solver](WATER_ANNULAR_MU.md) computes a
transverse conduction profile and an axial Stokes solution. It evaluates
single-phase water viscosity at nine quadrature points per triangle from
the 0.2 MPa absolute table. Only viscosity varies. The axial rate fixes
the pressure gradient. A trapezoidal integral of these locally developed
gradients estimates pressure loss. The temperature sequence is prescribed
independently of axial advection. It does not predict thermal development.

The [bulk viscosity calculation](WATER_AXWALL.md) keeps each normalized
velocity profile fixed. The present test isolates redistribution when
viscosity varies across a section. It makes no claim about transverse
momentum, inertia, full symmetric stresses in developing flow or physical
pressure correction. Its scalar test transports a label without diffusion.
Coupled enthalpy transport remains separate work.

## Conservative recovery

For each triangular prism, integrate the quadratic axial velocities at the
two ends. Write $q_0,q_1$ for these rates and $f$ for the unknown transverse
volume rates through interior edges, all in m³/s. Boundary normal flux is
zero. A signed incidence matrix $B$ counts each interior rate once with
each sign. The recovered field minimizes

$$
\tfrac12 f^T M f,\qquad B f = q_0-q_1 .
$$

Here $M$ integrates products of lowest-order Raviart–Thomas basis functions
$(\mathbf r-\mathbf p_i)/(2A)$ opposite vertex $i$ of a triangle of area
$A$. Each basis has unit integrated outward flux on its own edge. The
reconstructed vector represents the integral of transverse velocity along
the slab. Dividing by the slab length gives a mean velocity. A single
factorization is reused across slabs, with one residual correction per
solve to reduce roundoff in small apertures. The redundant constraint on
the largest triangle is checked after the solve. The multiplier selects
the minimum-norm field. It has no physical pressure interpretation.

Summation across Cartesian apertures supplies a common signed face flux
to adjacent cells. The checks include wall impermeability, equal inlet and
outlet mass, local and global divergence, optimality and the consistency
of both axial apertures. Incompatible rates are rejected. An implicit
donor-cell update transports a passive scalar using those same face fluxes.

## Independent circular solution

Let $a,b$ be the annular radii, $Q$ the prescribed volume rate, and $G$ the
positive axial pressure gradient. The reference temperature varies linearly
in $\log(r/a)$. Define $I_j(r)=\int_a^r s^j\,d\log s/\mu(T(s))$,
$C=I_2(b)/I_0(b)$ and $D=I_4(b)-C I_2(b)$. Integrating radial shear with
no slip at both walls gives

$$
G=\frac{2Q}{\pi D},\qquad
F(r)=\frac{r^2(C I_0(r)-I_2(r))-C I_2(r)+I_4(r)}{D}.
$$

$F$ is the fraction of axial flow inside radius $r$. The circular solution
for the mean radial velocity follows from mass continuity alone,

$$
\bar v_r(r)=\frac{Q[F_0(r)-F_1(r)]}{2\pi r\,\Delta x}.
$$

This solution is unique for radial flow without swirl. The general 3D
problem would also require momentum information. The reference splits
the viscosity integrals at table knots. Cumulative flow is extended by
zero or one beyond the circular boundaries. Six-point Gauss integration
over each open Cartesian face gives the reference transverse rate. In
the coarse, shifted 0.2 mm gap, doubling that order changes the face-rate
vector by less than $2\times10^{-6}$ in relative norm.

A second check sets the inlet tracer to $F_0$. A material streamline in
this idealized flow carries a constant cumulative fraction. The target
outlet field is therefore $F_1$. We sample both labels with the same
velocity-weighted triangle edge midpoints and report the outlet RMS
difference weighted by axial flow. The shared sampling and water table
are limitations of the comparison.

## What converged

Two equal axial slabs are used below. Each entry is the largest error over
centre shifts (0, 0), (0.21, 0.37) and (0.5, 0.5) in grid cells. Face error
is the relative Euclidean norm of integrated Cartesian transverse rates.
Velocity error is the area-weighted relative vector norm at triangle edge
midpoints. Tracer RMS is expressed as a percentage of the unit label range.
Pressure compares with the circular solution at the same axial stations.

| Gap (mm) | Diameter / h | Face rates | Transverse velocity | Tracer RMS | Pressure at matched stations |
|---:|---:|---:|---:|---:|---:|
| 0.5 | 16.37 | 2.885% | 20.70% | 3.874% | 0.393% |
| 0.5 | 32.37 | 0.842% | 10.75% | 2.632% | 0.115% |
| 0.5 | 64.37 | 0.224% | 5.45% | 1.788% | 0.0306% |
| 0.5 | 96.37 | 0.102% | 3.64% | 1.478% | 0.0145% |
| 0.2 | 16.37 | 22.278% | 50.39% | 5.651% | 5.893% |
| 0.2 | 32.37 | 4.349% | 25.35% | 4.585% | 0.0400% |
| 0.2 | 64.37 | 1.170% | 13.24% | 3.186% | 0.0165% |
| 0.2 | 96.37 | 0.552% | 8.94% | 2.507% | 0.0072% |

Even with accurate face rates, the local vector retains a spurious
azimuthal component. In the finest narrow gap it reaches 6.31% of the
radial reference norm. Use the integrated face rates for conservative
transport. Treat reconstructed local velocities as lower-accuracy values.

The continuously integrated circular pressure losses are 45.327 and
593.352 Pa. Changing the axial reference quadrature from 12 to 24 points
changes either by less than $8\times10^{-8}$ relatively. At 96.37 cells
across the diameter, the two-slab pressure errors against these continuous
values still reach 1.073% and 0.983%. At 64.37 cells with eight slabs and
shift (0.21, 0.37), they are 0.038% and 0.045%. Cancellation of axial and
transverse errors can make a coarser solution appear more accurate.

All 34 main comparisons passed the conservation checks. For one slab at
32.37 cells, shift (0.21, 0.37) and a 0.5 mm gap, the sum of absolute
uncorrected cell imbalances divided by $Q$ was 0.2465. This measure counts
both sides of a transfer. After recovery the same measure was below
$5\times10^{-16}$ throughout the main set. The largest individual cell
imbalance divided by its local incoming plus outgoing throughput was below
$1.4\times10^{-11}$. Uniform tracer error stayed below $5\times10^{-12}$.
The nonuniform tracer conserved its flow-weighted mean within
$2\times10^{-16}$ while retaining visible numerical diffusion.

Separate stress probes rejected an unresolved gap, a degenerate cut and
a preliminary momentum force residual of $6.84\times10^{-9}$ above the
$10^{-9}$ limit. The nearby 16.001-cell probe passed. Tiny-cut results
can depend on roundoff. No tolerances were relaxed.

## Reproduce from the repository root

```sh
python -m unittest tools.species_checks.test_water_crossflux
python -m tools.species_checks.water_crossflux --out build/crossflux_comparison.json
python tools/validation_status.py --check
```

Choose a fresh output path. Pressure errors in the JSON are signed.
