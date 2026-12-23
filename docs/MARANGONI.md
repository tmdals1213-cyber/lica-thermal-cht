# Surface tension gradients on a VOF interface

This optional coupling uses liquid temperature and, in a solution, the
nonvolatile mass fraction. The surface moves on the next transport step.
Leave `surface_law` unset for the constant-tension solver.

```python
from lica_thermal.marangoni import SurfaceLaw
from lica_thermal.vof_phase import VentedPhaseChange
from lica_thermal.coating import SolutionPhaseChange

# Existing flow with positive sigma, thermal data and solution law.
thermal = VentedPhaseChange(flow, prop, surface_law=SurfaceLaw(298.15, -1.e-4))
solution = SolutionPhaseChange(flow, prop, solute_law,
    surface_law=SurfaceLaw(298.15, -1.e-4, d_sigma_dw=-.01, reference_w=.1))
```

These coefficients are synthetic. Supply slopes for the relevant liquid
and validity range. Temperature is in K, mass fraction is dimensionless.

```text
sigma  = flow.sigma + d_sigma_dT (T - reference_K) + d_sigma_dw (w - reference_w)
stress = grad(sigma) - n dot(n, grad(sigma))       [Pa]
load   = stress × reconstructed area               [N]
jump   = sigma_face × curvature                    [Pa]
```

The current scalar update feeds the momentum solve once per trial. The
stress points toward higher surface tension. Liquid-side differences use
open connections only. A missing derivative is set to zero and the cell
is counted in `marangoni_incomplete_gradient_cells`. Check this count
before interpreting a thin film. The code uses Youngs normals with the
existing wall-angle correction and PLIC areas. A face-aligned front uses
its liquid owner once. The free MAC faces share each integrated component
by open area before the viscosity solve. `marangoni_held_N` records components
with no free face. `marangoni_force_N` reports the integrated tangent alone.

The normal force uses the existing curvature operator and the volume
fraction difference. Wet neighbors contribute their mean surface tension.
At a dry neighbor the liquid value is extrapolated half a cell to the face.
Only a spatially constant part of the jump is removed for pressure balance.
Nonpositive tensions are rejected. The capillary step limit uses the largest
cell or face tension. A shorter step may also be needed for strong gradients.
For background on a height-function approach to interfacial gradients see
[Seric, Afkhami and Kondic](https://arxiv.org/abs/1703.00327).

## Reproduce

After the [core build](EXTENSIONS.md), use a new output path.

```sh
python -m unittest tools.vof_checks.test_marangoni
python -m tools.vof_checks.marangoni_reference --out runs/interface_forces.json
```

The [force experiment](../tools/vof_checks/marangoni_reference.py) prescribes a
linear temperature field. [Recorded data](../evidence/marangoni_reference.json)
include source hashes and the coarse grid rejected by the curvature solver.

* A 10 by 9 mm planar interface under a 100 K/m gradient has a tangential
  stress of −0.01 Pa and an integrated x force of −0.90 µN. Both face-aligned
  and mixed-cell cases agree within a relative error of 4 × 10⁻¹¹.
* For a sphere of radius R, the surface integral of the normal dyad is
  4πR² I / 3 by symmetry. The integrated tangent is (8πR²/3) grad(sigma).
  The exact normal contribution cancels it. Divide the magnitude of the
  **sum** by the magnitude of the analytical tangent to obtain the residual.
  For R = 7 mm in a 24 mm cube the seven resolved grids (28³ through 64³)
  gave 0.24–0.67% with face sampling and 1.13–1.86% with wet-center sampling.
  The trend is nonmonotone. At 24³, 8 of 824 curvature stencils were
  unresolved. The guard remains active.
* A separate [one-step test](../tools/vof_checks/test_marangoni.py) exercises
  thermal and solutal feedback through viscosity and pressure on a drop on
  a curved support. It checks velocity response and conservation. Repeating
  the test at zero sensitivity gives the original pressure and velocity.

These are force and coupling checks. Drop migration, film breakup, a real
solvent mixture and wafer uniformity still require separate comparisons.
The linear law has no surface species transport or dynamic contact-angle model.
