# Multiphysics extension guide

Consult the [case evidence index](VALIDATION_KO.md) before applying a
module to a new problem. The number of tests measures software coverage.

Start in a **fresh checkout** of the repository root. The original n72
gyroid results and publication receipts remain historical records. See
[the numerical summary](../evidence/extension_checks.json) for the extension
and [the notices](../NOTICE.md) before reusing the source.

## Reproduce the checks

Use a Python environment with NumPy, SciPy and psutil. The full requirements
also cover visualization. GNU Fortran with OpenMP is needed for the core
suite. The compiler can be on PATH or passed as an absolute path.

```sh
python -m pip install -r requirements.txt
python tools/check_extensions.py --compiler gfortran
```

The core command builds PLIC, the transient mass projection and its
moving-aperture variant. It regenerates the acoustic test histories, then
runs 504 tests in tools/species_checks and tools/vof_checks, including
14 [wall temperature schedule checks](WATER_CROSSRAMP.md),
15 [annular entrance bound checks](WATER_CROSSBOUND.md),
15 [conservative annular march checks](WATER_CROSSMARCH.md),
14 [local annular viscosity feedback checks](WATER_CROSSMU.md),
14 [transverse energy checks](WATER_CROSSHEAT.md),
14 [transverse flux and scalar transport checks](WATER_CROSSFLUX.md),
14 [axial heat transfer and pressure feedback checks](WATER_AXWALL.md),
13 [two-stream cylindrical wall checks](WATER_CYLWALL.md),
13 [two-temperature annular viscosity checks](WATER_ANNULAR_MU.md),
13 [annular cut, wall shear and heat-transfer checks](WATER_ANNULUS.md),
12 [pressure-driven counterflow checks](WATER_COUNTERFLOW.md),
12 [pressure-controlled flow and multiple-branch checks](WATER_OPERATING.md),
12 [heated-line mass, pressure and enthalpy checks](WATER_MASSLINE.md),
12 [viscous heating and water feedback checks](WATER_DISSIPATION.md),
11 [radial wall flux and developed heat transfer checks](WATER_RADIAL.md),
11 [round cut passage and wall stress checks](WATER_BORE.md),
12 [translated duct and aperture checks](WATER_APERTURE.md),
12 [duct pressure, stress and thermal feedback checks](WATER_DUCT.md),
13 [water stress and plate feedback checks](WATER_SHEAR.md),
11 [water property and enthalpy checks](WATER_ENERGY.md),
10 [wall shear and contact speed checks](WALL_SHEAR.md),
9 [curved-wall contact speed checks](CURVED_CONTACT.md),
9 [isolated vertex and relative flux checks](VERTEX_CUT.md),
9 [sphere volume and small displacement checks](CONTACT_STEP.md),
9 [contact-line displacement checks](FOOTPRINT.md),
8 [wall-relative contact-angle checks](DYNAMIC_WETTING.md),
8 [lateral symmetry and wall checks](FILM_PLANARITY.md),
7 [gas centroid and vapor checks](FILM_VAPOR.md),
8 [planar latent heat checks](FILM_JUMP.md),
6 [pressure refinement checks](PRESSURE_REFINEMENT.md),
6 [two-layer thermal checks](FILM_THERMAL.md),
7 [through-film solute checks](FILM_DIFFUSION.md),
8 [continuous film checks](WETTED_FILM.md),
9 [surface stress checks](MARANGONI.md),
13 [liquid composition tests](COATING.md) and four optional-physics tests
for ideal solvent activity. The [diffusion benchmark](../evidence/coating_reference.json)
is run separately. No earlier
run directory or upstream CFD checkout is needed for this command. The
small [reference values](../evidence/regression_fixtures.json) come from
an earlier gas-side initialization study and an accelerating wall test.
These are regression targets. No accepted flow field is bundled.

```sh
python -m pip install -r requirements-cantera.txt
python tools/check_extensions.py --suite flame
```

The optional command solves two planar methane–air references with Cantera
and GRI-Mech 3.0. It regenerates the 8, 16, 32 and 64 step integrations over
16 microseconds and runs seven tests including restart equivalence. The
LICA column uses constant-pressure chemistry and unit Lewis number
diffusion of enthalpy and mass fractions. The mixture-averaged reference
is a sensitivity comparison. Only the unit Lewis number reference initializes
the column. These checks cover one-dimensional laminar flow.

With both dependencies installed, `--suite both` runs both sets in order.
The runner protects existing build and verification directories. To rerun
tests on the same generated fixtures without rebuilding, use

```sh
python -m unittest discover -s tools/species_checks -t .
python -m unittest discover -s tools/vof_checks -t .
python -m unittest tools.laminar.test_flame
```

## Choose a starting point

| Work | Modules under lica_thermal | Limits of the current checks |
|---|---|---|
| Species, moisture and deposition on surfaces | species, moving_wet, wet_surface, phase_change | Dilute transport, prescribed wall laws and inventory checks |
| Free surface and wetting | vof, vof_flow, vof_momentum, vof_surface, vof_wetting | Cartesian PLIC and finite subcycling on cut cells. Curvature and contact-angle fixtures have different interface restrictions. |
| Dynamic wetting | vof_dynamic, vof_wetting, vof_flow | [Prescribed motion and explicit velocity feedback](DYNAMIC_WETTING.md) on a fixed immersed support. Real line speed and material response require additional checks. |
| Continuous films | vof_film | [Height and curvature](WETTED_FILM.md) on a completely wetted immersed floor. Requires a single liquid layer and gas above. |
| Through-film solute diffusion | coating, vof_film | [Optional normal conductance](FILM_DIFFUSION.md) for a level film above a flat floor. One liquid cell carries no depth profile. |
| Two-layer thermal conduction | film_heat, vof_phase, phase_balance | [Optional series resistance](FILM_THERMAL.md) for flat films. Separate evaporation probes include pressure rejections. |
| Flat interface heat balance | film_heat, vof_phase, phase_balance | [Optional flux jump and equilibrium temperature](FILM_JUMP.md). Exact stationary profiles, fixed-humidity roots and one-step exchange checks. A thin gas segment can produce a large step-size effect. |
| Vapor diffusion on a level film | film_vapor, vof_phase, phase_balance | [Optional vertical gas paths](FILM_VAPOR.md), prescribed scalar diffusion and short transfer histories. Three coupled intervals were rejected by the planarity check. |
| Lateral conditions for a planar film | vof_film, vof_flow, vof_phase | [Wall drag and gas expansion](FILM_PLANARITY.md) with discrete references. Free-slip sides describe a separate slab benchmark. |
| Pressure correction near rest | vof_flow | [Optional binary rescaling](PRESSURE_REFINEMENT.md) for closed pressure increments. The original failures and the one-step replay are both recorded. |
| Evaporation and condensation | vof_phase, phase_initial, phase_balance, phase_interval, gas_layer | Air and water, one temperature per open cell, prescribed gas density and a high-y vent |
| Nonvolatile solute | coating | Liquid-phase transport with optional viscosity and ideal solvent activity feedback. Wet regime only. |
| Marangoni forces | marangoni, vof_phase, coating | Opt-in linear surface tension law. [Planar and spherical force checks](MARANGONI.md) and short curved support tests. |
| Rotation | vof_rotor, rotor_balance, rotor_history | Spin on a fixed axisymmetric surface and a separate rigid-frame path. Arbitrary moving-solid remeshing is outside this scope. |
| Heat and material properties | thermal_cavity, density_law, rheology | Boussinesq cavity, prescribed isobaric density table and viscosity tests are separate paths |
| Lagrangian particles and sound | particles, contact_precision, fwh | Contact location, subsonic free-space surface terms and synthetic histories. The acoustic fixture does not predict a complete fan spectrum. |
| Reacting flow | reacting_column, laminar_reference | One-dimensional chemistry and diffusion. No turbulent combustion closure. |
| Wall profiles | water_crossramp, water_crossbound | [Slab means and radial comparisons](WATER_CROSSRAMP.md) for gradual heating and first-slab refinement. |
| Entrance bounds | water_crossbound, water_crossmarch | [Local resistance correction](WATER_CROSSBOUND.md) and unit wall responses for source-free backward steps. |
| Axial integration | water_crossmarch, water_crossmu | [Axial and transverse sensitivity](WATER_CROSSMARCH.md) of pressure drop, temperature and wall duties. |
| Local viscosity feedback | water_crossmu, water_crossheat | [One heated annular slab](WATER_CROSSMU.md) with an independent radial calculation at fixed mass flow. |
| Transverse energy | water_crossheat, water_crossflux | [Annular advection and conduction](WATER_CROSSHEAT.md) with an independent source and wall duty check. |
| Transverse flux | water_crossflux, water_annular_mu, water_annulus | [Conservative face recovery](WATER_CROSSFLUX.md) for axially changing viscosity profiles, with radial and passive scalar checks. |
| Axial heat exchange | water_axwall, water_cylwall, water_annulus | [Co-current development and pressure feedback](WATER_AXWALL.md) with separate bulk viscosities and resolved transverse conduction. |
| Cylindrical wall | water_cylwall, water_annular_mu, water_annulus | [Two annular streams and a solid wall](WATER_CYLWALL.md) with shared interface temperatures and separate pressure gradients. |
| Annular viscosity | water_annular_mu, water_annulus, water_cht | [Two prescribed wall temperatures](WATER_ANNULAR_MU.md), transverse conduction and local viscosity at fixed mass flow. |
| Annular flow | water_annulus, water_bore, component_geometry | [Linear and quadratic sections](WATER_ANNULUS.md) with one thermally active wall and one insulated wall. |
| Counterflow | water_counterflow, water_massline, transient_mass | [Two pressure drops and one shared heat duty](WATER_COUNTERFLOW.md) with specified conductance. |
| Heated line | water_massline, transient_mass, water_cht | [Mass and volume controls](WATER_MASSLINE.md) in a steady bulk model with specified heat. |
| CPU loop and exchanger | cartesian_plate, component_geometry, cpu_stack, cooling_loop, cpu_system_analysis, steady_globalized | Component CFD and algebraic system coupling. A smoke run cannot be accepted as a converged operating point. |

The guarded candidate transforms under `tools/vof_checks/stage_*` and
`phase_band_check.py` are loaded into isolated modules. Passing those
tests does not activate a candidate in the baseline solver. Review the
operator and regenerate the reference comparison before changing a
pinned source hash. Keep LF line endings for Python sources.

## Bounded cooling checks

Run these scripts separately in a disposable checkout. They write reports
under verification. The first regenerates the original component receipt.

```sh
python tools/verify_publication_components.py
python tools/check_cpu_system_analysis.py
python tools/check_cpu_cartesian.py
python tools/check_globalized_solver.py
python tools/check_hx_boundaries.py
```

The five scripts check algebra, component acceptance, Cartesian geometry,
pressure projection and curved ports. Native three-dimensional momentum
runs require the separately supplied upstream LICA sources and local
configuration described in the [main guide](../README.md).
`tools/run_cpu_loop_component.py --help` lists component inputs.
Set GYROID_THREADS within the CPU allocation. The optional
`check_cpu_stack.py` expects a compatible 1 mm cold-plate smoke run
under verification/cpu_component_smoke_001. Drivers for replay, grid
comparison and system assembly require the corresponding generated fields.
The standalone checks above do not depend on those field archives.

The numerical tests target implementation errors and conservation.
They do not establish experimental accuracy, device performance or mesh
independence. Server settings, private run records, binaries and open
optimization studies are excluded.
