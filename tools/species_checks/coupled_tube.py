"""Steady conduction through a curved tube with wet exterior and fixed bulk gas.

The linear zero-flow, constant-property gas transport operators for temperature
and vapor share a discrete harmonic coordinate. Their Dirichlet-to-Neumann
response is evaluated once. A scalar nonlinear wall energy equation then
determines the unknown isothermal inner surface temperature. The wall itself
is the analytic radial conductance of a finite-thickness solid cylinder.
"""
import numpy as np
from pathlib import Path

from .wet_annulus import RI, RO, RHO, DEPTH, DIFFUSIVITY, annulus
from lica_thermal.wet_surface import vapor_fraction, saturation_pa
from lica_thermal.species import FixedTransport, Wall, diffusion_links

P = 101325.
T_BULK, RH_BULK = 303.15, .60
K_GAS, H_FG = .026, 2.45e6
R_BACK, K_SOLID = .004, .20
UA = 2*np.pi*DEPTH*K_SOLID/np.log(RI/R_BACK)


def interface(response_m, back_K):
    from lica_thermal.wet_surface import wet_interface
    return wet_interface(T_BULK, RH_BULK, back_K, UA, response_m*RHO*DIFFUSIVITY,
                         response_m*K_GAS, pressure_Pa=P, hfg_J_kg=H_FG)


def thermal_benchmark(n, destination=None):
    vol, c, a, cell, patch_area, dist, inner = annulus(n)
    links = diffusion_links(vol, c, a, 1.)
    # Unit harmonic variable is one on the outer reservoir and zero at Ri.
    boundary = Wall(cell, patch_area/dist, (~inner).astype(float))
    op = FixedTransport(vol, [np.zeros_like(f) for f in a], a, links, None, wall=boundary)
    phi, flux, _ = op.step(None, np.full((1, 3, 2), np.nan))
    response = flux[inner].sum()
    analytic = 2*np.pi*DEPTH/np.log(RO/RI)
    result = {}
    for label, back_K in [('condensation', 283.15), ('evaporation', 308.15)]:
        exact = interface(analytic, back_K)
        sim = interface(response, back_K)
        tw = sim['surface_K']
        yw = vapor_fraction(tw, 1., P)
        temperature = tw + (T_BULK-tw)*phi
        y = yw + (vapor_fraction(T_BULK, RH_BULK, P)-yw)*phi
        pv = P*y/(.621945+(1-.621945)*y)
        rh = np.full_like(pv, np.nan)
        mask = vol > 0
        rh[mask] = pv[mask]/saturation_pa(temperature[mask])
        # Independently sum each embedded facet heat and mass contribution.
        mdot = RHO*DIFFUSIVITY*patch_area[inner]/dist[inner]*(y.flat[cell[inner]]-yw)
        qcond = K_GAS*patch_area[inner]/dist[inner]*(temperature.flat[cell[inner]]-tw)
        defect = sim['to_solid_W'] - qcond.sum() - H_FG*mdot.sum()
        result[label] = dict(back_K=back_K, calculated=sim, reference=exact,
                             max_bulk_RH=float(np.nanmax(rh)), patch_defect_W=float(defect),
                             wall_error_K=abs(tw-exact['surface_K']),
                             relative_rate_error=abs(sim['to_liquid_kg_s']/exact['to_liquid_kg_s']-1))
        if destination is not None:
            np.savez_compressed(Path(destination)/f"{label}_{n}.npz",
                                temperature_K=temperature.squeeze(), Y=y.squeeze(),
                                RH=rh.squeeze(), surface_K=tw, inner_cell=cell[inner],
                                to_liquid_kg_s=mdot, sensible_W=qcond)
    return result
