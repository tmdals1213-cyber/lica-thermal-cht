"""Low-cost wet-wall demonstration on one existing 3D curved LICA passage.

This is a similarity transformation of steady constant-property laminar
fluxes, not a new air momentum solve. No film-thickness dynamics or gravity.
"""
from pathlib import Path
import numpy as np
from .gyroid_tracer import load_fields
from lica_thermal.gyroid_exchanger import MU
from lica_thermal.gyroid_cut_cht import interface_distances
from lica_thermal.species import FixedTransport, Wall, diffusion_links
from lica_thermal.wet_surface import vapor_fraction, wet_interface, saturation_pa

RHO, MU_AIR, CP = 1.18, 1.85e-5, 1006.
D, K, UA = 2.5e-5, .026, .010
T_BULK, RH_BULK, HFG = 303.15, .6, 2.45e6


def wet_gyroid(root, destination):
    g, q_water = load_fields(root)
    # mu_air/mu_water scales *mass flow* at equal Re, not velocity.
    mass_flux = [q[0:1]*MU_AIR/MU for q in q_water]
    vol, a = g.volume[1:2], [ar[1:2] for ar in g.faces]
    mask = g.patches["phase"] == 1
    cell = g.patches["fluid"][mask]
    area = g.patches["area"][mask]
    df, _ = interface_distances(g)
    weight = area/df[mask]
    inlet = np.full((1, 3, 2), 1.)
    net = float(mass_flux[0][0, 0].sum())

    def response(gamma):
        links = diffusion_links(vol, g.phase_centroids[1:2], a, gamma)
        fixed = FixedTransport(vol*RHO, mass_flux, a, links, None,
                               wall=Wall(cell, gamma*weight, np.zeros(len(cell))))
        theta, patch, audit = fixed.step(None, inlet)
        # Independent signed boundary balance using the actual staggered faces.
        x = mass_flux[0][0]
        total = 0.
        for plane, sign in [(0, -1.), (-1, 1.)]:
            f = sign*x[plane]
            total -= np.sum(f*np.where(f > 0, theta[0, plane], 1.))
        return (theta, patch, float(patch.sum()), float(abs(total-patch.sum())/net),
                audit["residual_inf_kg_s"])

    yshape, ylocal, gy, mass_defect, _ = response(RHO*D)
    tshape, tlocal, gt, heat_defect, _ = response(K/CP)
    bulk_y = vapor_fraction(T_BULK, RH_BULK)
    result = dict(source=root.name, mass_flow_kg_s=net, wetted_area_m2=float(area.sum()),
                  gas_cells=int((vol > 0).sum()), facets=int(cell.size),
                  vapor_balance_relative=mass_defect, sensible_balance_relative=heat_defect,
                  gas_vapor_response_kg_s=gy, gas_heat_response_W_K=CP*gt,
                  assumptions=dict(T_bulk_K=T_BULK, RH_bulk=RH_BULK, conductance_W_K=UA,
                                   rho=RHO, mu=MU_AIR, D=D, k=K, cp=CP, hfg=HFG))
    for label, back_K in [('condensation', 283.15), ('evaporation', 308.15)]:
        r = wet_interface(T_BULK, RH_BULK, back_K, UA, gy, CP*gt)
        tw = r['surface_K']
        yw = vapor_fraction(tw, 1.)
        t = tw+(T_BULK-tw)*tshape
        y = yw+(bulk_y-yw)*yshape
        rate = ylocal*(bulk_y-yw)
        heat = tlocal*CP*(T_BULK-tw)+HFG*rate
        use = vol > 0
        rh = np.full_like(y, np.nan)
        rh[use] = 101325.*y[use]/(.621945+(1-.621945)*y[use])/saturation_pa(t[use])
        r.update(back_K=back_K, patch_heat_defect_W=float(r['to_solid_W']-heat.sum()),
                 max_RH=float(np.nanmax(rh)), min_RH=float(np.nanmin(rh)),
                 peak_abs_latent_flux_W_m2=float(np.max(abs(rate*HFG/area))))
        result[label] = r
        np.savez_compressed(Path(destination)/(label+'_3d.npz'), T_K=t[0], Y=y[0], RH=rh[0],
                            volume_m3=vol[0], patch_cell=cell, patch_area_m2=area,
                            gas_to_wall_W=heat, to_liquid_kg_s=rate,
                            patch_xyz_m=g.patches["point"][mask], wall_K=tw)
    return result
