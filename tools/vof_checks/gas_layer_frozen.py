"""Frozen two-row limit of the small phase-band test. No second CFD case."""
import numpy as np
from lica_thermal.wet_surface import vapor_fraction
from lica_thermal.phase_initial import initial_state
from .gas_layer_probe import PlanarLayer,base


def parameters(obj,upper,frac=.06,duration=.0001):
    pc,a=base.setup(obj,upper,'liquid',frac,282.,.8)
    mod=base.operators(upper)[1]
    g=pc.g
    layer=PlanarLayer(g,1.-a,1)
    front,area,gap=mod.band_geometry(pc.flow,a,mod.FaceFront,mod._plic_area)
    s=pc.prop
    z=initial_state(pc,a,282.,298.15)
    strip=layer.strip
    gas=1.-a
    T=float(z.temperature[strip].mean())
    rho=pc.fluid.rho_g
    scale=rho*s.diffusivity*duration
    link=mod.links(g,gas)[1][layer.face].sum()*scale/layer.h
    full=layer.area.sum()
    return dict(mass_kg=[float((g.vol[idx]*gas[idx]*rho).sum()) for idx in
                         (layer.strip,layer.bulk)],
                surface_kg=[float(scale*np.sum(area[strip]/gap[strip])),
                            float(scale*np.sum(front.area/front.gap))],
                link_kg=float(link),Y0=pc.inlet,Ysat=float(vapor_fraction(T,1.,s.pressure_Pa)),
                area_m2=float(full),duration_s=duration)


def frozen_flux(params,*,equal_storage=False,no_link=False,steps=None):
    """Time-average uptake from two frozen FV equations.

    X = vapor fraction - saturation. M dX/dt = -B X with time in [0,1]
    and rates integrated over the requested duration. The symmetric mass
    scaling keeps both eigenvalues real. steps=None gives continuous time.
    """
    m=np.array(params['mass_kg'])
    if equal_storage:
        m[:]=.5*m.sum()
    k=np.array(params['surface_kg'])
    d=0. if no_link else params['link_kg']
    b=np.diag(k)+d*np.array([[1.,-1.],[-1.,1.]])
    root=np.sqrt(m)
    lam,U=np.linalg.eigh(b/np.outer(root,root))
    if steps is None:
        uptake=-np.expm1(-lam)
    else:
        uptake=-np.expm1(-steps*np.log1p(lam/steps))
    transfer=(params['Y0']-params['Ysat'])*np.dot((U.T@root)**2,uptake)
    return float(transfer/(params['area_m2']*params['duration_s']))


def frozen_check(obj,widths):
    params=[parameters(obj,u) for u in widths]
    result={}
    for name,equal,off in [('original',False,False),('isolated',False,True),
                           ('equal_storage',True,False),('equal_isolated',True,True)]:
        series=[frozen_flux(p,equal_storage=equal,no_link=off) for p in params]
        result[name]=dict(flux=series,relative_spread=float(np.ptp(series)/abs(series[1])))
    return dict(coefficients=params,summary=result)
