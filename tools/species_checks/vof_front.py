"""Moving LICA mass projection + sharp 1D liquid fraction in a cut annulus."""
from pathlib import Path
import argparse
import json
import numpy as np
from lica_thermal.moving_mass import MovingMassProjection
from lica_thermal.phase_change import phase_transfer, advance_flat_front
from .wet_annulus import annulus, DEPTH

RL, RG, L = 997., 1.18, 2.45e6


def one_case(projector, sign, n=24, nz=10):
    # The active x-y section has an IBM inner and outer cylinder.
    vol, _, area, *_ = annulus(n)
    x = np.linspace(-.014,.014,n+1)
    z = np.linspace(0.,DEPTH,nz+1)
    section = vol[0,:,:,0]/DEPTH
    areas = [np.repeat(q[0]/nz,nz,axis=2) for q in area[:2]]
    areas.append(np.broadcast_to(section[...,None],(n,n,nz+1)).copy())
    dt = .20
    # Prescribed test flux, chosen to cross a z-face in either direction.
    j = sign*.02
    transfer = phase_transfer(j*section,dt,RL,RG,L)
    h0 = .005-sign*1.e-6
    h1,fluid,old,new = advance_flat_front(z,h0,section,transfer)
    density = lambda a: RG+(RL-RG)*a
    old_mass, new_mass = density(old)*fluid, density(new)*fluid
    flux, pressure, audit = projector.project(
        [x,x,z],[np.zeros_like(a) for a in areas],dt,old_mass,new_mass,areas,
        pressure_kind=(0,0,0,0,0,1), tolerance=1.e-11)
    outlet = float(flux[2][:,:,-1].sum())
    predicted = float(transfer.expansion_m3.sum())
    measured = outlet/RG
    scale = abs(float(transfer.liquid_kg.sum()))
    loss = float(((new-old)*fluid).sum()*RL)
    gas = float(((old-new)*fluid).sum()*RG)
    immersed = (section>0)&(section<(x[1]-x[0])**2*(1.-1.e-10))
    old_mix = (old>0)&(old<1)
    new_mix = (new>0)&(new<1)
    errors = dict(front_absolute_m=abs(h1-(h0+j*dt/RL)),
        liquid_relative=abs(loss-transfer.liquid_kg.sum())/scale,
        gas_relative=abs(gas+outlet-transfer.gas_kg.sum())/scale,
        expansion_relative=abs(measured-predicted)/abs(predicted),
        latent_relative=abs(loss*L-transfer.latent_J.sum())/(L*scale),
        pressure_local_relative=audit['relative_integrated_mass_defect'])
    ok = (all(np.isfinite(list(errors.values()))) and max(errors.values()) < 1.e-8
          and errors['front_absolute_m']<1.e-14 and np.all((new>=0)&(new<=1))
          and np.any(immersed) and np.any(new_mix) and not np.any(old_mix&new_mix)
          and np.all(np.isfinite(pressure[fluid>0])))
    if not ok:
        raise AssertionError(errors)
    return dict(signed_flux_kg_m2_s=j,dt_s=dt,old_height_m=h0,new_height_m=h1,
                moved_um=(h1-h0)*1.e6,cut_columns=int(immersed.sum()),grid=[n,n,nz],
                target_expansion_m3=predicted, outlet_volume_m3=measured,
                latent_J=float(transfer.latent_J.sum()),errors=errors,
                native_iterations=audit['iterations'], passed=bool(ok))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output',required=True,type=Path)
    a = p.parse_args()
    proj = MovingMassProjection('build/moving_mass_002')
    results = {label:one_case(proj,sign) for label,sign in [('evaporation',-1),('condensation',1)]}
    a.output.parent.mkdir(exist_ok=True,parents=True)
    with a.output.open('x',encoding='utf-8') as f:
        json.dump(results,f,allow_nan=False,indent=2)
    print(json.dumps(results,indent=2))


if __name__=='__main__':
    main()
