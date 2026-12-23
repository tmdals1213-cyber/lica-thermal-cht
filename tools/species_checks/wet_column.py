"""Thermal/vapor response -> planar VOF -> LICA mass projection -> new gap.

The gas reservoir is 30 C, 60% RH. Both phases have constant properties.
Quasi-steady axial conduction/diffusion, zero liquid bulk speed, low gas Pe.
The cross section is an extruded IBM annulus. The interface is one plane;
there is no multidimensional shape reconstruction or surface tension here.
"""
from pathlib import Path
import argparse
import csv
import json
import numpy as np
from scipy.integrate import solve_ivp
from .wet_annulus import annulus, DEPTH
from .vof_front import L, RL, RG
from lica_thermal.moving_mass import MovingMassProjection
from lica_thermal.phase_change import phase_transfer, advance_flat_front
from lica_thermal.wet_surface import wet_interface

D, KG, KL = 2.5e-5, .026, .60
BULK, RH = 303.15, .60


def simulate(projector, label, n=24, nz=10, duration_s=60., steps=32):
    cold = label == 'condensation'
    backing = 283.15 if cold else 308.15
    volume, _, faces, *_ = annulus(n)
    x = np.linspace(-.014,.014,n+1)
    z = np.linspace(0.,DEPTH,nz+1)
    cross = volume[0,:,:,0]/DEPTH
    a = cross.sum()
    aperture = [np.repeat(q[0]/nz,nz,axis=2) for q in faces[:2]]
    aperture.append(np.broadcast_to(cross[...,None],(n,n,nz+1)).copy())
    predictor = [np.zeros_like(q) for q in aperture]
    # Start half a micron away from the next Cartesian face in either case.
    h0 = .005+(-.5e-6 if cold else .5e-6)
    dt = duration_s/steps
    def solve_at(h):
        response = a/(DEPTH-h)
        return wet_interface(BULK,RH,backing,KL*a/h,RG*D*response,KG*response,hfg_J_kg=L)
    def rhs(t,y):
        return [solve_at(y[0])['to_liquid_kg_s']/(RL*a)]
    ref = solve_ivp(rhs,[0.,duration_s],[h0],rtol=1.e-12,atol=1.e-15)
    if not ref.success:
        raise RuntimeError('Reference ODE failed')
    target = float(ref.y[0,-1])
    h = h0
    rows = []
    transferred = vented = latent = 0.
    worst = 0.
    for i in range(steps):
        old = solve_at(h)
        mid = h+.5*dt*old['to_liquid_kg_s']/(RL*a)
        m = solve_at(mid)
        budget = phase_transfer(m['to_liquid_kg_s']*(cross/a),dt,RL,RG,L)
        h1, vf, alpha0, alpha1 = advance_flat_front(z,h,cross,budget)
        m0 = vf*(RG+(RL-RG)*alpha0)
        m1 = vf*(RG+(RL-RG)*alpha1)
        # Active storage is the actual two-phase mixture mass. Do not also
        # insert the same phase change as an external total-mass source.
        flux, _, audit = projector.project([x,x,z],predictor,dt,m0,m1,aperture,
                         pressure_kind=(0,0,0,0,0,1),tolerance=1.e-11)
        gas_out = float(flux[2][:,:,-1].sum())
        if not (alpha1.min()>=0 and alpha1.max()<=1):
            raise AssertionError("VOF bounds")
        worst = max(worst,audit['relative_integrated_mass_defect'])
        transferred += budget.liquid_kg.sum()
        vented += gas_out
        latent += budget.latent_J.sum()
        rows.append(dict(t_s=(i+1)*dt,height_m=h1,mid_wall_K=m['surface_K'],
                         to_liquid_kg_s=m['to_liquid_kg_s'],gas_out_kg_s=gas_out/dt,
                         latent_W=m['latent_W'],heat_defect_W=m['energy_defect_W'],
                         gas_Pe=abs(gas_out/(dt*RG*a))*(DEPTH-mid)/D))
        h = h1
    expected = transferred*(1/RL-1/RG)
    liquid = (h-h0)*a*RL
    errors = dict(height_vs_ode_m=abs(h-target),
                  liquid_relative=abs(liquid/transferred-1.),
                  expansion_relative=abs((vented/RG)/expected-1.),
                  energy_relative=abs(latent/(liquid*L)-1.),
                  pressure_local_relative=worst)
    passed = (max(errors.values())<1.e-8 and errors['height_vs_ode_m']<1.e-11
              and np.sign(h-h0)==(1 if cold else -1)
              and (h0-.005)*(h-.005)<0 and max(abs(r['heat_defect_W']) for r in rows)<1.e-10
              and max(r['gas_Pe'] for r in rows)<.05)
    if not passed:
        raise AssertionError((h,h0,errors))
    return dict(passed=True,grid=[n,n,nz],duration_s=duration_s,steps=steps,backing_K=backing,
                initial_height_m=h0, final_height_m=h, displacement_um=(h-h0)*1.e6,
                initial=solve_at(h0),final=solve_at(h),integrated_to_liquid_kg=float(transferred),
                integrated_latent_J=float(latent),vented_volume_m3=float(vented/RG),
                peak_gas_Pe=max(r['gas_Pe'] for r in rows),errors=errors),rows


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False)
    projector = MovingMassProjection('build/moving_mass_002')
    result = {}
    for label in ('condensation','evaporation'):
        r,rows = simulate(projector,label)
        result[label]=r
        with (a.output/f'{label}.csv').open('x',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    (a.output/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
