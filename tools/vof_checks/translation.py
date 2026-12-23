"""Translation of a 3D drop at water/gas density ratio; no capillary forcing."""
from pathlib import Path
import argparse
import json
import numpy as np
from lica_thermal.vof import GeometricVOF,PLIC,mixture_mass_flux
from lica_thermal.vof_momentum import advect_momentum
from lica_thermal.moving_mass import MovingMassProjection
from .return_flow import initial


def check(k,n=24):
    dx=1./n
    grid=GeometricVOF(k,(n,n,n),dx)
    orig=initial(n)
    alpha=orig.copy()
    speed=np.array([.15,.10,.05])
    velocity=[area*0+u for area,u in zip(grid.areas,speed)]
    rates=[area*u for area,u in zip(grid.areas,speed)]
    # One unit of time is 0.15 m, 0.10 m and 0.05 m of translation.
    steps=int(np.ceil(grid.flow(rates)/.38))
    dt=1./steps
    integrated=[q*dt for q in rates]
    old_m=lambda a: (1.+999.*a)*grid.vol
    projection=MovingMassProjection('build/moving_mass_002')
    edges=[np.linspace(0.,1.,n+1)]*3
    worst=momentum=delta=front_cfl=dual_cfl=pr=correction=0.
    for step in range(steps):
        nxt,f,stat=grid.advance(alpha,rates,dt,inflow=np.zeros((3,2)),step=step)
        m=mixture_mass_flux(f,integrated,1000.,1.)
        after,r=advect_momentum(velocity,old_m(alpha),old_m(nxt),m)
        worst=max(worst,r['mass_relative'])
        momentum=max(momentum,r['momentum_defect_kg_m_s'])
        front_cfl=max(front_cfl,stat['courant'])
        dual_cfl=max(dual_cfl,r['dual_courant'])
        delta=max(delta,max(float(np.max(abs(v-u))) for v,u in zip(after,speed)))
        if step in [0,steps//2,steps-1]:
            checked,_,audit=projection.project(edges,m,dt,old_m(alpha),old_m(nxt),
                              grid.areas,pressure_kind=(1,)*6,tolerance=1.e-11)
            pr=max(pr,audit['relative_integrated_mass_defect'])
            correction=max(correction,max(float(np.max(abs(x-y))) for x,y in zip(m,checked)))
        alpha=nxt
        velocity=after
    def center(a):
        return np.array([((np.arange(n)+.5)*dx)@np.moveaxis(a,k,0).reshape(n,-1).sum(1)/a.sum() for k in range(3)])
    shift=center(alpha)-center(orig)
    relative_volume=float(abs(alpha.sum()/orig.sum()-1))
    if (delta>1.e-9 or worst>1e-10 or pr>1e-9 or relative_volume>1e-10
            or np.max(abs(shift-speed))>.10*dx):
        raise AssertionError((delta,worst,pr,relative_volume,shift))
    return dict(n=n,steps=steps,ratio=1000,centroid_change_m=shift.tolist(),exact_m=speed.tolist(),
                velocity_error_m_s=delta,volume_change_relative=relative_volume,
                local_mass_relative=worst,dual_momentum_roundoff_kg_m_s=momentum,pressure_relative=pr,
                max_mass_projection_change_kg=correction,courant=front_cfl,dual_courant=dual_cfl)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--build',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    kernel=PLIC(args.build,2)
    results=[check(kernel,n) for n in (20,32)]
    with args.output.open('x') as f:
        json.dump(results,f,indent=2,allow_nan=False)
    print(results)
