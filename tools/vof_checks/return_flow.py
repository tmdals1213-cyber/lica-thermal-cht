"""Prescribed solenoidal transport: same flow, different flux discretizations."""
from pathlib import Path
import argparse
import json
import time
import numpy as np
from lica_thermal.vof import GeometricVOF,PLIC,div,mixture_mass_flux
from lica_thermal.gyroid_cut import CORNERS,TETS,positive_simplex


def initial(n):
    # Use volume intersections, not center sampling. The discrete initial
    # field is also the exact full-cycle return field for this test.
    dx=1./n
    p=np.stack(np.meshgrid(*(3*[np.arange(n)*dx]),indexing='ij'),axis=-1)
    r=np.linalg.norm(p.reshape(-1,1,3)+dx*CORNERS-.35,axis=-1)
    level=.15-r
    y=(level.min(1)>=0).astype(float)
    mix=(level.min(1)<0)&(level.max(1)>0)
    corners=np.broadcast_to(CORNERS.astype(float),(int(mix.sum()),8,3))
    for t in TETS:
        y[mix]+=positive_simplex(corners[:,t],level[mix][:,t])[0]
    return y.reshape((n,)*3)


def vortex(n):
    # Common reversible 3D vortex. Each staggered derivative is proportional
    # to sin(2*pi*x)sin(2*pi*y)sin(2*pi*z), so (2,-1,-1) sums to zero.
    center=np.sin(2*np.pi*(np.arange(n)+.5)/n)
    face=np.sin(np.pi*np.arange(n+1)/n)**2
    face[[0,-1]]=0.
    q=[]
    for d,m in enumerate((2.,-1.,-1.)):
        v=[center]*3
        v[d]=face
        q.append(m*v[0][:,None,None]*v[1][None,:,None]*v[2][None,None,:]/n**2)
    return q


def donor(a,flux,vol):
    carried=[]
    for d,rate in enumerate(flux):
        x=rate.take(range(1,a.shape[d]),axis=d)
        y=np.zeros_like(rate)
        sl=(slice(None),)*d+(slice(1,-1),)
        y[sl]=x*np.where(x>=0,a.take(range(a.shape[d]-1),axis=d),a.take(range(1,a.shape[d]),axis=d))
        carried.append(y)
    return a-div(carried)/vol


def run(n,kernel,output,period=.8):
    op=GeometricVOF(kernel,(n,)*3,1./n)
    ref=initial(n)
    start=time.monotonic()
    y=ref.copy()
    up=ref.copy()
    unit=vortex(n)
    steps=2*int(np.ceil(period*op.flow(unit)/.88))
    dt=period/steps
    history=[]
    before=ref.sum()
    max_mass=max_balance=repair=max_cfl=0.
    frames={'initial':y.copy()}
    for it in range(steps):
        # Exact integral of cos(pi*t/T); average velocity for this step.
        avg=(np.sin((it+1)*np.pi/steps)-np.sin(it*np.pi/steps))*steps/np.pi
        q=[f*avg for f in unit]
        moved=[dt*v for v in q]
        previous=y
        y,f,r=op.advance(y,q,dt,step=it)
        up=donor(up,moved,op.box)
        m=mixture_mass_flux(f,moved,997.,1.18)
        residual=(997.-1.18)*(y-previous)*op.vol+div(m)
        max_mass=max(max_mass,float(np.max(abs(residual))/(997.*op.box)))
        max_balance=max(max_balance,float(abs(y.sum()/before-1)))
        max_cfl=max(max_cfl,r['courant'])
        repair+=r['roundoff_m3']
        if (it+1)==steps//2:
            frames.update(stretched=y.copy(),donor_stretched=up.copy())
    def error(a):
        return float(abs(a-ref).sum()/before)
    stats=dict(n=n,period_s=period,steps=steps,courant=max_cfl,
               liquid_integral_relative=max_balance,mass_residual_per_water_cell=max_mass,
               roundoff_relative=float(repair/(before*op.box)),plic_error=error(y),
               donor_error=error(up),plic_volume_min=float(y.min()),plic_volume_max=float(y.max()),
               elapsed_s=time.monotonic()-start)
    if max_mass>1.e-9 or max_balance>1.e-9 or not error(y)<error(up):
        raise AssertionError(stats)
    np.savez_compressed(Path(output)/f'return_{n}.npz',**frames,returned=y,donor_returned=up)
    return stats


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--build',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--sizes',type=int,nargs='+',default=[16,24,32,48])
    p.add_argument('--period',type=float,default=.8)
    p.add_argument('--workers',type=int,default=2)
    a=p.parse_args()
    a.output.mkdir(exist_ok=False,parents=True)
    engine=PLIC(a.build,a.workers)
    results=[]
    for n in a.sizes:
        entry=run(n,engine,a.output,a.period)
        results.append(entry)
        print(json.dumps(entry),flush=True)
    if not all(b['plic_error']<a['plic_error'] for a,b in zip(results,results[1:])):
        raise AssertionError("Interface return error must fall with refinement")
    (a.output/'return.json').write_text(json.dumps(results,indent=2,allow_nan=False))
