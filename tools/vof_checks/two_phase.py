"""Small closed-passage and detached-droplet checks for LICA's coupled VOF path."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time
import numpy as np
from lica_thermal.vof import GeometricVOF, PLIC
from lica_thermal.vof_flow import ClosedTwoPhase, Phases, peak
from lica_thermal.moving_mass import MovingMassProjection
from lica_thermal.gyroid_cut import GyroidCut
from lica_thermal.runner import atomic_json

FLUID=Phases(1000.,1.,1.e-3,1.8e-5)
ROOT=Path(__file__).resolve().parents[2]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sphere(n,radius,dx):
    """Cell fractions by Gauss quadrature of analytic spherical sections."""
    # Even n, origin aligned with cell boundaries. One octant suffices.
    if n%2 or not 0<radius<dx*n/2:
        raise ValueError("Use an even grid and a contained liquid sphere")
    r=radius/dx
    c=np.arange(n//2,dtype=float)
    x,y,z=np.meshgrid(c,c,c,indexing='ij')
    b=((x+1)**2+(y+1)**2+(z+1)**2<=r*r).astype(float)
    mix=(x*x+y*y+z*z<r*r)&(b==0.)
    nodes,weights=np.polynomial.legendre.leggauss(96)
    lo=x[mix,None]
    span=np.minimum(1.,r-lo)
    xx=lo+span*.5*(nodes+1)
    rr=np.maximum(r*r-xx*xx,0.)
    def rect(yy,zz):
        # Area of [0,yy] x [0,zz] inside the section disk.
        stop=np.minimum(yy,np.sqrt(rr))
        split=np.minimum(stop,np.sqrt(np.maximum(rr-zz**2,0.)))
        def primitive(s):
            ratio=np.divide(s,np.sqrt(rr),out=np.zeros_like(s),where=rr>0)
            return .5*(s*np.sqrt(np.maximum(rr-s*s,0.))+rr*np.arcsin(np.minimum(1.,ratio)))
        return split*zz+primitive(stop)-primitive(split)
    yy=y[mix,None];zz=z[mix,None]
    area=rect(yy+1,zz+1)-rect(yy,zz+1)-rect(yy+1,zz)+rect(yy,zz)
    b[mix]=np.clip(.5*span[:,0]*(area@weights),0.,1.)
    b=(b+b.transpose(1,2,0)+b.transpose(2,0,1))/3
    for d in range(3):
        b=np.concatenate([np.flip(b,d),b],axis=d)
    return b


def drop_case(k,pr,n,steps=4):
    dx=.024/n
    radius=.007
    sigma=.072
    dt=1.e-5
    grid=GeometricVOF(k,(n,)*3,dx)
    a=sphere(n,radius,dx)
    volume=a.sum()*grid.box
    flow=ClosedTwoPhase(grid,pr,FLUID,[0,0,0],sigma=sigma)
    u=flow.zeros()
    history=[]
    for i in range(steps):
        a,u,p,log=flow.advance(a,u,dt,step=i)
        inside=a>1-1.e-6
        outside=a<1.e-6
        dp=float(p[inside].mean()-p[outside].mean())
        error=abs(dp/(2*sigma/radius)-1)
        vdiff=abs(a.sum()*grid.box/volume-1)
        if (error>.01 or vdiff>1.e-11 or peak(u)>1.e-4 or log['pcg']==0):
            raise AssertionError((n,dp,vdiff,log))
        history.append(dict(step=i+1,dp_Pa=dp,relative_error=error,peak_m_s=peak(u),
                            liquid_error=float(vdiff),pcg=log['pcg'],continuity=log['continuity']))
    return dict(n=n,sigma_N_m=sigma,radius_m=radius,dx_m=dx,dt_s=dt,
                exact_Pa=2*sigma/radius,initial_volume_relative=float(volume/(4*np.pi/3*radius**3)-1),
                sampling='mean of cells with alpha>1-1e-6 minus mean with alpha<1e-6',
                history=history)


def still_case(k,pr):
    grid=GeometricVOF(k,(16,10,6),.001)
    y=np.indices(grid.shape)[1]
    a=np.clip(5.3-y,0.,1.)
    original=a.copy()
    flow=ClosedTwoPhase(grid,pr,FLUID,[0.,-9.81,0.])
    u=flow.zeros()
    steps=75
    for i in range(steps):
        a,u,p,log=flow.advance(a,u,.00012,step=i)
    # Integrate the density column independently, using liquid fill height.
    rho=1+999*original
    err=float(abs(np.diff(p,axis=1)+.00981*(rho[:,1:]+rho[:,:-1])/2).max())
    if peak(u)>1.e-12 or err>1.e-10 or not np.array_equal(a,original):
        raise AssertionError((peak(u),err))
    return dict(shape=list(grid.shape),steps=steps,dt_s=.00012,dp_residual_Pa=err,
                peak_velocity_m_s=peak(u),max_alpha_change=float(abs(a-original).max()),
                scope='layer-balanced hydrostatics, zero residual forcing, native PCG need not run')


def exchange(k,pr,source,out):
    if source:
        g=GyroidCut.load(source/'geometry.npz',json.loads((source/'geometry_audit.json').read_text()))
    else:
        g=GyroidCut(12).build()
    grid=GeometricVOF.gyroid(k,g,1)
    if g.shape[0]%2:
        raise ValueError("Use an even number of cells along x")
    # Closed ends, vertical separation at x=L/2. Initial motion is zero.
    # The comparison has equal phase densities and the same dynamic viscosities.
    x,y,z=np.meshgrid(*g.centres,indexing='ij')
    right=x>=g.edges[0][-1]/2
    initial=(grid.active&~right).astype(float)
    gravity=[0.,-9.81,0.]
    flow=ClosedTwoPhase(grid,pr,FLUID,gravity)
    neutral=ClosedTwoPhase(grid,pr,Phases(1.,1.,FLUID.mu_l,FLUID.mu_g),gravity)
    a=initial.copy()
    u=neutral.zeros()
    for i in range(10):
        a,u,p,check=neutral.advance(a,u,.0001,step=i)
    if peak(u)>1.e-13 or not np.array_equal(initial,a):
        raise AssertionError("No initial forcing with equal densities")
    t=0.
    hist=[]
    v0=float((initial*grid.vol).sum())
    yf=np.asarray(g.phase_centroids[1][...,1])
    def center(a):
        return float((a[grid.active]*grid.vol[grid.active]*yf[grid.active]).sum()/v0)
    def snapshot(index,p=None):
        fields=dict(t_s=t,alpha=a,**{f'u{d}':v for d,v in enumerate(u)})
        if p is not None:
            fields['pressure_Pa']=p
        np.savez_compressed(out/f'state_{index:02d}.npz',**fields)
    np.savez_compressed(out/'support.npz',volume=grid.vol,dx=grid.dx,centroid_y_m=yf,
                        **{f'area{d}':ar for d,ar in enumerate(grid.areas)})
    snapshot(0)
    dt_max=1.e-4
    for frame in range(1,11):
        end=frame*.0025
        while end-t>1.e-14:
            dt=flow.timestep(u,min(dt_max,end-t),courant=.28)
            if dt<1.e-9 or len(hist)>=1500:
                raise RuntimeError('Small-step guard, reduce physical interval')
            a,u,p,log=flow.advance(a,u,dt,step=len(hist))
            t+=dt
            liquid=a*grid.vol
            e=float(abs(liquid.sum()/v0-1))
            if (e>1.e-10 or log['continuity']>1.e-11 or log['mass_relative']>1.e-10
                    or np.any(a[~grid.active]) or not 0<=a.min()<=a.max()<=1):
                raise AssertionError(log)
            hist.append(dict(t_s=t,dt_s=dt,step=len(hist)+1,right_m3=float(liquid[right].sum()),
                             center_y_m=center(a),liquid_relative=e,**log))
        snapshot(frame,p)
        atomic_json(out/'progress.json',dict(frame=frame,t_s=t,last=hist[-1]))
    if (hist[-1]['right_m3']<.0001*v0 or center(a)>=center(initial)
            or not sum(r['cut_plic'] for r in hist) or not max(r['stress_iterations'] for r in hist)):
        raise AssertionError("Insufficient two-way exchange")
    atomic_json(out/'history.json',hist)
    return dict(grid_shape=list(grid.shape),active=int(grid.active.sum()),
                cuts=int(grid.partial.sum()),passage=1,initial_liquid_m3=v0,
                initial_center_y_m=center(initial),end_center_y_m=center(a),steps=len(hist),
                end_s=t,dt_max_s=dt_max,dt_min_s=min(r['dt_s'] for r in hist),
                initial='liquid x<L/2, gas x>=L/2, at rest',gravity_m_s2=gravity,
                pressure_scale='gauge per connected component',sigma_N_m=0.,
                boundaries='stationary sealed ports, zero wall normal flux, lumped wall shear',
                scope='gravity-only numerical exchange, no contact-angle or capillary force in this passage',
                cut_reconstructions=sum(r['cut_plic'] for r in hist),
                equal_density_control=dict(steps=10,max_alpha_change=0.,peak_m_s=0.),
                end_right_m3=hist[-1]['right_m3'],
                maxima={key:max(r[key] for r in hist) for key in
                        ('liquid_relative','mass_relative','continuity','linear','passes','pcg',
                         'peak_velocity_m_s','courant','dissipation_W','rhs_roundoff_m3_s')},
                total_roundoff_m3=sum(r['roundoff_m3'] for r in hist))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--build',type=Path,default=Path('build/plic_002'))
    parser.add_argument('--pressure',type=Path,default=Path('build/moving_mass_002'))
    parser.add_argument('--reuse-geometry',type=Path)
    parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args()
    import psutil
    proc=psutil.Process()
    if hasattr(proc,'cpu_affinity'):
        allowed=proc.cpu_affinity()
        proc.cpu_affinity(allowed[-2:])
    if os.name=='nt':
        proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    for f in (ROOT/'runs').glob('active*.json'):
        owner=json.loads(f.read_text())
        if owner.get('active'):
            try:
                pid=psutil.Process(owner['runner_pid'])
            except psutil.NoSuchProcess:
                continue
            if abs(pid.create_time()-owner['runner_create_time'])<.001:
                raise RuntimeError('Existing project controller: '+f.name)
    os.environ['OMP_NUM_THREADS']='2'
    start=time.monotonic()
    out=args.output
    out.mkdir(parents=True,exist_ok=False)
    files=['lica_thermal/'+s+'.py' for s in
           ('vof','vof_momentum','vof_flow','vof_surface','gyroid_cut','moving_mass')]
    files+=['src/plic3d.f90','tools/vof_checks/two_phase.py']
    identity={s:sha(ROOT/s) for s in files}
    meta=json.loads((args.pressure/'provenance.json').read_text())
    if sha(args.pressure/'moving_mass.dll')!=meta['dll_sha256']:
        raise RuntimeError('Moving pressure binary differs')
    pr=MovingMassProjection(args.pressure)
    k=PLIC(args.build,2)
    result=dict(fluid_SI=vars(FLUID),sources=identity,pressure_binary=meta['dll_sha256'],
                plic_binary=k.meta['library_sha256'],affinity=proc.cpu_affinity())
    if args.reuse_geometry:
        result['geometry_sha256']=sha(args.reuse_geometry/'geometry.npz')
    try:
        result['horizontal']=still_case(k,pr)
        result['laplace']=[drop_case(k,pr,n) for n in (28,32,36,40,48)]
        atomic_json(out/'benchmarks.json',result)
        result['exchange']=exchange(k,pr,args.reuse_geometry,out)
        if any(sha(ROOT/s)!=h for s,h in identity.items()):
            raise RuntimeError('Code changed during run')
        result['elapsed_s']=time.monotonic()-start
        atomic_json(out/'result.json',result)
        print(json.dumps(result['exchange'],indent=2))
    except Exception as e:
        atomic_json(out/'failed.json',dict(error=str(e),elapsed_s=time.monotonic()-start))
        raise


if __name__=='__main__':
    main()
