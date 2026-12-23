"""Reproducible contact-angle and transient wetting tests on two wall shapes."""
import argparse,os
from lica_thermal.runner import atomic_json
from tools.vof_checks.two_phase import ROOT,sha
import json, time
from pathlib import Path
import numpy as np
from lica_thermal.vof_wetting import embedded_grid,WallAngle
from lica_thermal.vof_flow import ClosedTwoPhase,peak
from lica_thermal.vof import PLIC
from lica_thermal.moving_mass import MovingMassProjection
from tools.vof_checks.two_phase import FLUID

R=.00625
RW=.032
SURFACE=.00435
SIGMA=.072

def support(k,n,kind):
    if kind not in ('plane','sphere'):
        raise ValueError('Expected plane or sphere')
    h=.024/n
    x=(np.arange(n+1)-n/2)*h
    y=np.arange(round(.018/h)+1)*h
    H=np.full((n+1,n+1),SURFACE)
    if kind=='sphere':
        H+=np.sqrt(RW**2-x[:,None]**2-x[None,:]**2)-RW
    level=y[None,:,None]-H[:,None,:]
    return embedded_grid(k,level,h),H


def drop(grid,H,kind,theta):
    """Quadrature of a spherical cap over the represented triangular wall."""
    h=grid.dx[0]
    c=np.cos(np.deg2rad(theta))
    cy=(SURFACE-R*c if kind=='plane' else
        SURFACE-RW+np.sqrt(RW**2+R**2-2*R*RW*c))
    n=grid.shape[0]
    p=np.argwhere(grid.active)
    lo=(p-np.array([n/2,0,n/2]))*h
    lo[:,1]-=cy
    # Cells entirely contained in the sphere are pure liquid.
    near=np.linalg.norm(np.maximum(abs(lo+h/2)-h/2,0),axis=1)<R
    full=np.linalg.norm(abs(lo+h/2)+h/2,axis=1)<R
    a=np.zeros(grid.shape)
    a[tuple(p[full].T)]=1.
    ids=p[near&~full]
    nodes,w=np.polynomial.legendre.leggauss(32)
    u,v=np.meshgrid((nodes+1)/2,(nodes+1)/2,indexing='ij')
    u=u.ravel(); v=v.ravel(); weights=np.outer(w,w).ravel()/4
    for start in range(0,len(ids),256):
        i,j,l=ids[start:start+256].T[:,:,None]
        wall=(H[i,l]*(1-np.maximum(u,v))+H[i+1,l]*np.maximum(u-v,0)+
              H[i,l+1]*np.maximum(v-u,0)+H[i+1,l+1]*np.minimum(u,v))
        span=np.sqrt(np.maximum(R**2-((i-n/2+u)*h)**2-((l-n/2+v)*h)**2,0))
        floor=np.maximum(wall,j*h)
        length=np.maximum(0,np.minimum(cy+span,(j+1)*h)-np.maximum(cy-span,floor))
        fluid=np.maximum(0,(j+1)*h-floor)@weights
        fill=np.divide(length@weights,fluid,out=np.zeros(len(i)),where=fluid>0.)
        a[i[:,0],j[:,0],l[:,0]]=np.clip(fill,0.,1.)
    return a

def centroid(g,a):
    y=(np.arange(g.shape[1])+.5)*g.dx[1]
    return float(((g.vol*a).sum(axis=(0,2))@y)/(g.vol*a).sum())

def fit_cap(grid,a,kind):
    """Apparent angle via an unconstrained sphere fit, excluding all wall cuts."""
    points=[]
    for d in range(3):
        left=[slice(None)]*3
        right=left.copy()
        left[d]=slice(None,-1)
        right[d]=slice(1,None)
        left,right=tuple(left),tuple(right)
        low,high=a[left],a[right]
        crossing=((low>.5)!=(high>.5))&(grid.eps[left]==1)&(grid.eps[right]==1)
        ids=np.argwhere(crossing).astype(float)+.5
        ids[:,d]+=(.5-low[crossing])/(high[crossing]-low[crossing])
        points.append(ids*grid.dx)
    xyz=np.concatenate(points)
    origin=np.array([.012,SURFACE,.012])
    q=xyz-origin
    if len(q)<10:
        raise ValueError("Too few detached edge crossings to measure a cap")
    solution,_,rank,_=np.linalg.lstsq(np.column_stack([2*q,np.ones(len(q))]),
                                      (q*q).sum(axis=1),rcond=None)
    if rank!=4:
        raise ValueError('Rank-deficient sphere fit')
    center=solution[:3]
    radius=np.sqrt(solution[-1]+center@center)
    if kind=='plane':
        cosine=-center[1]/radius
    else:
        c=center+np.array([0.,RW,0.])
        cosine=(RW**2+radius**2-c@c)/(2*RW*radius)
    if not abs(cosine)<1:
        raise ValueError('Fit does not intersect the wall')
    rms=np.sqrt(np.mean((np.linalg.norm(q-center,axis=1)-radius)**2))
    return dict(apparent_deg=float(np.rad2deg(np.arccos(cosine))),fit_radius_mm=float(radius*1.e3),
                fit_rms_mm=float(rms*1.e3),surface_points=len(q))


def extent(grid,a):
    # Independent bulk diagnostic. Volume-weighted RMS radius around the
    # vertical axis uses cell centres and makes no contact-angle assumption.
    x=(np.arange(grid.shape[0])+.5)*grid.dx[0]-.012
    r2=x[:,None,None]**2+x[None,None,:]**2
    return float(np.sqrt((grid.vol*a*r2).sum()/(a*grid.vol).sum())*1.e3)


def pressure_jump(g,a,p):
    interior=g.eps==1.
    return float(p[(a>.999999)&interior].mean()-p[(a<.000001)&interior].mean())


def static_check(k,pr,n,kind,angle):
    g,H=support(k,n,kind)
    wet=WallAngle(g,angle)
    solver=ClosedTwoPhase(g,pr,FLUID,[0.,0.,0.],sigma=SIGMA,wetting=wet)
    a=drop(g,H,kind,angle)
    y,u,p,log=solver.advance(a,solver.zeros(),1.e-5,step=0)
    dp=pressure_jump(g,a,p)
    if wet.last['contact_count']==0 or not np.array_equal(y,a):
        raise AssertionError('Initial state or wetting line missing')
    return dict(kind=kind,n=n,theta_deg=angle,dp_Pa=dp,dp_relative=dp*R/(2*SIGMA)-1.,
                peak_m_s=peak(u),**wet.last,**fit_cap(g,a,kind))


def run(k,pr,n,kind,theta,folder,*,end_ms=20,ceiling=.0003,co=.30,max_vof_substeps=1):
    g,H=support(k,n,kind)
    wet=WallAngle(g,theta)
    solver=ClosedTwoPhase(g,pr,FLUID,[0.,0.,0.],sigma=SIGMA,wetting=wet,
                          max_vof_substeps=max_vof_substeps,vof_courant=co)
    # Same 90-degree initial cap for every imposed angle on a given support.
    a=drop(g,H,kind,90.)
    folder.mkdir(exist_ok=False)
    initial=float((g.vol*a).sum())
    u=solver.zeros()
    time_s=0.
    original=a.copy()
    hist=[]
    frames=[]
    def snapshot(i):
        metric=dict(t_s=float(time_s),center_y_mm=1.e3*centroid(g,a),
                    rms_radius_mm=extent(g,a),**fit_cap(g,a,kind))
        fields=dict(alpha=a,t_s=time_s,**{f'u{d}':v for d,v in enumerate(u)})
        if i:
            fields['p_Pa']=p
            metric['dp_Pa']=pressure_jump(g,a,p)
        np.savez_compressed(folder/f'frame_{i:02d}.npz',**fields)
        frames.append(metric)
        atomic_json(folder/'progress.json',metric)
    snapshot(0)
    for frame in range(1,11):
        end=end_ms*1.e-3*frame/10
        while end-time_s>1.e-14:
            dt=solver.timestep(u,min(ceiling,end-time_s),co)
            if dt<1.e-9 or len(hist)>1200:
                raise RuntimeError('Time-step guard')
            a,u,p,log=solver.advance(a,u,dt,step=len(hist))
            time_s+=dt
            error=abs(float((g.vol*a).sum())/initial-1)
            if (error>1.e-10 or log['continuity']>1.e-11 or log['mass_relative']>1.e-10
                    or np.any(a[~g.active]) or not 0<=a.min()<=a.max()<=1
                    or wet.last['contact_count']==0 or wet.last['max_angle_constraint_deg']>1.e-9):
                raise AssertionError((log,error,wet.last))
            hist.append(dict(t_s=time_s,dt=dt,liquid_relative=error,**log,**wet.last))
        snapshot(frame)
    out=dict(n=n,kind=kind,theta_deg=theta,initial_deg=90.,end_ms=end_ms,
             ceiling_s=ceiling,courant_target=co,steps=len(hist),initial_m3=initial,
             max_vof_substeps=max_vof_substeps,
             vof_substeps=sum(r.get('vof_substeps',1) for r in hist),
             alpha_L1=float((abs(a-original)*g.vol).sum()/initial),frames=frames,
             cut_reconstructions=sum(r['cut_plic'] for r in hist),
             dy_mm=frames[-1]['center_y_mm']-frames[0]['center_y_mm'],
             dr_mm=frames[-1]['rms_radius_mm']-frames[0]['rms_radius_mm'],
             maxima={key:max(row[key] for row in hist) for key in
                    ('peak_velocity_m_s','max_angle_constraint_deg','liquid_relative',
                     'continuity','mass_relative','courant','pcg','passes')})
    atomic_json(folder/'history.json',hist)
    atomic_json(folder/'result.json',out)
    print(kind,theta,len(hist),out['dy_mm'],out['dr_mm'],frames[-1]['apparent_deg'],flush=True)
    return out


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--build',type=Path,default=Path('build/plic_002'))
    parser.add_argument('--pressure',type=Path,default=Path('build/moving_mass_002'))
    args=parser.parse_args()
    import psutil
    proc=psutil.Process()
    proc.cpu_affinity(proc.cpu_affinity()[-2:])
    if os.name=='nt':
        proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    os.environ['OMP_NUM_THREADS']='2'
    for f in (ROOT/'runs').glob('active*.json'):
        o=json.loads(f.read_text())
        if o.get('active'):
            try:
                runner=psutil.Process(o['runner_pid'])
            except psutil.NoSuchProcess:
                continue
            if abs(runner.create_time()-o['runner_create_time'])<.001:
                raise RuntimeError('Active LICA project controller')
    start=time.monotonic()
    paths=['lica_thermal/'+s+'.py' for s in ('vof','vof_flow','vof_momentum','vof_wetting',
            'vof_surface','moving_mass','gyroid_cut')]
    paths+=['src/plic3d.f90','tools/vof_checks/wetting.py','tools/vof_checks/two_phase.py']
    source={p:sha(ROOT/p) for p in paths}
    meta=json.loads((args.pressure/'provenance.json').read_text())
    if sha(args.pressure/'moving_mass.dll')!=meta['dll_sha256']:
        raise RuntimeError('Pressure binary changed')
    k=PLIC(args.build,2)
    pr=MovingMassProjection(args.pressure)
    out=args.output
    out.mkdir(exist_ok=False,parents=True)
    data=dict(sources=source,fluid=vars(FLUID),sigma_N_m=SIGMA,drop_radius_m=R,wall_radius_m=RW,
              cpu=proc.cpu_affinity(),plic_sha=k.meta['library_sha256'],pressure_sha=meta['dll_sha256'],
              laplace_Pa=2*SIGMA/R,static=[],runs=[])
    try:
        for n in (24,32,40):
            for kind in ('plane','sphere'):
                for theta in (60,90,120):
                    data['static'].append(static_check(k,pr,n,kind,theta))
                    atomic_json(out/'static.json',data['static'])
        for kind in ('sphere','plane'):
            for theta in (60,90,120):
                data['runs'].append(run(k,pr,24,kind,theta,out/f'{kind}_{theta}'))
        if any(sha(ROOT/p)!=s for p,s in source.items()):
            raise RuntimeError('Running source changed')
        data['elapsed_s']=time.monotonic()-start
        atomic_json(out/'result.json',data)
    except Exception as exc:
        atomic_json(out/'stopped.json',dict(reason=str(exc),elapsed_s=time.monotonic()-start))
        raise


if __name__=='__main__':
    main()
