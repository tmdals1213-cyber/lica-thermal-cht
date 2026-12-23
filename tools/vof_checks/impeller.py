"""Non-axisymmetric paddle in rotor axes with a fixed circular casing."""
import argparse
from pathlib import Path
import numpy as np
from lica_thermal.runner import atomic_json
from lica_thermal.vof_wetting import embedded_grid
from lica_thermal.vof_flow import Phases
from lica_thermal.vof_rotor import RigidFrame
from .spin import SpinningWall,WallAngle,ClosedTwoPhase,PLIC,MovingMassProjection


def rig(k,pr,w):
    n=38
    h=.024/n
    i,j,z=np.indices((n+1,n+1,4))
    x=i-n/2
    y=j-n/2
    level=np.minimum((n/2-1.34)**2-x**2-y**2,x**2+6.*y**2-(.25*n+.13)**2)
    g=embedded_grid(k,level,h)
    origin=[.012,.012,0.]
    frame=RigidFrame(g,origin,[0.,0.,w])
    wall=SpinningWall(WallAngle(g,90.),origin,[0,0,1],-w,stationary_inside_m=.0084)
    f=ClosedTwoPhase(g,pr,Phases(850.,1.2,.025,1.85e-5),[0,0,0],rotor=wall,
                     slip_axes=(2,),rotating_frame=frame,max_vof_substeps=16)
    return f


def run(k,pr,w,out):
    f=rig(k,pr,w)
    g=f.grid
    # Initially at rest relative to paddle, flat interface one row above its tip.
    a0=(g.active & (np.indices(g.shape)[1]<24)).astype(float)
    a=a0.copy()
    initial=np.sum(g.vol*a)
    u=f.zeros()
    t=0.
    history=[]
    path=out/str(int(w))
    path.mkdir()
    np.savez_compressed(path/'initial.npz',alpha=a0,volume=g.vol,dx=g.dx)
    while t<.012-1.e-13:
        dt=f.timestep(u,min(.00025,.012-t))
        ang=w*(t+.5*dt)
        f.g[:]=[-9.81*np.sin(ang),-9.81*np.cos(ang),0.]
        a,u,p,log=f.advance(a,u,dt,step=len(history))
        t+=dt
        log.update(t_s=t,angle_rad=w*t,volume_defect=float(abs(np.sum(g.vol*a)/initial-1.)),
                   L1=float(np.sum(g.vol*abs(a-a0))/initial))
        history.append(log)
        if len(history)%12==0 or t>=.012-1.e-13:
            np.savez_compressed(path/f'frame_{len(history):04d}.npz',alpha=a,p=p,t=t,angle=w*t,
                                **{f'u{d}':v for d,v in enumerate(u)})
        if len(history)>1000:
            raise RuntimeError('Unexpected time-step collapse')
    row=dict(rad_s=w,shape=g.shape,final_angle_deg=float(np.degrees(w*t)),steps=len(history),
             time_s=t,alpha_L1=history[-1]['L1'],max_volume_error=max(q['volume_defect'] for q in history),
             max_coriolis_defect=max(q['coriolis_work_defect'] for q in history),
             max_continuity=max(q['continuity'] for q in history))
    if (row['max_volume_error']>1.e-10 or (w and row['alpha_L1']<=1.e-5)
            or (not w and row['alpha_L1']>1.e-10)):
        raise AssertionError(row)
    atomic_json(path/'history.json',history)
    print(row,flush=True)
    return row,a,g.vol


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',type=Path,required=True)
    out=ap.parse_args().out
    out.mkdir(parents=True,exist_ok=False)
    k=PLIC('build/plic_002',2)
    pr=MovingMassProjection('build/moving_mass_002')
    fwd,a,vol=run(k,pr,30.,out)
    rev,b,_=run(k,pr,-30.,out)
    rest,_,_=run(k,pr,0.,out)
    mirror=float(np.sum(abs(a-b[::-1])*vol)/np.sum(a*vol))
    if mirror>=.05*max(fwd['alpha_L1'],rev['alpha_L1']):
        raise AssertionError(mirror)
    atomic_json(out/'result.json',dict(cases=[fwd,rev,rest],mirror_L1=mirror))
