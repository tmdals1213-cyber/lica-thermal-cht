"""Analytic waves, native blade kinematics and resolved spinning-cap loads."""
import argparse,json
from pathlib import Path
import numpy as np
from lica_thermal.fwh import surface_signal,cut_load,blade_panels
from lica_thermal.vof_flow import Phases
from lica_thermal.runner import atomic_json
from .spin import SpinningWall,support,PLIC,WallAngle,ClosedTwoPhase,MovingMassProjection


def harmonic():
    # A translating subsonic point on the observer axis, verified without
    # numerical inversion or a numerical time derivative in the reference.
    rows=[]
    c=343.
    w=2*np.pi*250.
    for v in (0.,34.3):
        errors=[]
        for steps in (40,80,160):
            t=np.arange(4*steps+1)/steps/250.
            x=np.zeros((len(t),1,3))
            x[:,0,0]=v*t
            force=np.zeros_like(x)
            force[:,0,0]=np.sin(w*t)
            m=np.cos(w*t)[:,None]*.004
            to,p,q=surface_signal(t,x if v else x[0],force,[2.,0,0],c,mass_rate=m)
            J=1.-v/c
            tau=(to-2./c)/J
            R=2.-v*tau
            pref=1./(4*np.pi*J**2)
            exact=pref*(np.sin(w*tau)/R**2+w*np.cos(w*tau)/(c*R))
            exact_q=.004*pref*(-w*np.sin(w*tau)/R+v*np.cos(w*tau)/R**2)
            norm=lambda a,b:float(np.linalg.norm((a-b)[2:-2])/np.linalg.norm(b[2:-2]))
            errors.append([norm(p,exact),norm(q,exact_q)])
        if max(errors[-1])>.001 or np.min(np.array(errors[0])/np.array(errors[-1]))<10.:
            raise AssertionError(errors)
        rows.append(dict(velocity_m_s=v,steps_per_period=[40,80,160],
                         relative_L2_loading_thickness=errors))
    return rows


def blade_case(out):
    spec=json.loads(Path('cases/fan_heatsink.json').read_text())
    rpm=spec['rotor']['rpm']
    om=rpm*2*np.pi/60
    t=np.linspace(0,60/abs(rpm),481)
    x,n,area,m=blade_panels(spec,t,1.18)
    to,p,q=surface_signal(t,x,np.zeros_like(x),[.5,.8,.2],mass_rate=m)
    residual=float(np.max(abs(m.sum(axis=1)))/np.max(abs(m).sum(axis=1)))
    if np.any(p) or residual>1.e-12 or not np.isfinite(q).all():
        raise AssertionError('Blade thickness source not balanced')
    np.savez_compressed(out/'kinematics.npz',t=t,x=x,n=n,area=area,m=m,to=to,thickness=q)
    return dict(rpm=rpm,blades=spec['rotor']['blades'],panels=len(area),
                relative_volume_closure=residual,scope='motion only, no CFD blade forces')


def cap_case(out):
    k=PLIC('build/plic_002',2)
    proj=MovingMassProjection('build/moving_mass_002')
    grid,H=support(k,20,'sphere')
    rotor=SpinningWall(WallAngle(grid,90.),[.012,0,.012],[0,1,0],0.)
    flow=ClosedTwoPhase(grid,proj,Phases(1.18,1.18,1.85e-5,1.85e-5),
                        [0,0,0],rotor=rotor,max_vof_substeps=16)
    a=grid.active.astype(float)
    u=flow.zeros()
    dt=.000125
    t=dt*np.arange(1,161)
    omega=80.+40.*np.sin(2*np.pi*200*t)
    loads=[]
    for it,w in enumerate(omega):
        rotor.omega=w
        if flow.timestep(u,dt)<dt:
            raise ValueError('Reduce spin dt')
        a,u,p,log=flow.advance(a,u,dt,step=it)
        loads.append(cut_load(rotor,p))
    L=np.asarray(loads)
    obs=np.array([.5,.57,.25])
    to,pressure,thick=surface_signal(t,rotor.center,L-L.mean(axis=0),obs)
    if np.any(thick) or not np.isfinite(pressure).all() or np.std(pressure)==0:
        raise AssertionError('Invalid cut contribution')
    np.savez_compressed(out/'loads.npz',t=t,xyz=rotor.center,L=L,omega=omega,
                        observer=obs,to=to,loading=pressure)
    return dict(steps=len(t),dt_s=dt,panels=len(rotor.area),samples=len(to),
                scope='open cap pressure and wall shear, reference = volume mean, not fan SPL',
                contribution_std_Pa=float(np.std(pressure)))


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',type=Path,required=True)
    out=ap.parse_args().out
    out.mkdir(exist_ok=False,parents=True)
    data=dict(analytic=harmonic(),blades=blade_case(out))
    print(data,flush=True)
    data['cap']=cap_case(out)
    print(data['cap'],flush=True)
    atomic_json(out/'result.json',data)
