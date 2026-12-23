"""Temporal sensitivity on the same static aperture graph and initial VOF."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
from .two_phase import FLUID,ROOT,sha
from lica_thermal.gyroid_cut import GyroidCut
from lica_thermal.vof import PLIC,GeometricVOF
from lica_thermal.vof_flow import ClosedTwoPhase
from lica_thermal.moving_mass import MovingMassProjection
from lica_thermal.runner import atomic_json


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--geometry',type=Path,required=True)
    parser.add_argument('--pressure',type=Path,default=Path('build/moving_mass_002'))
    parser.add_argument('--build',type=Path,default=Path('build/plic_002'))
    arg=parser.parse_args()
    import psutil,os
    proc=psutil.Process()
    proc.cpu_affinity(proc.cpu_affinity()[-2:])
    if os.name=='nt':
        proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    started=time.monotonic()
    old=json.loads((arg.run/'result.json').read_text())
    if any(sha(ROOT/f)!=s for f,s in old['sources'].items()):
        raise RuntimeError('Changed numerical model')
    if (sha(arg.geometry/'geometry.npz')!=old['geometry_sha256']
            or sha(arg.pressure/'moving_mass.dll')!=old['pressure_binary']
            or vars(FLUID)!=old['fluid_SI']):
        raise RuntimeError('Different geometry, pressure library or fluid')
    out=arg.run/'half_dt'
    out.mkdir(exist_ok=False)
    g=GyroidCut.load(arg.geometry/'geometry.npz',
                     json.loads((arg.geometry/'geometry_audit.json').read_text()))
    k=PLIC(arg.build,2)
    if k.meta['library_sha256']!=old['plic_binary']:
        raise RuntimeError('Different PLIC')
    v=GeometricVOF.gyroid(k,g,1)
    base=old['exchange']
    flow=ClosedTwoPhase(v,MovingMassProjection(arg.pressure),FLUID,base['gravity_m_s2'])
    with np.load(arg.run/'state_00.npz') as initial:
        a=initial['alpha']
        u=[initial[f'u{i}'] for i in range(3)]
    v0=base['initial_liquid_m3']
    y=g.phase_centroids[1,...,1][v.active]
    right=slice(g.shape[0]//2,None)
    traj=json.loads((arg.run/'history.json').read_text())
    dtmax=base['dt_max_s']/2
    cfl=.14
    t=0.
    rows=[]; hist=[]
    for frame in range(1,11):
        with np.load(arg.run/f'state_{frame:02d}.npz') as data:
            end=float(data['t_s'])
            ref=data['alpha']
        while end-t>1.e-14:
            dt=flow.timestep(u,min(dtmax,end-t),courant=cfl)
            if dt<1.e-9 or len(hist)>2500:
                raise RuntimeError('Step guard')
            a,u,p,r=flow.advance(a,u,dt,step=len(hist))
            t+=dt
            e=abs(float((a*v.vol).sum())/v0-1.)
            if e>1.e-10 or r['courant']>cfl+1.e-12:
                raise AssertionError(r)
            hist.append(dict(t_s=t,dt_s=dt,liquid_relative=e,**r))
        np.savez_compressed(out/f'state_{frame:02d}.npz',alpha=a,pressure_Pa=p,
                            t_s=t,**{f'u{d}':f for d,f in enumerate(u)})
        volumes=[v.vol*f for f in (ref,a)]
        centers=[float((y*q[v.active]).sum()/v0) for q in volumes]
        transfer=[float(q[right].sum()*1.e9) for q in volumes]
        rows.append(dict(t_s=t,baseline_uL=transfer[0],half_dt_uL=transfer[1],
                         center_y_m=centers,alpha_L1=float((v.vol*abs(ref-a)).sum()/v0),
                         difference_uL=transfer[1]-transfer[0]))
    assert abs(t-base['end_s'])<1.e-12 and abs(transfer[0]*1.e-9-base['end_right_m3'])<1.e-19
    atomic_json(out/'history.json',hist)
    summary=dict(ceiling_s=dtmax,courant_target=cfl,steps=len(hist),comparison=rows,
                 transfer_difference_relative_to_baseline=transfer[1]/transfer[0]-1,
                 peak_m_s=[max(r['peak_velocity_m_s'] for r in run) for run in (traj,hist)],
                 max_liquid_relative=max(r['liquid_relative'] for r in hist),
                 max_continuity=max(r['continuity'] for r in hist),
                 code_sha256=sha(__file__),elapsed_s=time.monotonic()-started)
    atomic_json(out/'result.json',summary)
    print(rows[-1],summary['peak_m_s'],len(hist))


if __name__=='__main__':
    main()
