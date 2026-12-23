"""Replay a wetting interval with and without geometric substeps on two CPUs."""
import os,json,time,argparse
from pathlib import Path
import numpy as np
from .wetting import (WallAngle,ClosedTwoPhase,FLUID,SIGMA,support,PLIC,
                      MovingMassProjection,fit_cap,run,sha,ROOT,atomic_json)


def replay(k,pr,path,cap):
    g,H=support(k,32,'sphere')
    flow=ClosedTwoPhase(g,pr,FLUID,[0.,0.,0.],sigma=SIGMA,wetting=WallAngle(g,60),
                        max_vof_substeps=cap)
    with np.load(path/'frame_06.npz') as z:
        a=z['alpha']
        u=[z[f'u{i}'] for i in range(3)]
        t=float(z['t_s'])
    step=sum(r['t_s']<t+1e-12 for r in json.loads((path/'history.json').read_text()))
    initial=(a*g.vol).sum()
    history=[]
    start=time.monotonic()
    while .014-t>1.e-14:
        dt=flow.timestep(u,min(.0003,.014-t))
        a,u,p,r=flow.advance(a,u,dt,step=step+len(history))
        history.append(r)
        t+=dt
    sec=time.monotonic()-start
    return dict(cap=cap,seconds=sec,pressure_steps=len(history),
                plic_steps=sum(r.get('vof_substeps',1) for r in history),
                mass=max(r['mass_relative'] for r in history),
                volume=float(abs((a*g.vol).sum()/initial-1)),**fit_cap(g,a,'sphere')),a


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--ref',type=Path,default=Path('verification/vof_wetting_002'))
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    import psutil
    proc=psutil.Process()
    proc.cpu_affinity(proc.cpu_affinity()[-2:])
    if os.name=='nt':
        proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    os.environ['OMP_NUM_THREADS']='2'
    out=args.out
    out.mkdir(parents=True,exist_ok=False)
    k=PLIC('build/plic_002',2)
    pr=MovingMassProjection('build/moving_mass_002')
    ref=args.ref/'grid32'/'sphere_60'
    baseline,b=replay(k,pr,ref,1)
    new,y=replay(k,pr,ref,16)
    g,H=support(k,32,'sphere')
    l1=lambda x,y:float(np.sum(abs(x-y)*g.vol)/np.sum(x*g.vol))
    trial=dict(reference=baseline,subcycled=new,relative_L1=l1(b,y),
               replay_L1=l1(np.load(ref/'frame_07.npz')['alpha'],b),
               speedup=baseline['seconds']/new['seconds'])
    atomic_json(out/'replay.json',trial)
    print(trial,flush=True)
    if trial['relative_L1']>.01 or trial['replay_L1']>1.e-7:
        raise AssertionError(trial)
    results=[]
    for angle in (60,120):
        start=time.monotonic()
        work=out/f'sphere_{angle}'
        r=run(k,pr,32,'sphere',angle,work,max_vof_substeps=16)
        elapsed=time.monotonic()-start
        old=args.ref/'grid32'/work.name
        q=json.loads((old/'result.json').read_text())
        a=np.load(old/'frame_10.npz')['alpha']
        y=np.load(work/'frame_10.npz')['alpha']
        assert np.array_equal(np.load(old/'frame_00.npz')['alpha'],np.load(work/'frame_00.npz')['alpha'])
        row=dict(theta=angle,seconds=elapsed,old_steps=q['steps'],steps=r['steps'],
                 plic_steps=r['vof_substeps'],relative_L1=l1(a,y),maxima=r['maxima'],
                 delta_deg=r['frames'][-1]['apparent_deg']-q['frames'][-1]['apparent_deg'],
                 delta_center_mm=r['dy_mm']-q['dy_mm'])
        if row['relative_L1']>.05 or r['maxima']['courant']>.300000001:
            raise AssertionError(row)
        print(row,flush=True)
        results.append(row)
        atomic_json(out/'comparison.json',results)
    atomic_json(out/'result.json',dict(replay=trial,runs=results,cpus=proc.cpu_affinity(),
                sources={f:sha(ROOT/f) for f in ['lica_thermal/vof_flow.py','lica_thermal/vof.py',
                         'tools/vof_checks/wetting.py','tools/vof_checks/subcycling.py']}))


if __name__=='__main__':
    main()
