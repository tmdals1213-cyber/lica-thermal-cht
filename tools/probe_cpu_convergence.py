"""Bounded diagnostic on a FAILED frozen component checkpoint, without mutation."""
from pathlib import Path
import argparse,json,os,sys,time,hashlib,shutil
os.environ.update(OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='16',OMP_DYNAMIC='FALSE',OMP_STACKSIZE='32M')


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--source-case',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True);ap.add_argument('--rdiff',type=float,required=True)
    ap.add_argument('--maxiter',type=int,default=12);ap.add_argument('--method',choices=['newton','anderson'],default='newton')
    ap.add_argument('--inner-m',type=int,default=80);ap.add_argument('--map-dt',type=float);a=ap.parse_args()
    source=a.source_case.resolve();run=source/'runs/result';out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
    sys.path.insert(0,str(source))
    import numpy as np,psutil
    from scipy.optimize import newton_krylov,anderson
    try:from scipy.optimize import NoConvergence
    except ImportError:from scipy.optimize.nonlin import NoConvergence
    from lica_thermal.component_geometry import ComponentCut
    from lica_thermal.gyroid_ibm import StreamGeometry,SurfaceProjection
    from lica_thermal.gyroid_native import NativeGyroid
    from lica_thermal.gyroid_exchanger import WATER,MU
    def write(name,value):
        tmp=out/(name+'.tmp');tmp.write_text(json.dumps(value,indent=2));tmp.replace(out/name)
    proc=psutil.Process();proc.cpu_affinity(proc.cpu_affinity()[:16]);proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if os.name=='nt' else 5)
    terminal=json.loads((source/'terminal.json').read_text())
    if terminal.get('state')!='failed':raise ValueError('Only failed checkpoints may be diagnosed')
    frozen=json.loads((run/'frozen_sources.json').read_text())
    for name,sha in frozen.items():
        if hashlib.sha256((source/name).read_bytes()).hexdigest()!=sha:raise ValueError('Frozen source changed')
    config=json.loads((run/'case_config.json').read_text());start=time.monotonic();history=[]
    if config['component']!='cold_plate':raise ValueError('Cold plate diagnosis only')
    checkpoint=run/'water_newton.npz'
    checkpoint_sha=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    with np.load(checkpoint,allow_pickle=False) as z:
        x=z['x'].copy();stage=int(z['next_stage']);identity=json.loads(str(z['identity']))
    fraction=(.01,.05,.15,.4,1.)[stage]
    write('status.json',dict(state='building_diagnostic_operator',active_solvers=1))
    g=ComponentCut('cold_plate',config['h_mm'],config['pitch_mm']).build()
    project=SurfaceProjection(StreamGeometry(g,1),WATER['rho_kg_m3'],config['mass_flow_kg_s'],'direct')
    if project.audit['factor_nnz']==0:raise ValueError('Pressure LU failed')
    if project.audit['ghost_topology_sha256']!=identity['topology'] or len(x)!=identity['free_dofs']:raise ValueError('Checkpoint topology differs')
    project.mass_flow*=fraction;project.inlet_speed*=fraction;project.target[-1]=project.mass_flow/project.rho
    scale=project.inlet_speed;dt=a.map_dt or identity['dt'];case=out/'case';case.mkdir();shutil.copy2(run/'case/grid.dat',case/'grid.dat')
    native=NativeGyroid(run/'native_build',case,MU/WATER['rho_kg_m3']);last=None;evaluations=0
    def residual(v):
        nonlocal evaluations,last
        native.call('reset');faces=project.unpack(project.E@(v*scale)+project.constant)
        for st in (1,2,3):
            provisional,stage_dt=native.call('stage',dt,st,faces)
            faces,flux,pressure,audit=project.project(provisional,stage_dt)
        value=project.pack(faces)[project.free]/scale-v
        evaluations+=1;last=(faces,flux,pressure,audit)
        if not np.isfinite(value).all():raise ValueError('Nonfinite residual')
        return value
    try:
        f=residual(x);repeat=residual(x);determinism=float(np.max(abs(f-repeat)))
        if determinism>1e-12:raise ValueError('Nondeterministic native residual: '+str(determinism))
        direction=f/np.linalg.norm(f);derivatives=[]
        for eps in (1e-3,1e-5,1e-7):
            step=eps*max(1.,np.linalg.norm(x))
            one=(residual(x+step*direction)-f)/step
            two=(residual(x+step*direction)-residual(x-step*direction))/(2*step)
            derivatives.append(dict(relative_step=eps,step=step,one_sided_vs_central=float(np.linalg.norm(one-two)/max(np.linalg.norm(two),1e-30))))
        initial=float(np.max(abs(f)))
        write('diagnostic.json',dict(initial_residual=initial,repeat_difference=determinism,derivatives=derivatives,
            rdiff=a.rdiff,flow_fraction=fraction,checkpoint_sha256=checkpoint_sha,operator=project.audit))
        def notify(v,f):
            item=dict(state='diagnostic_newton',active_solvers=1,iteration=len(history)+1,
                      nonlinear_residual=float(np.max(abs(f))),flow_fraction=fraction,
                      native_residual_evaluations=evaluations,elapsed_s=time.monotonic()-start)
            history.append(item);write('status.json',item);print(json.dumps(item),flush=True)
        success=False
        try:
            if a.method=='anderson':
                answer=anderson(residual,x,alpha=1.,M=30,w0=.01,maxiter=a.maxiter,f_tol=1e-7,line_search='armijo',callback=notify)
            else:
                answer=newton_krylov(residual,x,method='lgmres',rdiff=a.rdiff,inner_maxiter=a.inner_m,
                    inner_inner_m=a.inner_m,outer_k=10,maxiter=a.maxiter,f_tol=1e-7,line_search='armijo',callback=notify)
            success=True
        except NoConvergence as exc:answer=exc.args[0]
        map_residual=float(np.max(abs(residual(answer))))
        dt=identity['dt']
        final=residual(answer);finalnorm=float(np.max(abs(final)));faces,flux,pressure,audit=last
        np.savez_compressed(out/'diagnostic_checkpoint.npz',x=answer,identity=json.dumps(identity),stage=stage,
                            checkpoint_sha256=checkpoint_sha)
        write('result.json',dict(passed=success and finalnorm<=1e-7,state='diagnostic_complete',
            initial_residual=initial,final_residual=finalnorm,rdiff=a.rdiff,flow_fraction=fraction,
            method=a.method,inner_m=a.inner_m,map_dt=a.map_dt,map_residual=map_residual,
            repeat_difference=determinism,derivatives=derivatives,history=history,final_audit=audit,
            checkpoint_sha256=checkpoint_sha,elapsed_s=time.monotonic()-start,
            scope='Same frozen geometry/native momentum/projection and convergence threshold; diagnostic at saved continuation flow, not complete thermal CFD'))
        write('status.json',dict(state='diagnostic_complete',active_solvers=0,nonlinear_residual=finalnorm,passed=success))
    finally:native.call('close')


if __name__=='__main__':main()
