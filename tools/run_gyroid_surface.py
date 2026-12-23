"""Execute actual-surface Gyroid native flow and shared embedded CHT."""
from pathlib import Path
import os,sys,json,time,argparse,shutil,gc
os.environ.update(OMP_NUM_THREADS='8',OMP_DYNAMIC='FALSE',OMP_STACKSIZE='32M',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,psutil
from lica_thermal.gyroid_cut import GyroidCut
from lica_thermal.gyroid_ibm import StreamGeometry,SurfaceProjection
from lica_thermal.gyroid_native import NativeGyroid
from lica_thermal.gyroid_cut_cht import solve
from lica_thermal.gyroid_exchanger import WATER,MU
from lica_thermal.runner import atomic_json
from lica_thermal.cht import sha
from build_gyroid_native import build
os.environ.update(OMP_NUM_THREADS='8',OMP_DYNAMIC='FALSE',OMP_STACKSIZE='32M',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--n',type=int,default=12);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--build',type=Path);p.add_argument('--steps',type=int,default=3000);p.add_argument('--dt',type=float,default=.0005)
    p.add_argument('--smoke',action='store_true');p.add_argument('--mass-flow',type=float,default=.0005)
    p.add_argument('--core-periods',type=int,default=2);p.add_argument('--resume',action='store_true')
    p.add_argument('--reuse-flow-run',type=Path)
    p.add_argument('--thermal-solver',choices=['direct','ilu_lgmres'],default='direct')
    p.add_argument('--pressure-solver',choices=['direct','amg_cg'],default='direct')
    p.add_argument('--harmonic',type=float,default=0.);p.add_argument('--width-mod',type=float,default=0.);p.add_argument('--axial-ratio',type=float,default=1.)
    p.add_argument('--transverse-ratio',type=float,default=1.);p.add_argument('--grade',type=float,default=0.)
    p.add_argument('--vof-build',type=Path,help='Enable a passive front in the projected moving fluid')
    p.add_argument('--vof-pulse-s',type=float,default=.05)
    p.add_argument('--method',choices=['march','steady_krylov'],default='march');a=p.parse_args()
    # Resource inputs are environment variables so a scheduler can bound each
    # independent case without changing its physics or command-line recipe.
    threads=int(os.environ.get('GYROID_THREADS','8'))
    if threads<1 or threads>(12 if os.name=='nt' else 16):raise ValueError('Unsupported CPU allocation')
    proc=psutil.Process();allowed=proc.cpu_affinity()
    from lica_thermal.resources import select_cpu_affinity
    affinity=select_cpu_affinity(allowed,threads,os.environ.get('GYROID_CPU_IDS'),os.name=='nt')
    proc.cpu_affinity(affinity);proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if os.name=='nt' else 5)
    os.environ['OMP_NUM_THREADS']=str(threads)
    if psutil.virtual_memory().available<16*2**30:raise RuntimeError('Insufficient free RAM for this launch')
    for path in (ROOT/'runs').glob('active*.json'):
        owner=json.loads(path.read_text())
        if owner.get('active'):
            try:q=psutil.Process(owner['runner_pid'])
            except psutil.NoSuchProcess:continue
            if abs(q.create_time()-owner['runner_create_time'])<.001:raise RuntimeError('Another project calculation owns '+str(path))
    out=a.output.resolve()
    config=dict(n=a.n,core_periods=a.core_periods,mass_flow=a.mass_flow,dt=a.dt,method=a.method,steps=a.steps,smoke=a.smoke,thermal_solver=a.thermal_solver,pressure_solver=a.pressure_solver,harmonic=a.harmonic,width_mod=a.width_mod,axial_ratio=a.axial_ratio,transverse_ratio=a.transverse_ratio,grade=a.grade)
    front_kernel=None
    if a.vof_build:
        if a.method!='march' or a.resume or a.reuse_flow_run:
            raise ValueError('VOF requires physical marching from a fresh run')
        from lica_thermal.vof import PLIC
        from lica_thermal.gyroid_vof import GyroidFront
        front_kernel=PLIC(a.vof_build,min(threads,4))
        config.update(vof_pulse_s=a.vof_pulse_s,vof_kernel=front_kernel.meta)
    reuse=a.reuse_flow_run.resolve() if a.reuse_flow_run else None
    if reuse:
        if a.resume or a.method!='steady_krylov':raise ValueError('Flow reuse requires a new steady case')
        old_config=json.loads((reuse/'case_config.json').read_text())
        for key in ('n','core_periods','mass_flow','dt','method','harmonic','width_mod','axial_ratio','transverse_ratio','grade'):
            default=1. if key in ('axial_ratio','transverse_ratio') else 0.
            if old_config.get(key,default)!=config[key]:raise ValueError('Reused flow case differs: '+key)
        old_frozen=json.loads((reuse/'frozen_sources.json').read_text())
        for name,h in old_frozen.items():
            if sha(reuse/'source_snapshot'/name)!=h:raise ValueError('Reused archived source changed')
        for name in ('lica_thermal/gyroid_cut.py','lica_thermal/gyroid_native.py','lica_thermal/gyroid_exchanger.py','lica_thermal/gyroid_steady.py','src/gyroid_native_api.f90'):
            if sha(ROOT/name)!=old_frozen[name]:raise ValueError('Reused geometry/momentum physics changed: '+name)
        config['reuse_flow_run']=str(reuse)
    if a.resume:
        if not out.is_dir() or json.loads((out/'case_config.json').read_text())!=config:raise ValueError('Resume case identity differs')
        if a.method!='steady_krylov':raise ValueError('Only guarded steady restart is supported')
        if (out/'result.json').exists() and json.loads((out/'result.json').read_text()).get('passed'):raise ValueError('Already complete; do not rerun')
    else:
        out.mkdir(parents=True,exist_ok=False);atomic_json(out/'case_config.json',config)
    owner=dict(active=True,role='surface_gyroid_IBM_CHT',runner_pid=proc.pid,runner_create_time=proc.create_time(),run=str(out),cpu_affinity=affinity,cpu_limit=threads)
    active=ROOT/'runs/active_run.json';start=time.monotonic();native=None
    sources=['tools/run_gyroid_surface.py','tools/build_gyroid_native.py','src/gyroid_native_api.f90',
             'lica_thermal/gyroid_cut.py','lica_thermal/gyroid_ibm.py','lica_thermal/gyroid_native.py','lica_thermal/gyroid_cut_cht.py','lica_thermal/gyroid_exchanger.py','lica_thermal/gyroid_steady.py','lica_thermal/thermal_linear.py','lica_thermal/pressure_linear.py']
    if front_kernel:sources+=['lica_thermal/vof.py','lica_thermal/gyroid_vof.py','src/plic3d.f90']
    frozen={n:sha(ROOT/n) for n in sources}
    if a.resume:
        if frozen!=json.loads((out/'frozen_sources.json').read_text()):raise ValueError('Restart numerical source identity differs')
    else:
        atomic_json(out/'frozen_sources.json',frozen)
        for name in sources:
            dst=out/'source_snapshot'/name;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/name,dst)
    atomic_json(active,owner)
    atomic_json(out/'resources.json',dict(owner,available_GiB=psutil.virtual_memory().available/2**30))
    def status(state,**kw):atomic_json(out/'status.json',dict(state=state,active_solvers=1,elapsed_s=time.monotonic()-start,**kw))
    try:
        status('building_shared_cut_geometry');g=GyroidCut(a.n,a.core_periods,a.harmonic,a.width_mod,a.axial_ratio,a.transverse_ratio,a.grade).build()
        if a.resume:
            old=np.load(out/'geometry.npz')
            if not np.array_equal(g.volume,old['volume']) or not np.array_equal(g.node_field,old['node_field']):raise ValueError('Restart geometry differs')
        else:g.save(out/'geometry.npz');atomic_json(out/'geometry_audit.json',g.audit)
        folder=Path(json.loads((out/'build_identity.json').read_text())['path']) if a.resume else (a.build.resolve() if a.build else build(out/'native_build',g.shape,os.environ.get('GYROID_LICA_SOURCE'),os.environ.get('GYROID_COMPILER')))
        metadata=json.loads((folder/'provenance.json').read_text())
        library=metadata.get('library_file','gyroid_native.dll')
        if not metadata.get('thread_local_scratch'):raise ValueError('Unsafe old OpenMP scratch build is not supported')
        if metadata['shape']!=list(g.shape) or sha(folder/library)!=metadata['dll_sha256']:raise ValueError('Build identity or shape differs')
        for n,v in metadata['compiled_sources'].items():
            if sha(folder/(n+'.f90'))!=v:raise ValueError('Archived native source changed')
        atomic_json(out/'build_identity.json',dict(path=str(folder),provenance=metadata))
        case=out/'case';case.mkdir(exist_ok=a.resume)
        with (case/'grid.dat').open('w') as f:
            f.write(' '.join(str(n+1) for n in g.shape)+'\n');f.write(' '.join(str(e[-1]/.02) for e in g.edges)+'\n')
            for e in g.edges:f.write(' '.join(f'{v/.02:.17g}' for v in e)+'\n')
        native=NativeGyroid(folder,case,MU/WATER['rho_kg_m3']);flows=[];flow_reports=[]
        for phase,name in [(1,'hot'),(2,'cold')]:
            if reuse and (reuse/(name+'_complete.json')).exists():
                complete=json.loads((reuse/(name+'_complete.json')).read_text());report=complete['report'];path=reuse/(name+'_checkpoint.npz')
                if sha(path)!=complete['checkpoint_sha256']:raise ValueError('Reused checkpoint hash mismatch')
                if not report['steady_converged'] or report['flow_fraction']!=1 or report['nonlinear_residual']>1e-7:raise ValueError('Reused flow not converged')
                if max(report['relative_local_mass_defect'],report['relative_prescribed_flow_defect'])>1e-8:raise ValueError('Reused flow mass check failed')
                with np.load(reuse/'geometry.npz') as saved_geometry:
                    if not np.array_equal(g.volume,saved_geometry['volume']) or not np.array_equal(g.node_field,saved_geometry['node_field']):raise ValueError('Reused geometry differs')
                with np.load(path) as saved:flows.append([saved['volume_flux_'+str(d)].copy() for d in range(3)])
                flow_reports.append(report)
                for suffix in ('_checkpoint.npz','_complete.json','_history.json'):shutil.copy2(reuse/(name+suffix),out/(name+suffix))
                atomic_json(out/(name+'_reuse.json'),dict(source=str(reuse),checkpoint_sha256=complete['checkpoint_sha256'],
                    scope='Hash-checked converged flow reused; identical geometry and native momentum physics; pressure backend may differ for unsolved stream'))
                continue
            if a.resume and (out/(name+'_complete.json')).exists():
                receipt=json.loads((out/(name+'_complete.json')).read_text());path=out/(name+'_checkpoint.npz')
                if sha(path)!=receipt['checkpoint_sha256'] or receipt['report']['nonlinear_residual']>1e-7:raise ValueError('Completed flow checkpoint differs')
                saved=np.load(path);flows.append([saved['volume_flux_'+str(d)] for d in range(3)]);flow_reports.append(receipt['report']);continue
            status('assembling_'+name+'_surface_constraints');stream=StreamGeometry(g,phase);project=SurfaceProjection(stream,WATER['rho_kg_m3'],a.mass_flow,a.pressure_solver)
            atomic_json(out/(name+'_operator.json'),project.audit);native.call('reset')
            velocity,flux,pressure,audit=project.project([np.zeros_like(q) for q in stream.areas],a.dt)
            converged=False;quiet=0;history=[];physical_time=0.
            front=GyroidFront(g,phase,front_kernel,a.vof_pulse_s) if front_kernel else None
            if a.method=='steady_krylov':
                from lica_thermal.gyroid_steady import solve as steady_solve
                def notify(record):
                    if any(sha(ROOT/n)!=v for n,v in frozen.items()):raise RuntimeError('Running source changed')
                    status('solving_'+name+'_steady',**record)
                    print(json.dumps(dict(stream=name,**record)),flush=True)
                velocity,flux,pressure,history,audit=steady_solve(native,project,velocity,a.dt,notify,min(a.steps,100),
                    checkpoint_path=out/(name+'_newton.npz'),resume=a.resume,stop_requested=lambda:(out/'STOP_AFTER_STEP').exists())
                step=len(history);converged=True;history[-1].update(audit)
            for step in range(1,1 if a.method=='steady_krylov' else a.steps+1):
                if any(sha(ROOT/n)!=v for n,v in frozen.items()):raise RuntimeError('Running source changed')
                old=project.pack(velocity)[project.free].copy()
                for stage in (1,2,3):
                    provisional,stage_dt=native.call('stage',a.dt,stage,velocity)
                    velocity,flux,pressure,audit=project.project(provisional,stage_dt)
                physical_time+=a.dt
                if front:front.advance(flux,a.dt)
                free=project.pack(velocity)[project.free];change=float(np.max(abs(free-old))/project.inlet_speed)
                speed=float(np.max(abs(free)))
                if not np.isfinite(speed) or speed>100*project.inlet_speed:raise RuntimeError('Native velocity diverged')
                quiet=quiet+1 if change<1e-6 and step>=50 else 0
                history.append(dict(step=step,time_s=physical_time,relative_velocity_change=change,max_free_velocity_m_s=speed,**audit))
                if step%10==0 or step==1:
                    status('solving_'+name,**history[-1]);print(json.dumps(dict(stream=name,**history[-1])),flush=True)
                if step%50==0 or step==a.steps or quiet>=20:
                    atomic_json(out/(name+'_history.json'),history)
                    np.savez_compressed(out/(name+'_checkpoint.npz'),step=step,time_s=physical_time,pressure_Pa=pressure,pressure_defined=project.pressure_defined,
                        **{'velocity_'+str(d):v for d,v in enumerate(velocity)},**{'volume_flux_'+str(d):v for d,v in enumerate(flux)})
                if front and (step%50==0 or step==a.steps):front.snapshot(out,name,step)
                if quiet>=20 and (not front or step==a.steps):converged=True;break
                if (out/'STOP_AFTER_STEP').exists():raise RuntimeError('Checkpoint stop requested; convergence not accepted')
            atomic_json(out/(name+'_history.json'),history)
            np.savez_compressed(out/(name+'_checkpoint.npz'),step=step,time_s=physical_time,pressure_Pa=pressure,pressure_defined=project.pressure_defined,
                **{'velocity_'+str(d):v for d,v in enumerate(velocity)},**{'volume_flux_'+str(d):v for d,v in enumerate(flux)})
            flows.append(flux);flow_reports.append(dict(name=name,steps=step,steady_converged=converged,**history[-1]))
            if converged:atomic_json(out/(name+'_complete.json'),dict(checkpoint_sha256=sha(out/(name+'_checkpoint.npz')),report=flow_reports[-1]))
            if not converged and not a.smoke:raise RuntimeError(name+' did not converge within the configured step budget')
            # Keep converged fluxes only. In particular, never construct the
            # next stream while the previous pressure factors are still live.
            del project,stream,velocity,pressure
            gc.collect()
        status('solving_joint_embedded_temperature')
        def thermal_notify(record):
            status('solving_joint_embedded_temperature',**record);print(json.dumps(dict(stream='thermal',**record)),flush=True)
        temperature,result=solve(g,*flows,solver=a.thermal_solver,callback=thermal_notify)
        np.savez_compressed(out/'temperature.npz',temperature_K=temperature,temperature_defined=np.isfinite(temperature))
        result.update(state='smoke_only_not_steady' if a.smoke else 'complete',passed=all(q['steady_converged'] for q in flow_reports),
            flows=flow_reports,geometry=g.audit,elapsed_s=time.monotonic()-start,active_solvers=0,cpu_affinity=affinity,
            turbulence='Laminar first actual-surface commissioning; SST/EARSM remain available only in the older branches',
            limitations='First-order ghost interpolation/face-centroid quadrature and phase-volume thermal layer closure; no mesh-independent accuracy claim')
        if front_kernel:
            result['vof_passages']={key:{k:v for k,v in json.loads((out/(key+'_vof.json')).read_text()).items() if k!='history'} for key in ('hot','cold')}
        atomic_json(out/'result.json',result);atomic_json(out/'status.json',result);print(json.dumps(result,indent=2),flush=True)
    except BaseException as exc:
        state='checkpoint_stopped' if str(exc)=='Checkpoint stop requested' else 'failed'
        atomic_json(out/'status.json',dict(state=state,active_solvers=0,error=str(exc)[:1500],elapsed_s=time.monotonic()-start));raise
    finally:
        if native:native.call('close')
        atomic_json(active,dict(owner,active=False))
        atomic_json(out/'resources.json',dict(owner,active=False,allocation_scope='Completed allocation, not a live owner'))


if __name__=='__main__':main()
