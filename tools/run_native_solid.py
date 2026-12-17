"""Run original LICA momentum + masked pressure + SST on shared solid geometry."""
from pathlib import Path
import argparse,json,os,sys,subprocess,time,hashlib,shutil
os.environ.update(OMP_NUM_THREADS='2',OMP_DYNAMIC='FALSE',OMP_STACKSIZE='32M',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import psutil
from build_native_solid import build_solid
from lica_thermal.model import build
from lica_thermal.shared_geometry import export_native
from lica_thermal.runner import atomic_json
from lica_thermal.cht import load,sha
from run_native_sst_entrance import archive_checkpoint


def execute(spec_path,source,compiler,out,stop_steps=None,resume=None,*,build_callback=build_solid,prepare_callback=None,density_kind='constant',parent_owner=None,result_scope=None):
    spec=load(spec_path);proc=psutil.Process();resources=spec.get('resources')
    if resources is None:
        cpus=proc.cpu_affinity()[:2];threads=2
    else:
        if set(resources)!={'cpu_affinity','threads'}:raise ValueError('Explicit CPU affinity and threads required')
        cpus=resources['cpu_affinity'];threads=resources['threads']
        if (not isinstance(threads,int) or isinstance(threads,bool) or not 1<=threads<=12
                or not isinstance(cpus,list) or len(cpus)!=threads or len(set(cpus))!=threads
                or any(not isinstance(c,int) or isinstance(c,bool) for c in cpus)
                or not set(cpus)<=set(proc.cpu_affinity())):
            raise ValueError('Invalid resource budget or affinity outside inherited allowance')
    proc.cpu_affinity(cpus)
    if os.name=='nt':proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    for name in ('active_run.json','active_entrance_verification.json','active_matched_bulk.json'):
        owner=load(ROOT/'runs'/name)
        if owner.get('active'):
            try:q=psutil.Process(owner['runner_pid'])
            except psutil.NoSuchProcess:continue
            if abs(q.create_time()-owner['runner_create_time'])<.001:
                if not (parent_owner is not None and owner==parent_owner and q.pid==proc.pid):raise RuntimeError('Another owned runner is active')
    if spec['schema_version']!=1 or spec['units']!='SI' or spec['model']!='SST-2003m':raise ValueError('SI schema 1 and existing SST required')
    if spec.get('density_coupling','constant')!=density_kind:raise ValueError('Density mode requires its explicit specialized runner')
    model=build(spec['thermal_model']);nx,ny,nz=model.shape;fluid=spec['fluid'];inlet=spec['inlet'];solve=spec['solve']
    if ny%2 or min(nx,ny,nz)<4:raise ValueError('Even Ny and at least four cells in each axis required')
    if not np.any(~model.fluid):raise ValueError('Use the existing all-fluid runner when no solids exist')
    for config,keys in [(fluid,['rho_kg_m3','nu_m2_s']),(inlet,['velocity_m_s','k_m2_s2','omega_1_s']),
                         (solve,['dt_s','max_steps','change_tolerance','stable_steps','wall_seconds'])]:
        if any(not np.isfinite(config[k]) or config[k]<=0 for k in keys):raise ValueError('Positive finite flow controls required')
    if solve['mode'] not in ('steady','transient'):raise ValueError('Invalid flow mode')
    owner=dict(active=True,run=str(out),runner_pid=proc.pid,runner_create_time=proc.create_time());active=ROOT/'runs/active_run.json'
    out.mkdir(parents=True,exist_ok=False);atomic_json(active,owner);started=time.monotonic();env=os.environ.copy();env['PATH']=str(Path(compiler).parent)+os.pathsep+env.get('PATH','')
    env['OMP_NUM_THREADS']=str(threads);env['OMP_DYNAMIC']='FALSE'
    try:
        atomic_json(out/'input.json',spec);atomic_json(out/'status.json',dict(state='building',active_solvers=0,cpu_limit=threads))
        atomic_json(out/'resources.json',dict(cpu_limit=threads,cpu_affinity=cpus,priority='below_normal',OMP_NUM_THREADS=threads))
        exe=build_callback(source,compiler,out/'build',env,model.shape)
        case=out/'case';case.mkdir();atomic_json(case/'thermal_model.json',model.spec)
        distance=export_native(model,case/'native_geometry.dat',method=spec.get('wall_distance_method','brute_force'))
        with (case/'grid.dat').open('w') as f:
            f.write(f'{nx+1} {ny+1} {nz+1}\n');f.write(' '.join(f'{(e[-1]-e[0])/.02:.17g}' for e in model.edges)+'\n')
            for edge in model.edges:f.write(' '.join(f'{v/.02:.17g}' for v in edge)+'\n')
        np.savetxt(case/'inlet.dat',np.full(ny,inlet['velocity_m_s']),fmt='%.17g')
        turbulence=np.tile([inlet['k_m2_s2'],inlet['omega_1_s']],(ny,1))
        np.savetxt(case/'turbulence_inlet.dat',turbulence,fmt='%.17g');np.savetxt(case/'outlet_turbulence.dat',turbulence,fmt='%.17g')
        (case/'run_control.in').write_text(f"{solve['mode']}\n{solve['change_tolerance']:.17g} {solve['stable_steps']} {solve['minimum_steps']}\n",encoding='utf-8')
        scales=[inlet['velocity_m_s'],inlet['k_m2_s2'],inlet['omega_1_s'],fluid['rho_kg_m3']*inlet['velocity_m_s']**2]
        (case/'convergence_scales.in').write_text(' '.join(f'{v:.17g}' for v in scales)+'\n',encoding='utf-8')
        inputs=['grid.dat','native_geometry.dat','thermal_model.json','inlet.dat','turbulence_inlet.dat','outlet_turbulence.dat','run_control.in','convergence_scales.in']
        if prepare_callback is not None:inputs+=prepare_callback(case,spec,model)
        config=dict(spec,geometry=dict(type='whole_cell_solid'),shape=list(model.shape),checkpoint_build_layout=[nx+1,ny+1,nz+1],dt_s=solve['dt_s'],
            input_sha256={n:sha(case/n) for n in inputs},compiled_source_sha256=load(out/'build/provenance.json')['compiled_source_sha256'])
        atomic_json(case/'case.json',config);signature=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
        max_steps=solve['max_steps'] if stop_steps is None else stop_steps
        if resume is not None:shutil.copy2(resume,case/'open_sst_checkpoint.bin')
        initial_scale=inlet['velocity_m_s']**2/(model.edges[1][-1]-model.edges[1][0])
        (case/'benchmark.in').write_text(f"{solve['dt_s']:.17g} {max_steps} {fluid['nu_m2_s']:.17g} {fluid['rho_kg_m3']:.17g} 1 1 1 0 {initial_scale:.17g}\n{signature}\n",encoding='utf-8')
        atomic_json(out/'command.json',dict(executable=str(exe),cwd=str(case),cpu_limit=threads,priority='below_normal',stop_after_absolute_step=stop_steps,resume=str(resume) if resume else None))
        atomic_json(out/'status.json',dict(state='running',active_solvers=1,cpu_limit=threads))
        with (case/'solver.log').open('w') as log,subprocess.Popen([str(exe)],cwd=case,env=env,stdout=log,stderr=subprocess.STDOUT) as child:
            atomic_json(active,dict(owner,solver_pid=child.pid));deadline=time.monotonic()+solve['wall_seconds']
            while True:
                try:code=child.wait(timeout=min(30,max(.1,deadline-time.monotonic())));break
                except subprocess.TimeoutExpired:
                    archive_checkpoint(case)
                    if time.monotonic()>deadline:
                        (case/'STOP_AFTER_STEP').write_text('Watchdog: checkpoint, not convergence.\n',encoding='utf-8')
                        try:child.wait(timeout=30)
                        except subprocess.TimeoutExpired:child.kill();child.wait()
                        raise RuntimeError('Native solid watchdog expired; saved fields are not steady')
            if code:raise RuntimeError(f'Native solid solver exited {code}; inspect solver.log')
        archive_checkpoint(case)
        data=np.loadtxt(case/'open_sst_fields.csv',delimiter=',',skiprows=1);c=(case/'completion.dat').read_text().split()
        if data.shape!=(model.n,11) or not np.isfinite(data).all():raise RuntimeError('Invalid native solid fields')
        kmin=float(data[model.fluid,8].min());wmin=float(data[model.fluid,9].min());solid_nut=float(abs(data[~model.fluid,10]).max(initial=0))
        integrity=bool(float(c[3])<1e-7 and float(c[4])<1e-8 and float(c[5])<1e-8 and kmin>0 and wmin>0 and solid_nut==0)
        converged=c[0]=='T';intentional_stop=stop_steps is not None and not converged
        finished=converged if solve['mode']=='steady' else int(c[1])==solve['max_steps']
        result=dict(state='checkpointed_stop' if intentional_stop else 'complete' if finished and integrity else 'step_limit_reached',
            execution_integrity_passed=integrity,requested_run_complete=bool(finished),steady_converged=converged,steps=int(c[1]),max_step_change=float(c[2]),
            max_divergence_1_s=float(c[3]),relative_flux_defect=float(c[4]),scalar_flux_defect=float(c[5]),minimum_fluid_k=kmin,minimum_fluid_omega=wmin,
            solid_eddy_viscosity_max=solid_nut,fluid_cells=int(model.fluid.sum()),solid_cells=int((~model.fluid).sum()),
            wall_distance_fluid_min_m=float(distance[model.fluid].min()),active_solvers=0,elapsed_s=time.monotonic()-started,
            original_lica_momentum_used=True,shared_geometry_mask_used=True,thermal_solve_executed=False,
            scope='Original LICA 3D momentum/stress with isolated stencil/ADI wall hooks, native masked pressure and masked SST transport. Stationary whole-cell geometry, constant density; no cut-cell IBM or accuracy claim.')
        if result_scope is not None:result['scope']=result_scope
        atomic_json(case/'result.json',result);atomic_json(out/'result.json',result);atomic_json(out/'status.json',result);print(json.dumps(result,indent=2),flush=True)
        if not integrity:raise RuntimeError('Native solid execution integrity failed')
        return result
    except BaseException as exc:
        atomic_json(out/'status.json',dict(state='failed',active_solvers=0,error=str(exc)));raise
    finally:atomic_json(active,parent_owner if parent_owner is not None else dict(owner,active=False,solver_pid=None))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--case',type=Path,required=True);p.add_argument('--source',type=Path,required=True)
    p.add_argument('--compiler',required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--stop-after-steps',type=int);p.add_argument('--resume',type=Path)
    a=p.parse_args();r=execute(a.case.resolve(),a.source.resolve(),a.compiler,a.output.resolve(),a.stop_after_steps,a.resume)
    if not r['requested_run_complete'] and a.stop_after_steps is None:raise SystemExit(2)


if __name__=='__main__':main()
