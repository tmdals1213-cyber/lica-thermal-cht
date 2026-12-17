"""Run a minimal SST-to-CHT integration using the existing native thermal kernel."""
from pathlib import Path
import argparse,json,math,os,sys,time
os.environ.update(OMP_NUM_THREADS='2',OMP_DYNAMIC='FALSE',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import psutil
from scipy.sparse.linalg import spsolve
from lica_thermal.cht import prepare,interface_report,load,sha
from lica_thermal.runner import engine,atomic_json


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--case',type=Path,required=True);p.add_argument('--flow-run',type=Path)
    p.add_argument('--source',type=Path);p.add_argument('--compiler');p.add_argument('--output',type=Path,required=True)
    p.add_argument('--resume',type=Path,help='Resume a matching thermal checkpoint with identical flow and case')
    p.add_argument('--stop-after-steps',type=int,help='Save an intentional checkpoint after this many additional steps')
    a=p.parse_args();proc=psutil.Process();proc.cpu_affinity(proc.cpu_affinity()[:2])
    if os.name=='nt':proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    for n in ('active_run.json','active_matched_bulk.json','active_entrance_verification.json'):
        owner=load(ROOT/'runs'/n)
        if owner.get('active'):
            try:q=psutil.Process(owner['runner_pid'])
            except psutil.NoSuchProcess:continue
            if abs(q.create_time()-owner['runner_create_time'])<.001:raise RuntimeError('An owned solver is already active')
    spec=load(a.case);out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
    if spec['schema_version']!=1 or spec['units']!='SI':raise ValueError('Explicit SI schema 1 required')
    for key in ('dt_s','end_s','temperature_rate_tolerance_K_s','energy_balance_relative_tolerance','minimum_time_s','wall_seconds'):
        if not math.isfinite(float(spec['solve'][key])) or spec['solve'][key]<=0:raise ValueError(f'Invalid positive control: {key}')
    for key in ('max_steps','write_every'):
        if int(spec['solve'][key])!=spec['solve'][key] or spec['solve'][key]<1:raise ValueError(f'Invalid integer control: {key}')
    if a.stop_after_steps is not None and a.stop_after_steps<1:p.error('--stop-after-steps must be positive')
    flow=a.flow_run
    if flow is None:
        if a.source is None or a.compiler is None:p.error('Supply --flow-run or --source and --compiler')
        from run_native_flow import execute
        flow=out/'flow';result=execute((a.case.parent/spec['flow_case']).resolve(),a.source.resolve(),a.compiler,flow)
        if not result['steady_converged']:raise RuntimeError('Native flow did not converge')
    owner=dict(active=True,run=str(out),runner_pid=proc.pid,runner_create_time=proc.create_time(),solver_pid=proc.pid,solver_kind='Python assembly + native Fortran thermal kernel')
    active=ROOT/'runs/active_run.json';atomic_json(active,owner)
    try:
        problem=prepare(flow,spec);m=problem.model;cfg=spec['solve'];backend=engine()
        build=load(ROOT/'build/build.json')
        if build['source_sha256']!=sha(ROOT/'src/thermal_core.f90'):raise ValueError('Thermal library source is stale')
        atomic_json(out/'case.json',spec);atomic_json(out/'thermal_model.json',m.spec)
        atomic_json(out/'command.json',dict(argv=sys.argv,working_directory=str(Path.cwd()),cpu_limit=2,priority='below_normal'))
        atomic_json(out/'flow_provenance.json',problem.flow_record);atomic_json(out/'preflight.json',problem.audit)
        atomic_json(out/'code_provenance.json',{n:sha(ROOT/n) for n in ['lica_thermal/cht.py','lica_thermal/model.py','lica_thermal/native.py','src/thermal_core.f90','tools/run_native_cht.py']})
        matrix=problem.conduction-problem.transport;rhs=m.source+problem.advective_source
        reference=spsolve(matrix,rhs) # Same discretization, different linear solution method.
        if not np.isfinite(reference).all() or reference.min()<=0:raise RuntimeError('Invalid direct steady comparison')
        temp=m.initial.copy();clock=0.;step=0
        if a.resume:
            with np.load(a.resume,allow_pickle=False) as checkpoint:
                if (str(checkpoint['flow_sha256'])!=problem.flow_record['checkpoint_sha256'] or str(checkpoint['case_sha256'])!=sha(out/'case.json')):
                    raise ValueError('Thermal restart case or flow differs')
                temp=checkpoint['temperature_K'].copy();clock=float(checkpoint['time_s']);step=int(checkpoint['step'])
                if temp.shape!=(m.n,) or not np.isfinite(temp).all() or temp.min()<=0 or not 0<=clock<cfg['end_s']:
                    raise ValueError('Invalid thermal checkpoint state')
        start_time=clock;start_step=step;initial=temp.copy();net_energy=0.;history=[];started=time.monotonic();steady=False;stopped=False
        snapshots=[temp.copy()];times=[clock];max_energy_defect=0.
        while clock<cfg['end_s']-1e-12:
            if step>=cfg['max_steps'] or time.monotonic()-started>cfg['wall_seconds']:raise RuntimeError('CHT execution budget reached')
            dt=min(cfg['dt_s'],.8*problem.cfl_s,cfg['end_s']-clock)
            adv=problem.transport@temp+problem.advective_source
            old=temp.copy();temp,linear=backend.step(m,temp,m.source+adv,dt)
            net=float(np.sum(m.source+adv-m.bcdiag*temp));change=float(m.capacity@(temp-old))
            defect=change-dt*net;max_energy_defect=max(max_energy_defect,abs(defect));net_energy+=dt*net;clock+=dt;step+=1
            stopped=a.stop_after_steps is not None and step-start_step>=a.stop_after_steps
            interface=interface_report(problem,temp);outer=float(np.sum(m.source-m.bcdiag*temp))
            enthalpy=float(np.sum(problem.advective_source-problem.convective_boundary_diagonal*temp))
            flux_scale=max(abs(interface['fluid_to_solid_W']),abs(outer),1e-12)
            rate=float(abs(temp-old).max()/dt);balance=abs(enthalpy+outer)/flux_scale
            solid=~m.fluid
            solid_storage=float(m.capacity[solid]@(temp[solid]-old[solid])/dt)
            fluid_storage=float(m.capacity[m.fluid]@(temp[m.fluid]-old[m.fluid])/dt)
            # Separate body balances include exchanged interface power with opposite signs.
            solid_defect=solid_storage-(interface['fluid_to_solid_W']+outer)
            fluid_defect=fluid_storage-(float(np.sum(adv))-interface['fluid_to_solid_W'])
            if clock>=cfg['minimum_time_s'] and rate<cfg['temperature_rate_tolerance_K_s'] and balance<cfg['energy_balance_relative_tolerance']:steady=True
            if step%100==0 or steady or stopped or clock>=cfg['end_s']-1e-12:
                history.append(dict(step=step,time_s=clock,min_K=float(temp.min()),max_K=float(temp.max()),interface_fluid_to_solid_W=interface['fluid_to_solid_W'],outer_boundary_heat_into_domain_W=outer,net_boundary_enthalpy_W=enthalpy,energy_defect_J=defect,temperature_rate_K_s=rate,steady_energy_balance_relative=balance,solid_balance_defect_W=solid_defect,fluid_balance_defect_W=fluid_defect))
            if step%cfg['write_every']==0 or steady or stopped or clock>=cfg['end_s']-1e-12:
                snapshots.append(temp.copy());times.append(clock)
                tmp=out/'restart.tmp.npz';np.savez_compressed(tmp,temperature_K=temp,time_s=clock,step=step,flow_sha256=problem.flow_record['checkpoint_sha256'],case_sha256=sha(out/'case.json'));tmp.replace(out/'restart.npz')
                atomic_json(out/'status.json',dict(state='running',active_solvers=1,time_s=clock,steps=step,elapsed_s=time.monotonic()-started,temperature_rate_K_s=rate,steady_energy_balance_relative=balance,cpu_limit=2))
            if steady or stopped:break
        error=float(abs(temp-reference).max());total=float(m.capacity@(temp-initial));energy_defect=total-net_energy
        solid_mean=float(np.average(temp[solid],weights=m.volume[solid]));reported={k:v for k,v in interface.items() if not isinstance(v,np.ndarray)}
        report=dict(state='checkpointed_stop' if stopped and not steady else 'complete',passed=bool(steady and error<.01 and abs(energy_defect)<1e-7 and abs(solid_defect)<1e-6 and abs(fluid_defect)<1e-6),steady_converged=steady,time_s=clock,steps=step,initial_time_s=start_time,initial_step=start_step,elapsed_s=time.monotonic()-started,
            min_K=float(temp.min()),max_K=float(temp.max()),solid_mean_K=solid_mean,energy_change_J=total,integrated_external_J=net_energy,energy_defect_J=energy_defect,max_step_energy_defect_J=max_energy_defect,
            net_boundary_enthalpy_W=enthalpy,outer_boundary_heat_into_domain_W=outer,steady_energy_balance_relative=balance,solid_balance_defect_W=solid_defect,fluid_balance_defect_W=fluid_defect,
            direct_same_discretization_temperature_difference_max_K=error,direct_comparison_scope='Independent sparse linear solution of the same discrete CHT equations; not physical accuracy validation',
            interface=reported,flow=problem.flow_record,mesh=problem.audit,active_solvers=0,
            scope=spec['scope'])
        np.savez_compressed(out/'fields.npz',temperature_K=temp.reshape(m.shape,order='F'),direct_steady_temperature_K=reference.reshape(m.shape,order='F'),body_ids=m.labels,fluid_mask=m.fluid.reshape(m.shape,order='F'),nu_t_m2_s=problem.nut,u=problem.velocity[0],v=problem.velocity[1],w=problem.velocity[2],edges_x=m.edges[0],edges_y=m.edges[1],edges_z=m.edges[2],interface_flux_W_m2=interface['interface_flux_W_m2'].reshape(m.shape[0],m.shape[2],order='F'),interface_temperature_K=interface['interface_temperature_K'].reshape(m.shape[0],m.shape[2],order='F'))
        np.savez_compressed(out/'evolution.npz',temperature_K=np.stack(snapshots).reshape(len(snapshots),*m.shape,order='F'),time_s=times)
        atomic_json(out/'history.json',history);atomic_json(out/'result.json',report);atomic_json(out/'status.json',report)
        print(json.dumps(report,indent=2),flush=True)
        if not report['passed'] and not stopped:raise RuntimeError('Simple CHT checks did not pass; results retained')
    except BaseException as exc:
        atomic_json(out/'status.json',dict(state='failed',active_solvers=0,error=str(exc)));raise
    finally:atomic_json(active,dict(owner,active=False,solver_pid=None))


if __name__=='__main__':main()
