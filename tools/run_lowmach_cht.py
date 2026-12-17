"""Couple original LICA 3D steady momentum/SST to ideal-gas density and CHT.

Each inner solve holds rho fixed. Short segregated batches or legacy fully
converged inner solves iterate rho(T), momentum and steady enthalpy together.
Neither the batches nor the outer iterations represent physical time.
"""
from pathlib import Path
import argparse,json,os,sys,time,hashlib,shutil
os.environ.update(OMP_NUM_THREADS='2',OMP_DYNAMIC='FALSE',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import psutil
from lica_thermal.cht import load,sha,native_channel,assemble,interface_report
from lica_thermal.model import build
from lica_thermal.lowmach import thermo,density_from_temperature,face_densities
from lica_thermal.runner import atomic_json
from run_native_lowmach_flow import run_flow
from build_native_lowmach import build_lowmach
from native_build_cache import NativeBuildCache
from run_longitudinal_fin import solve_steady

SOURCES=['tools/run_lowmach_cht.py','tools/run_native_lowmach_flow.py','tools/build_native_lowmach.py',
 'tools/run_native_solid.py','tools/build_native_solid.py','src/lica_lowmach_state.f90','src/scalar_transport.f90',
 'src/pressure_projection.f90','src/lica_solid_geometry.f90','src/lica_rans_channel.f90','src/lica_open_channel.f90',
 'src/benchmarks/open_sst_native.f90','src/thermal_core.f90','src/sst2003m_core.f90','lica_thermal/cht.py',
 'lica_thermal/lowmach.py','lica_thermal/model.py','lica_thermal/shared_geometry.py','tools/run_longitudinal_fin.py',
 'tools/run_native_sst_entrance.py','tools/build_lica.py','tools/run_native_channel.py','src/benchmarks/open_channel_native.f90',
 'tools/native_build_cache.py']


def save_npz(path,**data):
    tmp=path.with_suffix('.tmp')
    with tmp.open('wb') as f:np.savez_compressed(f,**data)
    os.replace(tmp,path)


def execute(case,source,compiler,out,seed=None,resume=None,stop_outer=None):
    spec=load(case);model=build(spec['thermal_model']);rho0,cp,gamma=thermo(spec);settings=spec['coupling']
    if spec['density_coupling']!='steady_low_mach':raise ValueError('Explicit steady low-Mach case required')
    relax=settings['density_relaxation']
    algorithm=settings.get('algorithm','nested_converged');segregated=algorithm=='segregated'
    if algorithm not in ('nested_converged','segregated'):raise ValueError('Unknown steady coupling algorithm')
    inner_steps=settings.get('inner_steps')
    if segregated and (not isinstance(inner_steps,int) or isinstance(inner_steps,bool) or inner_steps<spec['solve']['minimum_steps']+spec['solve']['stable_steps']):
        raise ValueError('Short batches must permit unchanged native steady confirmation')
    if not 0<relax<=1 or settings['max_outer_iterations']<1:raise ValueError('Invalid coupling controls')
    for k in ('density_relative_tolerance','temperature_tolerance_K'):
        if not np.isfinite(settings[k]) or settings[k]<=0:raise ValueError('Positive finite convergence controls required')
    process=psutil.Process();process.cpu_affinity(process.cpu_affinity()[:2])
    if os.name=='nt':process.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    for name in ('active_run.json','active_entrance_verification.json','active_matched_bulk.json','active_thermal_application.json','active_physical_development.json','active_physical_verification.json'):
        if not (ROOT/'runs'/name).exists():continue
        owner=load(ROOT/'runs'/name)
        if owner.get('active'):
            try:q=psutil.Process(owner['runner_pid'])
            except psutil.NoSuchProcess:continue
            if abs(q.create_time()-owner['runner_create_time'])<.001:
                ancestors={p.pid:p.create_time() for p in process.parents()}
                permitted=(owner.get('role')=='serial_heatsink_application' and
                    abs(ancestors.get(owner['runner_pid'],0)-owner['runner_create_time'])<.001 and
                    str(Path(out).resolve()) in owner.get('child_runs',[]))
                if not permitted:raise RuntimeError('Another owned controller is active')
    code={n:sha(ROOT/n) for n in SOURCES}
    original={n:sha(Path(source)/'src'/f'{n}.f90') for n in ('mod_common','mod_flowarray','lica','lica_sgs')}
    identity=hashlib.sha256(json.dumps(dict(spec=spec,code=code,original=original),sort_keys=True).encode()).hexdigest()
    temp=model.initial.copy();density=np.full(model.n,rho0);history=[];start_iteration=0
    if resume:
        with np.load(resume,allow_pickle=False) as state:
            if str(state['identity'])!=identity:raise ValueError('Coupled restart configuration/source identity differs')
            temp=state['temperature_K'].ravel(order='F').copy();density=state['next_density_kg_m3'].ravel(order='F').copy()
            start_iteration=int(state['iteration']);seed=Path(str(state['flow_run']))
            if sha(seed/'case/open_sst_checkpoint.bin')!=str(state['native_checkpoint_sha256']):raise ValueError('Native restart payload changed')
            history=json.loads(str(state['history_json']))
    out=Path(out).resolve();out.mkdir(parents=True,exist_ok=False)
    (out/'checkpoints').mkdir()
    cache=NativeBuildCache(ROOT,out/'native_build_cache',source,compiler,model.shape,build_lowmach) if segregated else None
    active=ROOT/'runs/active_run.json';owner=dict(active=True,role='lowmach_controller',run=str(out),runner_pid=process.pid,runner_create_time=process.create_time(),solver_pid=None)
    atomic_json(active,owner);started=time.monotonic()
    try:
        atomic_json(out/'input.json',spec);atomic_json(out/'code_provenance.json',dict(code=code,original=original,identity=identity))
        for name in code:
            dest=out/'source_snapshot'/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/name,dest)
        atomic_json(out/'resources.json',dict(cpu_limit=2,priority='below_normal',available_GiB=psutil.virtual_memory().available/2**30))
        atomic_json(out/'command.json',dict(argv=sys.argv,cwd=str(Path.cwd()),resume=str(resume) if resume else None,stop_after_outer=stop_outer))
        converged=False;stopped=False
        for iteration in range(start_iteration+1,settings['max_outer_iterations']+1):
            changed=[name for name,value in code.items() if sha(ROOT/name)!=value]
            if changed:raise RuntimeError('Running source changed: '+str(changed))
            atomic_json(out/'status.json',dict(state='solving_native_momentum_sst',active_solvers=1,outer_iteration=iteration))
            flowdir=out/f'flow_{iteration:03d}'
            flow_started=time.monotonic()
            inner=run_flow(out/'input.json',density,source,compiler,flowdir,seed=seed,
                stop_steps=inner_steps if segregated else None,parent_owner=owner,build_cache=cache)
            if not inner['execution_integrity_passed']:raise RuntimeError('Intermediate native flow integrity failed')
            if not segregated and not inner['steady_converged']:raise RuntimeError('Inner flow did not converge; outer coupling was not advanced')
            flow_elapsed=time.monotonic()-flow_started;thermal_started=time.monotonic()
            cfg,edges,faces,nut,record=native_channel(flowdir,require_steady=not segregated)
            if faces[0][-1].min()<-1e-12:raise ValueError('Outlet backflow thermodynamics is not supported by the initial low-Mach branch')
            rf=face_densities(density,model.shape,rho0)
            if not np.allclose(np.loadtxt(flowdir/'case/density.dat'),density,rtol=0,atol=1e-14):raise ValueError('Native/thermal density mismatch')
            record.update(thermal_feedback_to_momentum=True,flow_solver='Original LICA with steady low-Mach extensions')
            record['pseudo_time_s']=record.pop('time_s')
            problem=assemble(model,faces,nut,rho0,cp,.9,record,periodic_z=True,density_field=density,face_density=rf,
                geometry='Same shared whole-cell material map as native momentum')
            newtemp,interface,thermal=solve_steady(problem)
            target=density_from_temperature(spec,model,newtemp)
            rhoerror=float(np.max(abs(target[model.fluid]-density[model.fluid])/density[model.fluid]))
            terror=float(abs(newtemp-temp).max());next_density=(1-relax)*density+relax*target
            cell_velocity=[.5*(v.take(range(v.shape[a]-1),axis=a)+v.take(range(1,v.shape[a]),axis=a)) for a,v in enumerate(faces)]
            area=np.diff(edges[1])[:,None]*np.diff(edges[2])[None,:]
            minflow=float(np.sum(faces[0][0]*rf[0][0]*area));mout=float(np.sum(faces[0][-1]*rf[0][-1]*area))
            qin=float(np.sum(faces[0][0]*area));qout=float(np.sum(faces[0][-1]*area))
            tf=newtemp.reshape(model.shape,order='F');outT=float(np.sum(faces[0][-1]*rf[0][-1]*area*tf[-1])/mout)
            speed=np.sqrt(sum(v*v for v in cell_velocity));mach=float(np.max(speed/np.sqrt(gamma*spec['thermodynamics']['gas_constant_J_kgK']*tf)))
            fields=np.loadtxt(flowdir/'case/open_sst_fields.csv',delimiter=',',skiprows=1).reshape((*model.shape,11),order='F')
            pdyn=fields[...,7];pratio=float(abs(pdyn).max()/spec['thermodynamics']['thermodynamic_pressure_Pa'])
            if mach>.1 or pratio>.01:raise ValueError('Case exceeds the supported low-Mach thermodynamic-pressure assumptions')
            row=dict(outer_iteration=iteration,flow_iterations=inner['steps'],density_relative_EOS_defect=rhoerror,temperature_change_K=terror,
                flow_steady_converged=inner['steady_converged'],flow_max_step_change=inner['max_step_change'],
                coupling_algorithm=algorithm,flow_elapsed_s=flow_elapsed,thermal_and_import_elapsed_s=time.monotonic()-thermal_started,
                inlet_mass_kg_s=minflow,outlet_mass_kg_s=mout,relative_boundary_mass_defect=abs(mout-minflow)/minflow,
                inlet_volume_m3_s=qin,outlet_volume_m3_s=qout,outlet_bulk_temperature_K=outT,
                fluid_density_min_kg_m3=float(density[model.fluid].min()),fluid_density_max_kg_m3=float(density[model.fluid].max()),
                max_Mach=mach,dynamic_over_thermodynamic_pressure=pratio,**thermal)
            history.append(row);atomic_json(out/'history.json',history)
            f=problem.interface;inds=np.column_stack(np.unravel_index(f['solid'],model.shape,order='F'));inf=np.column_stack(np.unravel_index(f['fluid'],model.shape,order='F'))
            positions=np.zeros((len(f['solid']),3))
            for axis in range(3):
                centres=.5*(edges[axis][1:]+edges[axis][:-1]);positions[:,axis]=centres[inds[:,axis]];sel=f['axis']==axis
                positions[sel,axis]=edges[axis][np.maximum(inds[sel,axis],inf[sel,axis])]
            saved=dict(temperature_K=tf,density_kg_m3=density.reshape(model.shape,order='F'),nu_t_m2_s=nut,body_ids=model.labels,
                fluid_mask=model.fluid.reshape(model.shape,order='F'),u_m_s=cell_velocity[0],v_m_s=cell_velocity[1],w_m_s=cell_velocity[2],p_dynamic_Pa=pdyn,
                edges_x=edges[0],edges_y=edges[1],edges_z=edges[2],interface_positions_m=positions,interface_axis=f['axis'],
                interface_heat_solid_to_fluid_W_m2=-interface['interface_flux_W_m2'])
            for a in range(3):saved[f'face_velocity_{a}']=faces[a];saved[f'face_density_{a}']=rf[a]
            save_npz(out/'fields.npz',**saved)
            save_npz(out/'checkpoint.npz',**saved,next_density_kg_m3=next_density.reshape(model.shape,order='F'),identity=identity,
                iteration=iteration,flow_run=str(flowdir),native_checkpoint_sha256=sha(flowdir/'case/open_sst_checkpoint.bin'),history_json=json.dumps(history))
            shutil.copy2(out/'checkpoint.npz',out/'checkpoints'/f'outer_{iteration:03d}.npz')
            print(json.dumps(dict(stage='coupled_iteration',**row)),flush=True)
            converged=bool(inner['steady_converged'] and rhoerror<settings['density_relative_tolerance'] and terror<settings['temperature_tolerance_K'])
            if converged:break
            if stop_outer is not None and iteration>=stop_outer:stopped=True;break
            if (out/'STOP_AFTER_ITERATION').exists():stopped=True;break
            temp=newtemp;density=next_density;seed=flowdir
        passed=bool(converged and row['relative_boundary_mass_defect']<1e-8 and thermal['relative_energy_imbalance']<1e-8)
        result=dict(state='complete' if passed else 'checkpointed_stop' if stopped else 'outer_limit_reached',passed=passed,
            coupling_algorithm=algorithm,inner_steps=inner_steps if segregated else None,
            total_flow_iterations=sum(h['flow_iterations'] for h in history),
            native_builds=cache.builds if cache else len(history)-start_iteration,
            native_build_reuses=max(0,cache.hits-1) if cache else 0,
            coupled_steady_converged=bool(converged),active_solvers=0,outer_iterations=iteration,metrics=row,thermal=thermal,flow=record,mesh=problem.audit,
            thermal_feedback_to_momentum=True,variable_density_coupled_steady=True,physical_transient_implemented=False,elapsed_s=time.monotonic()-started,
            scope='Steady fixed-pressure ideal-gas mass/momentum/SST/CHT coupling in original LICA whole-cell geometry. Original ADI pseudo-time is a preconditioner, not physical transient time. No gravity, outlet backflow thermodynamics or cut-cell IBM.')
        atomic_json(out/'result.json',result);atomic_json(out/'status.json',result);atomic_json(out/'thermal_model.json',model.spec)
        return result
    except BaseException as exc:
        atomic_json(out/'status.json',dict(state='failed',active_solvers=0,error=str(exc)));raise
    finally:atomic_json(active,dict(owner,active=False,solver_pid=None))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--case',type=Path,required=True);p.add_argument('--source',type=Path,required=True)
    p.add_argument('--compiler',required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--seed',type=Path);p.add_argument('--resume',type=Path)
    p.add_argument('--stop-after-outer',type=int);a=p.parse_args()
    r=execute(a.case,a.source,a.compiler,a.output,a.seed,a.resume,a.stop_after_outer)
    print(json.dumps(r,indent=2))
    if not r['passed'] and a.stop_after_outer is None:raise SystemExit(2)


if __name__=='__main__':main()
