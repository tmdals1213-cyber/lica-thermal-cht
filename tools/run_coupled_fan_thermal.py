"""Two-way native rotating flow / fixed downstream CHT / low-Mach EOS prototype.

The moving fan remains reference-temperature outside the thermal crop. Native
momentum and native pressure respond to downstream density, not only output
contours. This stage does not implement moving-solid temperature transport/SST.
"""
from pathlib import Path
import os,sys,json,argparse,shutil,time
os.environ.update(OMP_NUM_THREADS='2',OMP_DYNAMIC='FALSE',OMP_STACKSIZE='64M',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import psutil,numpy as np
from lica_thermal.live_fan import LiveFan
from lica_thermal.fan_system import fixed_model,load,read_snapshot
from lica_thermal.transient_mass import TransientMassProjection
from lica_thermal.transient_energy import TransientCHTEnergy
from lica_thermal.runner import atomic_json
from lica_thermal.cht import sha
from lica_thermal.anderson import AndersonIteration
from lica_thermal.fan_checkpoint import load_checkpoint,archive_checkpoint,NATIVE_STATES


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--build',type=Path,required=True);parser.add_argument('--mass-build',type=Path,required=True)
    origin=parser.add_mutually_exclusive_group(required=True);origin.add_argument('--flow-restart',type=Path);origin.add_argument('--resume',type=Path,help='Accepted synchronized checkpoint directory')
    parser.add_argument('--output',type=Path,required=True);parser.add_argument('--steps',type=int,default=5)
    parser.add_argument('--dt',type=float,default=2e-5);parser.add_argument('--initial-solid-K',type=float,default=330.);parser.add_argument('--disable-feedback',action='store_true');parser.add_argument('--coupling-iterations',type=int,default=100);parser.add_argument('--pressure-iteration',choices=['anderson','picard'],default='anderson');a=parser.parse_args()
    if a.steps<1 or a.coupling_iterations<1 or not 0<a.dt<=2e-5 or not 0<a.initial_solid_K<600:raise ValueError('Invalid commissioning steps/dt/initial temperature')
    owner_file=ROOT/'runs/active_physical_development.json'
    if owner_file.exists():
        previous=load(owner_file)
        if previous.get('active'):
            try:
                p=psutil.Process(previous['runner_pid'])
                if abs(p.create_time()-previous['runner_create_time'])<.001:raise RuntimeError('Another physical development calculation is already active')
            except psutil.NoSuchProcess:pass
    proc=psutil.Process();cpus=proc.cpu_affinity();proc.cpu_affinity(cpus[4:6] if len(cpus)>5 else cpus[:2]);proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    source_names=['tools/run_coupled_fan_thermal.py','lica_thermal/live_fan.py','lica_thermal/transient_energy.py','lica_thermal/transient_mass.py','lica_thermal/anderson.py','lica_thermal/fan_checkpoint.py','lica_thermal/fan_system.py','lica_thermal/model.py','lica_thermal/cht.py','lica_thermal/runner.py']
    source_hashes={n:sha(ROOT/n) for n in source_names}
    control=dict(dt_limit_s=a.dt,feedback=not a.disable_feedback,initial_solid_K=a.initial_solid_K,pressure_iteration=a.pressure_iteration,coupling_iterations=a.coupling_iterations,mass_dll_sha256=sha(a.mass_build/'transient_mass.dll'))
    buildmeta=load(a.build/'live_provenance.json')
    if not buildmeta.get('checkpoint_API') or sha(a.build/'fan_live.dll')!=buildmeta['dll_sha256']:raise ValueError('Verified checkpoint-capable native build required')
    step_offset=0
    if a.resume:
        restart,restart_audit,temp,density=load_checkpoint(a.resume,a.build,source_hashes,control)
        initial=restart/'case/state.fld';step_offset=restart_audit['step']
    else:
        restart=a.flow_restart.resolve()
        if load(restart/'status.json').get('active_solvers'):raise ValueError('Cannot import an active native checkpoint')
        initial=sorted((restart/'case').glob('fld[0-9]*'))[-1]
    spec=load(restart/'input.json')
    if spec['density_model']!='constant' or spec['model']!='laminar_commissioning' or not spec['thermal']['fan_adiabatic']:raise ValueError('Start from the constant-density laminar native fan; upstream fan must be adiabatic')
    _,edges,_,_,_,meta=read_snapshot(restart,initial);t0=meta['snapshot_time_s']
    model,start=fixed_model(spec,edges);mask=model.fluid.reshape(model.shape,order='F');full_shape=tuple(spec['mesh']['cells']);allowed=np.zeros(full_shape,dtype=np.int32);allowed[start:]=mask
    rho_ref=spec['fluid']['rho_kg_m3'];tin=spec['fluid']['inlet_temperature_K'];gas_R=287.05
    if not a.resume:
        density=np.full(model.shape,rho_ref);temp=model.initial.copy();temp[model.labels.ravel(order='F')>=model.body_names.index('base')]=a.initial_solid_K
    else:temp=temp.ravel(order='F').copy()
    out=a.output.resolve();out.mkdir(parents=True,exist_ok=False);case=out/'case';case.mkdir()
    for name in ['grid.dat','lica.in','rotor.in','fan_geometry.in','observer.in']:shutil.copy2(restart/'case'/name,case/name)
    shutil.copy2(initial,case/'initial.fld');shutil.copy2(restart/'case/fan_average_restart.bin',case/'fan_average_restart.bin')
    if a.resume:
        for name in NATIVE_STATES:shutil.copy2(restart/'case'/name,case/name)
    lines=(case/'lica.in').read_text().splitlines();native_flags=lines[1].split();native_flags[2]='1';lines[1]=' '.join(native_flags);lines[14]='initial.fld';(case/'lica.in').write_text('\n'.join(lines)+'\n')
    (case/'density_initialization.in').write_text('restart\n' if a.resume else 'constant_reference\n');tref=60/(abs(spec['rotor']['rpm'])*np.pi);(case/'run_limit.in').write_text(f'{(t0+(a.steps+1)*a.dt)/tref:.17g}\n')
    atomic_json(out/'input.json',spec);atomic_json(out/'thermal_model.json',model.spec)
    identity=dict(flow_initial=str(initial),flow_sha256=sha(initial),initial_solid_K=a.initial_solid_K,feedback=not a.disable_feedback,
        thermodynamic_pressure_Pa=rho_ref*gas_R*tin,gas_R_J_kgK=gas_R,live_build=buildmeta,pressure_iteration=a.pressure_iteration,
        source_sha256=source_hashes,control=control,resume_checkpoint=str(restart) if a.resume else None)
    atomic_json(out/'identity.json',identity)
    owner=dict(active=True,role='two_way_native_fan_downstream_CHT',run=str(out),runner_pid=proc.pid,runner_create_time=proc.create_time(),cpu_limit=2);atomic_json(owner_file,owner)
    thermal=TransientCHTEnergy(model,spec['fluid']['cp_J_kgK']);projection=TransientMassProjection(a.mass_build);history=[];started=time.monotonic()
    allowed_faces=[]
    for axis in range(3):
        shape=list(model.shape);shape[axis]+=1;keep=np.ones(shape,dtype=bool);lo=[slice(None)]*3;hi=lo.copy();mid=lo.copy();lo[axis]=slice(None,-1);hi[axis]=slice(1,None);mid[axis]=slice(1,-1)
        keep[tuple(mid)]=mask[tuple(lo)]&mask[tuple(hi)];lo[axis]=0;hi[axis]=-1;keep[tuple(lo)]=mask[tuple(lo)];keep[tuple(hi)]=mask[tuple(hi)];allowed_faces.append(keep)
    np.savez_compressed(out/'thermal_initial.npz',temperature_K=temp.reshape(model.shape,order='F'),density=density,time_s=t0)
    fan=None
    try:
        fan=LiveFan(a.build,case);fan.configure_density(allowed);clock=t0
        for step in range(step_offset+1,step_offset+a.steps+1):
            now,dt=fan.advance(a.dt)
            if dt<=0 or abs(now-clock-dt)>1e-12:raise RuntimeError('Native/thermal time mismatch')
            guess=temp.copy()
            iterations=[];accelerator=AndersonIteration()
            for iteration in range(1,a.coupling_iterations+1):
                target=np.full(full_shape,rho_ref)
                if not a.disable_feedback:
                    cropped=target[start:];cropped[mask]=(rho_ref*tin/guess.reshape(model.shape,order='F'))[mask]
                native_audit=fan.density_trial(target);full_mass=fan.mass_fields();raw=[f[start:].copy() for f in full_mass[:3]]
                raw[1][:,0,:]=raw[1][:,-1,:]=0;raw[2][:,:,0]=raw[2][:,:,-1]=0
                mapped,_,mapping=projection.project(model.edges,raw,dt,density,target[start:],fluid=mask)
                fraction=float(np.sqrt(sum(np.sum((x[k]-y[k])**2) for x,y,k in zip(mapped,raw,allowed_faces))/max(sum(np.sum(y[k]**2) for y,k in zip(raw,allowed_faces)),1e-30)))
                candidate,heat=thermal.step(temp,density,target[start:],mapped,dt);change=float(np.max(abs(candidate-guess)))
                state=dict(state='coupling',active_solvers=1,step=step,iteration=iteration,time_s=now,temperature_change_K=change,mapping_RMS=fraction,elapsed_s=time.monotonic()-started,**native_audit)
                iterations.append(state);atomic_json(out/f'iterations_{step:04d}.json',iterations);atomic_json(out/'status.json',state)
                if change<2e-8 and native_audit.get('pressure_increment_Pa',1e99)<1e-6 and native_audit.get('fluid_velocity_iteration_change_m_s',1e99)<1e-7:
                    if fraction>.2:raise RuntimeError(f'Converged downstream mass mapping exceeds 20% RMS: {fraction}')
                    if max(native_audit['IBM_interpolation_residual_m_s'],native_audit['IBM_inner_residual_m_s'])>1e-6:raise RuntimeError('Post-projection IBM constraints exceed 1e-6 m/s')
                    break
                if a.pressure_iteration=='anderson':
                    if change>2e-8:accelerator=AndersonIteration()
                    pressure_state,pressure_residual=fan.pressure_iterate()
                    updated_pressure,acceleration=accelerator.update(pressure_state,pressure_residual)
                    fan.set_pressure_iterate(updated_pressure)
                    state['pressure_acceleration']=acceleration
                    atomic_json(out/f'iterations_{step:04d}.json',iterations)
                guess=candidate
            else:raise RuntimeError('Native flow / thermal / EOS coupling did not converge')
            if native_audit['max_native_mass_residual_kg_m3_s']>1e-5:raise RuntimeError('Native physical mass residual failed')
            eos=0. if a.disable_feedback else float(np.max(abs(target[start:][mask]-rho_ref*tin/candidate.reshape(model.shape,order='F')[mask])))
            if abs(heat['energy_defect_J'])>1e-9 or eos>1e-9:raise RuntimeError('Physical heat/EOS consistency failed before state commit')
            temp=candidate;density=target[start:].copy();fan.commit();clock=now
            u,v,w,pressure,observed,angle=fan.fields()
            area=np.diff(edges[1])[:,None]*np.diff(edges[2])[None,:]
            eos=0. if a.disable_feedback else float(np.max(abs(density[mask]-rho_ref*tin/temp.reshape(model.shape,order='F')[mask])))
            record=dict(step=step,time_s=now,dt_s=dt,rotor_angle_rad=angle,coupling_iterations=iteration,EOS_density_residual_kg_m3=eos,
                density_min_kg_m3=float(density[mask].min()),temperature_max_K=float(temp.max()),outlet_volume_m3_s=float(np.sum(u[-1]*area)),
                mapping_RMS=fraction,**native_audit,heat=heat)
            history.append(record);atomic_json(out/'history.json',history)
            np.savez_compressed(out/'thermal_checkpoint.npz',temperature_K=temp.reshape(model.shape,order='F'),density=density,time_s=now,step=step,body_ids=model.labels,thermal_crop_start=start,rotor_angle_rad=angle)
            fan.checkpoint();archive_checkpoint(out,step)
        fan.close()
        np.savez_compressed(out/'fields.npz',u=u,v=v,w=w,pressure_Pa=pressure,temperature_K=temp.reshape(model.shape,order='F'),density_kg_m3=density,time_s=clock,rotor_angle_rad=angle)
        passed=max(abs(h['heat']['energy_defect_J']) for h in history)<1e-9 and max(h['EOS_density_residual_kg_m3'] for h in history)<1e-9
        result=dict(passed=passed,steps=a.steps,start_time_s=t0,end_time_s=clock,elapsed_s=time.monotonic()-started,
            max_native_mass_residual_kg_m3_s=max(h['max_native_mass_residual_kg_m3_s'] for h in history),max_energy_defect_J=max(abs(h['heat']['energy_defect_J']) for h in history),
            max_mapping_RMS=max(h['mapping_RMS'] for h in history),density_min_kg_m3=float(density[mask].min()),
            native_rotating_temperature_density_feedback=not a.disable_feedback,moving_thermal_geometry=False,moving_SST=False,restart_verified=False,synchronized_checkpoint=True,resumed_from_checkpoint=bool(a.resume),
            scope='First-order explicit original-LICA momentum and moving IBM, native density-storage mass projection, implicit downstream CHT/EOS. Two-way density changes reach full rotor pressure/flow. Fixed thermal crop with prescribed supply-temperature inflow; upstream rotor stays reference-density. Prototype, not general moving-solid thermal coupling or accuracy acceptance.')
        atomic_json(out/'result.json',result);atomic_json(out/'status.json',dict(state='complete' if passed else 'failed',active_solvers=0,**result));print(json.dumps(result,indent=2))
        if not passed:raise RuntimeError('Coupled implementation check failed')
    except BaseException as exc:
        if fan is not None:
            # Diagnostic fields are explicitly unaccepted. Do not commit the
            # native solver or overwrite a valid combined checkpoint on failure.
            try:
                u,v,w,p,trial_time,angle=fan.fields();trial_mass=fan.mass_fields()
                np.savez_compressed(out/'unaccepted_trial.npz',u=u,v=v,w=w,pressure_Pa=p,density_kg_m3=trial_mass[3],time_s=trial_time,rotor_angle_rad=angle)
            except Exception as capture_error:
                atomic_json(out/'diagnostic_capture_error.json',dict(error=str(capture_error)))
        atomic_json(out/'status.json',dict(state='failed',active_solvers=0,error=str(exc)));raise
    finally:atomic_json(owner_file,dict(owner,active=False))


if __name__=='__main__':main()
