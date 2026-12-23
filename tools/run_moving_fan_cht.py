"""Guarded full moving-material CHT with the actual original LICA rotor.

This experimental path must satisfy moving-fluid mass, phase enthalpy, EOS and
the original native IBM constraints together before a physical step is accepted.
No mean-flow crop, imposed swirl, fan curve or prescribed volume flow is used.
Optional SST/EARSM uses conservative moving scalar transport and lagged native stress /
thermal diffusion; accepted full-phase states have guarded restart bundles.
"""
from pathlib import Path
import argparse,os,sys,json,time,shutil
os.environ.update(OMP_NUM_THREADS='2',OMP_DYNAMIC='FALSE',OMP_STACKSIZE='64M',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,psutil
from lica_thermal.live_fan import LiveFan
from lica_thermal.fan_system import load,read_snapshot
from lica_thermal.fan_phase_geometry import FanPhaseGeometry
from lica_thermal.fan_thermal_graph import assemble_fan_thermal_graph
from lica_thermal.moving_energy import phase_enthalpy_step
from lica_thermal.moving_sst import MovingSST
from lica_thermal.earsm import EARSM_MODELS,implementation_id
from lica_thermal.anderson import AndersonIteration
from lica_thermal.reused_sparse import ReusedSparseSolve
from lica_thermal.native_cut_system import NativeCutSystem
from lica_thermal.moving_checkpoint import archive_checkpoint,load_checkpoint,NATIVE
from lica_thermal.cht import sha
from lica_thermal.runner import atomic_json


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--build',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    initial_group=p.add_mutually_exclusive_group(required=True);initial_group.add_argument('--flow-restart',type=Path);initial_group.add_argument('--resume',type=Path)
    p.add_argument('--steps',type=int,default=1);p.add_argument('--dt',type=float,default=2e-5);p.add_argument('--coupling-iterations',type=int,default=120);p.add_argument('--isothermal',action='store_true');p.add_argument('--disable-feedback',action='store_true');p.add_argument('--initial-base-K',type=float,default=330.);p.add_argument('--initial-rotor-K',type=float,default=300.);p.add_argument('--dump-constraints',action='store_true')
    p.add_argument('--wet-case',type=Path,help='Optional wet solid names, water vapor and latent heat settings (JSON)')
    p.add_argument('--sst',action='store_true');p.add_argument('--disable-sst-stress',action='store_true')
    p.add_argument('--turbulence-model',choices=['SST-2003m',*EARSM_MODELS])
    p.add_argument('--require-realizable',action='store_true',help='Reject an EARSM state with negative covariance eigenvalues; never clip them')
    p.add_argument('--earsm-k-infinity',type=float,default=1e-4)
    p.add_argument('--disable-nonlinear-stress',action='store_true',help='Causal comparison: keep EARSM scales/viscosity, disable only tensor correction')
    p.add_argument('--sst-initial-k',type=float,default=1e-4);p.add_argument('--sst-initial-omega',type=float,default=100.)
    p.add_argument('--sst-inflow-k',type=float,default=1e-4);p.add_argument('--sst-inflow-omega',type=float,default=100.);p.add_argument('--pr-t',type=float,default=.9);a=p.parse_args()
    if a.sst and a.turbulence_model not in [None,'SST-2003m']:raise ValueError('Use one explicit turbulence selection')
    model=a.turbulence_model or ('SST-2003m' if a.sst else None)
    a.sst=model is not None;earsm=model in EARSM_MODELS
    if a.require_realizable and not earsm:raise ValueError('Realizability guard requires EARSM')
    if not np.isfinite(a.earsm_k_infinity) or a.earsm_k_infinity<=0:raise ValueError('EARSM k_infinity must be positive')
    if a.disable_nonlinear_stress and not earsm:raise ValueError('Nonlinear stress comparison requires EARSM')
    if not np.isfinite([a.sst_initial_k,a.sst_initial_omega,a.sst_inflow_k,a.sst_inflow_omega,a.pr_t]).all() or min(a.sst_initial_k,a.sst_inflow_k)<0 or min(a.sst_initial_omega,a.sst_inflow_omega,a.pr_t)<=0:raise ValueError('Invalid explicit SST scales')
    if a.disable_sst_stress and not a.sst:raise ValueError('Stress-off comparison requires active scalar SST')
    if a.steps<1 or a.coupling_iterations<1 or not 0<a.dt<=2e-5 or not 0<a.initial_base_K<600 or not 0<a.initial_rotor_K<600:raise ValueError('Invalid physical run controls')
    for owner_path in [ROOT/'runs/active_physical_development.json',ROOT/'runs/active_physical_verification.json']:
        if not owner_path.exists():continue
        owner=load(owner_path)
        try:alive=abs(psutil.Process(owner['runner_pid']).create_time()-owner['runner_create_time'])<.001
        except psutil.NoSuchProcess:alive=False
        if owner.get('active') and alive:
            permitted=False
            if owner.get('role')=='serial_full_moving_CHT_checks':
                ancestors={q.pid:q.create_time() for q in psutil.Process().parents()}
                permitted=(abs(ancestors.get(owner['runner_pid'],0)-owner['runner_create_time'])<.001 and
                           str(a.output.resolve()) in owner.get('child_runs',[]))
            if not permitted:raise RuntimeError('Another physical calculation/controller owns the next launch')
    proc=psutil.Process();cpus=proc.cpu_affinity();proc.cpu_affinity(cpus[4:6] if len(cpus)>5 else cpus[:2]);proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if os.name=='nt' else 5)
    metadata=load(a.build/'live_provenance.json')
    joint=metadata.get('joint_projection_API',False)
    if a.sst and (not joint or not metadata.get('moving_SST_stress_API')):raise ValueError('SST requires isolated native moving stress API')
    if earsm and not metadata.get('moving_nonlinear_stress_API'):raise ValueError('EARSM requires native nonlinear tensor divergence')
    if not metadata.get('moving_geometry_API') or sha(a.build/'fan_live.dll')!=metadata['dll_sha256']:raise ValueError('Source-identified moving-geometry native build required')
    sources=['tools/run_moving_fan_cht.py','lica_thermal/live_fan.py','lica_thermal/fan_phase_geometry.py','lica_thermal/fan_cut_geometry.py','lica_thermal/moving_volume.py','lica_thermal/fan_thermal_graph.py','lica_thermal/moving_energy.py','lica_thermal/material_scalar.py','lica_thermal/reused_sparse.py','lica_thermal/anderson.py','lica_thermal/fan_system.py','lica_thermal/cht.py','lica_thermal/runner.py','lica_thermal/native_cut_system.py','lica_thermal/constraint_projection.py','lica_thermal/moving_checkpoint.py','lica_thermal/fan_checkpoint.py']
    sources+=['lica_thermal/moving_sst.py','lica_thermal/turbulence.py','src/sst2003m_core.f90','build/sst2003m_core.dll','build/sst2003m_build.json']
    sources+=['lica_thermal/rans.py','lica_thermal/earsm.py','src/fan_tensor_api.inc']
    wet_config = None
    if a.wet_case is not None:
        from lica_thermal.moving_wet import MovingWet,validate
        if a.isothermal:raise ValueError('Wet phase requires active thermal coupling')
        wet_config = validate(load(a.wet_case))
        sources += ['lica_thermal/moving_wet.py','lica_thermal/species.py','lica_thermal/wet_surface.py']
    frozen={n:sha(ROOT/n) for n in sources}
    control=dict(dt_limit_s=a.dt,feedback=not a.disable_feedback,isothermal=a.isothermal,initial_base_K=a.initial_base_K,initial_rotor_K=a.initial_rotor_K,coupling_iterations=a.coupling_iterations,joint_projection=joint,sst=a.sst,sst_stress=not a.disable_sst_stress,sst_initial_k=a.sst_initial_k,sst_initial_omega=a.sst_initial_omega,sst_inflow_k=a.sst_inflow_k,sst_inflow_omega=a.sst_inflow_omega,pr_t=a.pr_t)
    control.update(turbulence_model=model,earsm_implementation=implementation_id(model) if earsm else None,earsm_k_infinity=a.earsm_k_infinity,nonlinear_stress=earsm and not a.disable_nonlinear_stress,require_realizable=a.require_realizable)
    if wet_config is not None:control['wet_case']=wet_config
    step_offset=0
    if a.resume:
        restart,restart_audit,resumed=load_checkpoint(a.resume,a.build,frozen,control)
        initial=restart/'case/state.fld';step_offset=restart_audit['step']
    else:
        restart=a.flow_restart.resolve()
        if load(restart/'status.json').get('active_solvers'):raise ValueError('Cannot import an active fan snapshot')
        initial=sorted((restart/'case').glob('fld[0-9]*'))[-1]
    spec,edges,_,_,_,meta=read_snapshot(restart,initial);clock=meta['snapshot_time_s'];initial_clock=clock
    if spec['model']!='laminar_commissioning' or spec['density_model']!='constant':raise ValueError('Import a source-identified laminar commissioning flow; SST is selected by the explicit extension control')
    tin=spec['fluid']['inlet_temperature_K'];rho_ref=spec['fluid']['rho_kg_m3']
    spec['thermal']['fan_adiabatic']=False
    if a.isothermal:spec['thermal']['base_power_W']=0.
    geometry=FanPhaseGeometry(spec,edges);omega=spec['rotor']['rpm']*2*np.pi/60;angle=omega*(clock-.5*spec['rotor']['ramp_s'])
    if clock<spec['rotor']['ramp_s']:raise ValueError('Moving thermal geometry during RPM ramp is not implemented')
    initial_state=geometry.at_angle(angle);temperature=np.full_like(initial_state['volume_m3'],tin);temperature[initial_state['volume_m3']==0]=np.nan
    if not a.isothermal:
        temperature[2,initial_state['volume_m3'][2]>0]=a.initial_rotor_K
        for phase in range(3,len(temperature)):temperature[phase,initial_state['volume_m3'][phase]>0]=a.initial_base_K
    density=np.full(geometry.shape,rho_ref)
    if a.resume:
        if np.max(abs(initial_state['volume_m3']-resumed['phase_volume_m3'])/geometry.cell_volume)>1e-12:raise ValueError('Restart material map differs from actual rotor geometry')
        initial_state['volume_m3']=resumed['phase_volume_m3'];temperature=resumed['temperature_K'];density=resumed['density_kg_m3']
    wet = None
    if wet_config is not None:
        wet = MovingWet(wet_config,geometry,initial_state['volume_m3'][0]>0,tin,resumed if a.resume else None)
    sst=None;k_sst=None;w_sst=None;nu_t=np.zeros(geometry.shape)
    tau_ex=np.zeros((*geometry.shape,3,3))
    if a.sst:
        sst=MovingSST(geometry,inflow_k=np.full((3,2),a.sst_inflow_k),inflow_omega=np.full((3,2),a.sst_inflow_omega),pr_t=a.pr_t,model=model,k_infinity=a.earsm_k_infinity,require_realizable=a.require_realizable)
        k_sst=np.where(initial_state['volume_m3'][0]>0,a.sst_initial_k,np.nan);w_sst=np.where(initial_state['volume_m3'][0]>0,a.sst_initial_omega,np.nan)
        if a.resume:k_sst=resumed['k_m2_s2'];w_sst=resumed['omega_s'];nu_t=resumed['nu_t_m2_s']
        if a.resume and earsm:tau_ex=resumed['tau_ex_m2_s2']
    out=a.output.resolve();out.mkdir(parents=True,exist_ok=False);case=out/'case';case.mkdir()
    for name in ['grid.dat','lica.in','rotor.in','fan_geometry.in','observer.in','fan_average_restart.bin']:shutil.copy2(restart/'case'/name,case/name)
    shutil.copy2(initial,case/'initial.fld');lines=(case/'lica.in').read_text().splitlines();flags=lines[1].split();flags[2]='1';lines[1]=' '.join(flags);lines[14]='initial.fld';(case/'lica.in').write_text('\n'.join(lines)+'\n')
    if a.resume:
        for name in NATIVE:shutil.copy2(restart/'case'/name,case/name)
    (case/'density_initialization.in').write_text('restart\n' if a.resume else 'constant_reference\n');tref=60/(abs(spec['rotor']['rpm'])*np.pi);(case/'run_limit.in').write_text(f'{(clock+(a.steps+1)*a.dt)/tref:.17g}\n')
    if a.dump_constraints:(case/'dump_cut_constraints.in').write_text('Explicit native constraint diagnostic requested\n')
    contacts={tuple(sorted(['base',b['name']])):0. for b in spec['geometry']['heatsink_boxes_mm'] if b['name']!='base'}
    atomic_json(out/'input.json',spec);atomic_json(out/'frozen_sources.json',frozen)
    for name in sources:
        destination=out/'source_snapshot'/name;destination.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/name,destination)
    atomic_json(out/'identity.json',dict(native_build=metadata,flow_initial=str(initial),flow_sha256=sha(initial),source_sha256=frozen,control=control,physical_dt_limit_s=a.dt,isothermal=a.isothermal,feedback=not a.disable_feedback,initial_base_K=a.initial_base_K,initial_rotor_K=a.initial_rotor_K,contacts=[dict(bodies=list(k),resistance_m2K_W=v) for k,v in contacts.items()],restart_supported=True,resume_checkpoint=str(restart) if a.resume else None))
    owner=dict(active=True,role='full_native_moving_phase_CHT',runner_pid=proc.pid,runner_create_time=proc.create_time(),run=str(out),cpu_limit=2);owner_path=ROOT/'runs/active_physical_development.json';atomic_json(owner_path,owner)
    started=time.monotonic();fan=None;history=[]
    try:
        fan=LiveFan(a.build,case);fan.enable_moving_geometry(initial_state['volume_m3'][0]/geometry.cell_volume)
        if a.sst and not a.resume:
            initial_state['angle_rad']=angle
            initial_graph=assemble_fan_thermal_graph(geometry,initial_state,angle,contacts=contacts)
            initial_faces=fan.fields()[:3]
            closure,initial_sst_audit,_=sst.evaluate(k_sst,w_sst,density,initial_faces,initial_state,initial_graph);nu_t=closure['nu_t']
            if earsm:tau_ex=closure['tau_explicit_correction']
            atomic_json(out/'initial_sst.json',initial_sst_audit)
        for step in range(step_offset+1,step_offset+a.steps+1):
            changed=[n for n,h in frozen.items() if sha(ROOT/n)!=h]
            if changed:raise RuntimeError('Running source changed: '+', '.join(changed))
            if a.sst:
                fan.set_sst_viscosity(np.zeros_like(nu_t) if a.disable_sst_stress else nu_t,clock)
                mu_t_native,stress_audit=fan.sst_viscosity()
                if earsm:
                    fan.set_nonlinear_stress(np.zeros_like(tau_ex) if a.disable_sst_stress or a.disable_nonlinear_stress else tau_ex,clock)
                    _,tensor_before=fan.nonlinear_stress()
                if abs(stress_audit['time_s']-clock)>1e-12:raise RuntimeError('Native SST and thermal clock differ')
            now,dt=fan.advance(a.dt)
            if abs(now-clock-dt)>1e-12:raise RuntimeError('Native/thermal physical clocks differ')
            atomic_json(out/'status.json',dict(state='assembling_moving_geometry',active_solvers=1,step=step,time_s=now,elapsed_s=time.monotonic()-started))
            interval=geometry.interval(clock,dt);old=interval['old']['volume_m3'];new=interval['new']['volume_m3'];angle=interval['rotor_sweep']['new_angle_rad']
            if abs(interval['rotor_sweep']['physical_end_s']-now)>1e-12:raise RuntimeError('Geometry and native clocks differ')
            beta=[q/a_face for q,a_face in zip(interval['mean_fluid_face_area_m2'],geometry.face_area)]
            offsets,offset_audit=geometry.rigid_face_offset(interval,dt)
            fan.set_moving_interval(old[0]/geometry.cell_volume,new[0]/geometry.cell_volume,beta,[q[2] for q in interval['swept_phase_solid_volume_m3']],offsets,clock,now)
            interval['new']['angle_rad']=angle
            conductivity=None
            if a.sst and np.any(nu_t>0):
                conductivity=np.full_like(new,spec['thermal']['solid_k_W_mK'])
                conductivity[0]=spec['fluid']['k_W_mK']+density*spec['fluid']['cp_J_kgK']*nu_t/a.pr_t
            graph=assemble_fan_thermal_graph(geometry,interval['new'],angle,contacts=contacts,phase_conductivity=conductivity);rho=graph['rho_kg_m3'];cp=graph['cp_J_kgK'];mass_old=old*rho[:,None,None,None];mass_old[0]=old[0]*density
            guess=np.where(np.isfinite(temperature),temperature,tin);incoming=np.full((len(new),3,2),tin);accelerator=AndersonIteration();iterations=[];thermal_linear=ReusedSparseSolve()
            atomic_json(out/f'geometry_{step:04d}.json',dict(geometry=interval['rotor_sweep'],thermal_graph=graph['audit'],rigid_face_moment=offset_audit))
            if wet is not None:wet.begin(interval['new'],graph,nu_t)
            for iteration in range(1,a.coupling_iterations+1):
                target=np.full(geometry.shape,rho_ref)
                if not a.disable_feedback:target[new[0]>0]=rho_ref*tin/guess[0,new[0]>0]
                joint_audit=None
                if joint:
                    fan.prepare_joint_projection(target)
                    system=NativeCutSystem(case,edges,expected_time_s=now,expected_dt_s=dt,expected_density=target)
                    velocities,pressure_correction,reaction,joint_audit=system.solve()
                    joint_audit['pressure_form']=metadata.get('joint_pressure_form','legacy_increment_with_old_pressure')
                    audit=fan.apply_joint_projection(velocities,pressure_correction)
                else:audit=fan.density_trial(target)
                native=fan.mass_fields();mass_new=new*rho[:,None,None,None];mass_new[0]=new[0]*target
                transport=[q*rho[:,None,None,None] for q in interval['swept_phase_solid_volume_m3']]
                for d,q in enumerate(native[:3]):transport[d][0]=q*geometry.face_area[d]*dt
                thermal_power=graph['power_W']
                if wet is not None:
                    thermal_power = thermal_power + wet.trial(guess,mass_old,mass_new,transport,target,dt)
                candidate,heat=phase_enthalpy_step(temperature,mass_old,mass_new,transport,cp,dt,exchange=graph['exchange'],power_W=thermal_power,inflow_K=incoming,linear_solver=thermal_linear)
                change=float(np.max(abs(candidate[new>0]-guess[new>0])));eos=0. if a.disable_feedback else float(np.max(abs(target[new[0]>0]-rho_ref*tin/candidate[0,new[0]>0])))
                record=dict(state='coupling',active_solvers=1,step=step,iteration=iteration,time_s=now,temperature_change_K=change,EOS_residual_kg_m3=eos,heat_defect_J=heat['energy_defect_J'],thermal_linear=thermal_linear.statistics(),elapsed_s=time.monotonic()-started,**audit)
                if wet is not None:record['wet']=wet.evaluate(candidate)
                if joint:record['joint_projection']=joint_audit
                iterations.append(record);atomic_json(out/f'iterations_{step:04d}.json',iterations);atomic_json(out/'status.json',record)
                if (wet is None or wet.accepted(record['wet'])) and change<2e-8 and audit['pressure_increment_Pa']<1e-6 and audit['fluid_velocity_iteration_change_m_s']<1e-7 and max(audit['IBM_interpolation_residual_m_s'],audit['IBM_inner_residual_m_s'])<1e-6 and audit['opening_density_mismatch_kg_m3']<1e-12:
                    break
                if not joint:
                    if change>1e-3:accelerator=AndersonIteration()
                    state,residual=fan.pressure_iterate();updated,acceleration=accelerator.update(state,residual);fan.set_pressure_iterate(updated);record['pressure_acceleration']=acceleration
                guess=np.where(np.isfinite(candidate),candidate,tin)
            else:raise RuntimeError('Full moving mass/IBM/enthalpy/EOS iteration did not converge')
            if audit['max_native_mass_residual_kg_m3_s']>1e-5 or abs(heat['energy_defect_J'])>1e-9 or eos>1e-9:raise RuntimeError('Moving native mass/heat/EOS check failed before commit')
            sst_audit=None
            if a.sst:
                fluid_faces=fan.fields()[:3]
                k_new,w_new,new_closure,sst_audit=sst.advance(k_sst,w_sst,density,target,fluid_faces,[q[0] for q in transport],interval['old'],interval['new'],graph,dt)
                k_sst,w_sst,nu_t=k_new,w_new,new_closure['nu_t']
                if earsm:
                    tau_ex=new_closure['tau_explicit_correction'];_,tensor_after=fan.nonlinear_stress()
                    if tensor_after['physical_applications']-tensor_before['physical_applications']!=1:raise RuntimeError('Nonlinear stress must advance once per physical interval')
                    sst_audit['native_nonlinear_stress']=tensor_after
                    sst_audit['nonlinear_stress_enabled']=not a.disable_sst_stress and not a.disable_nonlinear_stress
                sst_audit['native_stress']=stress_audit
                sst_audit['momentum_stress_enabled']=not a.disable_sst_stress
                sst_audit['thermal_diffusion']='lagged rho*cp*nu_t/Pr_t on this same physical interval'
            fan.commit();temperature=candidate;density=target.copy();clock=now;u,v,w,p,observed,phase=fan.fields()
            if abs(observed-clock)>1e-12 or abs(phase-angle)>1e-10:raise RuntimeError('Accepted native phase/time differs from moving thermal state')
            history.append(dict(step=step,time_s=clock,dt_s=dt,rotor_angle_rad=phase,coupling_iterations=iteration,heat=heat,EOS_residual_kg_m3=eos,**audit));atomic_json(out/'history.json',history)
            if wet is not None:history[-1]['wet']=record['wet']
            history[-1].update(max_native_face_speed_m_s=max(float(np.max(abs(q))) for q in [u,v,w]),max_fluid_pressure_Pa=float(np.max(abs(p[new[0]>0]))),min_fluid_density_kg_m3=float(density[new[0]>0].min()),max_fluid_temperature_K=float(temperature[0,new[0]>0].max()))
            atomic_json(out/'history.json',history)
            if a.sst:
                history[-1]['EARSM' if earsm else 'SST']=sst_audit;atomic_json(out/'history.json',history)
            if joint:
                history[-1]['joint_projection']=joint_audit;atomic_json(out/'history.json',history)
                np.savez_compressed(out/'joint_reaction_diagnostic.npz',time_s=clock,rotor_angle_rad=phase,algebraic_IBM_multiplier=reaction,native_locations=system.body_locations,pressure_correction_Pa=pressure_correction)
            extra_sst=dict(k_m2_s2=k_sst,omega_s=w_sst,nu_t_m2_s=nu_t,sst_time_s=clock) if a.sst else {}
            if earsm:extra_sst.update(tau_ex_m2_s2=tau_ex)
            if wet is not None:extra_sst.update(wet.commit(clock,out,step))
            np.savez_compressed(out/'phase_checkpoint.npz',**extra_sst,temperature_K=temperature,density_kg_m3=density,phase_volume_m3=new,time_s=clock,rotor_angle_rad=phase,step=step,phase_names=np.array(geometry.names));fan.checkpoint();archive_checkpoint(out,step)
        fan.close();np.savez_compressed(out/'fields.npz',**extra_sst,u=u,v=v,w=w,pressure_Pa=p,temperature_K=temperature,density_kg_m3=density,time_s=clock,rotor_angle_rad=phase,phase_volume_m3=new)
        result=dict(passed=True,steps=a.steps,start_time_s=initial_clock,end_time_s=clock,elapsed_s=time.monotonic()-started,max_native_mass_residual_kg_m3_s=max(h['max_native_mass_residual_kg_m3_s'] for h in history),max_energy_defect_J=max(abs(h['heat']['energy_defect_J']) for h in history),
                    actual_original_rotor=True,full_moving_thermal_geometry=True,temperature_density_feedback=not a.disable_feedback,isothermal=a.isothermal,moving_SST=model=='SST-2003m',moving_EARSM=earsm,turbulence_model=model,restart_supported=True,restart_verified=False,resumed_from_checkpoint=bool(a.resume),
                    realizability_guard_enabled=a.require_realizable,
                    scope='Actual native physical momentum/rotor with simultaneous actual IBM and conservative cut mass, implicit full-material heat/contact and EOS iteration. First-order embedded diffusion closure; not sharp thermal-IBM accuracy. Selected moving SST/EARSM is conservative with lagged stress/thermal coefficients. Full-phase restart and causal stress checks are separate receipts.')
        result.update(joint_pressure_IBM=joint,physical_force_integral_supported=not joint)
        if wet is not None:
            result.update(wet=history[-1]['wet'],net_condensed_kg=wet.cond-wet.evap,
                          wet_scope='Synchronized dilute vapor and latent heat in the native moving CHT iteration. Replenished zero-thickness films, no continuity mass source or VOF evolution.')
        atomic_json(out/'result.json',result);atomic_json(out/'status.json',dict(state='complete',active_solvers=0,**result));print(json.dumps(result,indent=2))
    except BaseException as exc:
        if fan is not None:
            try:
                u,v,w,p,now,angle=fan.fields();np.savez_compressed(out/'unaccepted_trial.npz',u=u,v=v,w=w,pressure_Pa=p,time_s=now,rotor_angle_rad=angle)
            except Exception as capture:atomic_json(out/'capture_error.json',dict(error=str(capture)))
        atomic_json(out/'status.json',dict(state='failed',active_solvers=0,error=str(exc),elapsed_s=time.monotonic()-started));raise
    finally:atomic_json(owner_path,dict(owner,active=False))


if __name__=='__main__':main()
