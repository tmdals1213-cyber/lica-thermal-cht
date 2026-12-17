"""Acceptance of the improved EARSM's actual coupled trajectory and exact restart."""
from pathlib import Path
import argparse,os,sys,json
os.environ.update(OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,psutil
from lica_thermal.moving_checkpoint import load_checkpoint,check_components
from lica_thermal.fan_system import load,read_snapshot
from lica_thermal.fan_phase_geometry import FanPhaseGeometry
from lica_thermal.fan_thermal_graph import assemble_fan_thermal_graph
from lica_thermal.moving_sst import fluid_centres,fluid_gradient,cell_velocity,wall_distance
from lica_thermal.rans import RANSClosure,validate_stress
from lica_thermal.runner import atomic_json
from lica_thermal.cht import sha


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ['reference','replay','build','output']:p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();proc=psutil.Process();proc.cpu_affinity([4,5]);proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    a.output.mkdir(parents=True,exist_ok=False);checks={};details={};ri=load(a.reference/'identity.json');si=load(a.replay/'identity.json')
    rr=load(a.reference/'result.json');sr=load(a.replay/'result.json');checks['both_runs_accepted']=rr['passed'] and sr['passed']
    checks['selected_2005a_and_strict_guard']=ri['control']['turbulence_model']=='EARSMko2005a' and ri['control']['earsm_implementation']=='EARSMko2005a-devS-lowMach-v1' and ri['control']['require_realizable']
    checks['reference_same_initial_flow_as_original']=ri['flow_sha256']==load(ROOT/'runs/moving_earsm_reference_001/identity.json')['flow_sha256']
    checks['unchanged_native_tensor_build']=ri['native_build']['dll_sha256']==load(ROOT/'build/moving_fan_earsm_001/live_provenance.json')['dll_sha256']
    cp=Path(si['resume_checkpoint']);load_checkpoint(cp,a.build,ri['source_sha256'],ri['control'])
    checks['replay_source_build_controls_identical']=ri['source_sha256']==si['source_sha256'] and ri['control']==si['control'] and ri['native_build']['dll_sha256']==si['native_build']['dll_sha256']
    checks['replay_descends_from_reference']=Path(load(cp/'checkpoint.json')['source_run']).resolve()==a.reference.resolve()
    with np.load(a.reference/'fields.npz') as ref,np.load(a.replay/'fields.npz') as replay:
        checks['same_restart_field_set']=set(ref.files)==set(replay.files)
        details['restart_max_absolute_difference']={n:float(np.nanmax(abs(ref[n]-replay[n]))) for n in ref.files}
        for n in ref.files:checks['restart_bitwise_'+n]=np.array_equal(ref[n],replay[n],equal_nan=True)
    for n in ['fan_coupling_runtime.bin','fan_cut_geometry_restart.bin','fan_density_restart.bin']:
        checks['native_restart_'+n]=(a.reference/'case'/n).read_bytes()==(a.replay/'case'/n).read_bytes()
    for name,change in [('old_model',dict(turbulence_model='EARSMko2005',earsm_implementation='EARSMko2005-devS-lowMach-v1')),('disable_guard',dict(require_realizable=False))]:
        control=dict(ri['control'],**change)
        try:load_checkpoint(cp,a.build,ri['source_sha256'],control)
        except ValueError:checks['resume_rejects_'+name]=True
        else:checks['resume_rejects_'+name]=False
    histories=[load(q/'history.json') for q in [a.reference,a.replay]];initial=load(a.reference/'initial_sst.json')
    checks['initial_stress_realizable']=initial['stress']['nonrealizable_cells']==0
    checks['every_predictor_and_accepted_stress_realizable']=all(h['EARSM'][stage]['stress']['nonrealizable_cells']==0 for history in histories for h in history for stage in ['predictor_wall','accepted_wall'])
    checks['native_tensor_enabled_and_applied_once_per_step']=all(h['EARSM']['nonlinear_stress_enabled'] and h['EARSM']['native_nonlinear_stress']['physical_applications']==i+1 and h['EARSM']['native_nonlinear_stress']['max_dynamic_stress_Pa']>0 for history in histories for i,h in enumerate(history))
    details['accepted_covariance']=[dict(step=h['step'],**h['EARSM']['accepted_wall']['stress']) for h in histories[0]]
    details['maximum_mass_residual_kg_m3_s']=max(h['max_native_mass_residual_kg_m3_s'] for history in histories for h in history)
    details['maximum_heat_defect_J']=max(abs(h['heat']['energy_defect_J']) for history in histories for h in history)
    checks['coupled_mass_heat_EOS_conservation']=details['maximum_mass_residual_kg_m3_s']<1e-5 and details['maximum_heat_defect_J']<1e-9 and all(h['EOS_residual_kg_m3']<1e-9 for history in histories for h in history)
    checks['k_omega_balance']=all(h['EARSM'][n]['relative_balance_defect']<2e-10 for history in histories for h in history for n in ['k','omega'])
    # Independently reconstruct the final tensor from saved accepted native
    # velocities, not from the history's pass flag or a clipped eigenvalue.
    finalcp=a.reference/'checkpoints/step_000002';_,saved=check_components(finalcp,finalcp/'case/state.fld')
    spec,edges,faces,_,_,_=read_snapshot(finalcp,finalcp/'case/state.fld');angle=float(saved['rotor_angle_rad']);geo=FanPhaseGeometry(spec,edges);state=geo.at_angle(angle);state['angle_rad']=angle;state['volume_m3']=saved['phase_volume_m3']
    contacts={tuple(sorted(['base',b['name']])):0. for b in spec['geometry']['heatsink_boxes_mm'] if b['name']!='base'}
    graph=assemble_fan_thermal_graph(geo,state,angle,contacts=contacts);walls=graph['fluid_walls'];centres=fluid_centres(geo,state,walls)
    g,_=fluid_gradient(cell_velocity(faces),geo,state,walls,centres,walls['velocity_m_s']);d=wall_distance(geo,state,walls,centres);active=state['volume_m3'][0]>0
    closure=RANSClosure('EARSMko2005a').evaluate(saved['k_m2_s2'][active],saved['omega_s'][active],d[active],g[active]);audit=validate_stress(closure)
    checks['saved_all_fluid_cells_realizable']=audit['nonrealizable_cells']==0
    checks['saved_nonlinear_tensor_matches_unclipped_equations']=np.array_equal(closure.tau_explicit_correction,saved['tau_ex_m2_s2'][active])
    checks['saved_viscosity_matches_improved_equations']=np.array_equal(closure.nu_implicit,saved['nu_t_m2_s'][active])
    details['final_all_fluid_cells']=dict(active_cells=int(active.sum()),**audit)
    np.savez_compressed(a.output/'final_covariance.npz',active_ijk=np.argwhere(active),eigenvalues=np.linalg.eigvalsh(closure.reynolds_covariance))
    report=dict(passed=all(checks.values()),checks={n:bool(v) for n,v in checks.items()},details=details,implementation='EARSMko2005a-devS-lowMach-v1',source_sha256=ri['source_sha256'],native_build_sha256=ri['native_build']['dll_sha256'],physical_interval_s=rr['end_time_s']-rr['start_time_s'],reference_elapsed_s=rr['elapsed_s'],scope='Two-step physical coupled fan/CHT/EOS with unclipped 3D EARSM correction and strict realizability guard, plus exact split restart. All observed fluid states satisfy the criterion; not a universal proof or engineering accuracy validation.',accuracy_validated=False,universal_realizability_proven=False)
    atomic_json(a.output/'result.json',report);print(json.dumps(dict(passed=report['passed'],checks=report['checks'],details=details),indent=2))
    if not report['passed']:raise SystemExit(1)


if __name__=='__main__':main()
