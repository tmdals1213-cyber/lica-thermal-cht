"""Full moving-phase split restart and matched first-step feedback checks."""
from pathlib import Path
import argparse, os, sys, json, shutil, struct
os.environ.update(OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,psutil
from lica_thermal.fan_system import load,read_snapshot
from lica_thermal.moving_checkpoint import load_checkpoint,check_components
from lica_thermal.runner import atomic_json


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['reference','replay','feedback-off','build','output']:p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();proc=psutil.Process();cpus=proc.cpu_affinity();proc.cpu_affinity(cpus[4:6] if len(cpus)>5 else cpus[:2]);proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    reference=a.reference.resolve();replay=a.replay.resolve();off=a.feedback_off.resolve();out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
    ri,si,oi=[load(q/'identity.json') for q in [reference,replay,off]]
    rr,sr,orr=[load(q/'result.json') for q in [reference,replay,off]]
    if not all(q['passed'] for q in [rr,sr,orr]):raise ValueError('All full moving calculations must pass first')
    checkpoint=Path(si['resume_checkpoint']);manifest=load(checkpoint/'checkpoint.json')
    if Path(manifest['source_run']).resolve()!=reference:raise ValueError('Replay does not descend from the reference')
    load_checkpoint(checkpoint,a.build,ri['source_sha256'],ri['control'])
    if si['source_sha256']!=ri['source_sha256'] or si['control']!=ri['control'] or si['native_build']['dll_sha256']!=ri['native_build']['dll_sha256']:raise ValueError('Replay source/build/controls differ')
    if abs(sr['start_time_s']-manifest['time_s'])>1e-12 or abs(sr['end_time_s']-rr['end_time_s'])>1e-12:raise ValueError('Reference and replay physical clocks differ')
    checks={};differences={};bitwise={}
    tolerance=dict(u=2e-8,v=2e-8,w=2e-8,pressure_Pa=2e-6,temperature_K=2e-10,density_kg_m3=1e-12,time_s=1e-12,rotor_angle_rad=1e-12,phase_volume_m3=1e-20)
    if ri['control'].get('sst'):tolerance.update(k_m2_s2=1e-12,omega_s=1e-4,nu_t_m2_s=1e-14,sst_time_s=1e-12)
    with np.load(reference/'fields.npz') as ref,np.load(replay/'fields.npz') as restored:
        for name,limit in tolerance.items():
            x,y=ref[name],restored[name]
            if x.shape!=y.shape or not np.array_equal(np.isnan(x),np.isnan(y)):raise ValueError('Restart shape/phase occupancy differs')
            difference=float(np.nanmax(abs(x-y)));differences[name]=difference;checks[name]=difference<=limit
            bitwise[name]=bool(np.array_equal(x,y,equal_nan=True))
    ref_runtime=(reference/'case/fan_coupling_runtime.bin').read_bytes();replay_runtime=(replay/'case/fan_coupling_runtime.bin').read_bytes()
    checks['native_geometry_history_equal']=ref_runtime[64:]==replay_runtime[64:]
    checks['native_adaptive_clock_equal']=struct.unpack_from('<3dq',ref_runtime,32)==struct.unpack_from('<3dq',replay_runtime,32)
    checks['native_accepted_volume_equal']=(reference/'case/fan_cut_geometry_restart.bin').read_bytes()==(replay/'case/fan_cut_geometry_restart.bin').read_bytes()
    bad=dict(ri['control']);bad['dt_limit_s']*=.5
    try:load_checkpoint(checkpoint,a.build,ri['source_sha256'],bad)
    except ValueError:checks['changed_controls_rejected']=True
    else:checks['changed_controls_rejected']=False
    bad=dict(ri['source_sha256']);bad[next(iter(bad))]='0'*64
    try:load_checkpoint(checkpoint,a.build,bad,ri['control'])
    except ValueError:checks['changed_source_rejected']=True
    else:checks['changed_source_rejected']=False
    broken=out/'intentionally_mismatched_clock';shutil.copytree(checkpoint,broken)
    with np.load(broken/'phase_checkpoint.npz') as data:state={n:data[n].copy() for n in data.files}
    state['time_s']+=.001;np.savez_compressed(broken/'phase_checkpoint.npz',**state)
    try:check_components(broken,broken/'case/state.fld')
    except ValueError as exc:checks['mismatched_clocks_rejected']='clocks differ' in str(exc)
    else:checks['mismatched_clocks_rejected']=False
    try:load_checkpoint(broken,a.build,ri['source_sha256'],ri['control'])
    except ValueError as exc:checks['changed_bytes_rejected']='integrity differs' in str(exc)
    else:checks['changed_bytes_rejected']=False
    if ri['control'].get('sst'):
        with np.load(broken/'phase_checkpoint.npz') as data:bad_state={n:data[n].copy() for n in data.files}
        bad_state['time_s']-=.001;bad_state['sst_time_s']+=.001;np.savez_compressed(broken/'phase_checkpoint.npz',**bad_state)
        try:check_components(broken,broken/'case/state.fld')
        except ValueError as exc:checks['SST_clock_mismatch_rejected']='SST and native clocks differ' in str(exc)
        else:checks['SST_clock_mismatch_rejected']=False
        bad_state['sst_time_s']-=.001
        bad_state['k_m2_s2'][bad_state['phase_volume_m3'][0]>0]=-1.
        np.savez_compressed(broken/'phase_checkpoint.npz',**bad_state)
        try:check_components(broken,broken/'case/state.fld')
        except ValueError as exc:checks['negative_SST_checkpoint_rejected']='Nonpositive SST restart' in str(exc)
        else:checks['negative_SST_checkpoint_rejected']=False
        checks['SST_fields_bitwise_restarted']=all(bitwise[n] for n in ['k_m2_s2','omega_s','nu_t_m2_s','sst_time_s'])
    restart=dict(passed=all(checks.values()),checks=checks,max_absolute_differences=differences,bitwise_equal=bitwise,tolerances=tolerance)
    # Compare matched FIRST physical steps. A later adaptive dt may legitimately
    # change after feedback has changed the flow and cannot be silently aligned.
    ref1=reference/'checkpoints/step_000001';off1=off/'checkpoints/step_000001'
    ra,rt=check_components(ref1,ref1/'case/state.fld');oa,ot=check_components(off1,off1/'case/state.fld')
    _,_,rv,rp,_,_=read_snapshot(ref1,ref1/'case/state.fld');_,_,ov,op,_,_=read_snapshot(off1,off1/'case/state.fld')
    changed={k for k in set(ri['control'])|set(oi['control']) if ri['control'].get(k)!=oi['control'].get(k)}
    delta_u=max(float(np.max(abs(x-y))) for x,y in zip(rv,ov));delta_p=float(np.max(abs(rp-op)));delta_rho=float(np.max(abs(rt['density_kg_m3']-ot['density_kg_m3'])))
    rho_ref=load(ref1/'input.json')['fluid']['rho_kg_m3']
    feedback_checks=dict(same_initial_flow=ri['flow_sha256']==oi['flow_sha256'],same_sources=ri['source_sha256']==oi['source_sha256'],same_build=ri['native_build']['dll_sha256']==oi['native_build']['dll_sha256'],only_feedback_changed=changed=={'feedback'},same_time=abs(ra['time_s']-oa['time_s'])<1e-12,same_phase=abs(ra['rotor_angle_rad']-oa['rotor_angle_rad'])<1e-12,disabled_density_constant=float(np.max(abs(ot['density_kg_m3']-rho_ref)))<1e-13,EOS_changes_density=delta_rho>1e-7,feedback_changes_actual_native_velocity=delta_u>1e-5,feedback_changes_actual_native_pressure=delta_p>1e-3)
    feedback=dict(passed=all(feedback_checks.values()),checks=feedback_checks,max_velocity_change_m_s=delta_u,max_pressure_change_Pa=delta_p,max_density_change_kg_m3=delta_rho,time_s=ra['time_s'])
    result=dict(passed=restart['passed'] and feedback['passed'],restart=restart,feedback=feedback,reference=str(reference),replay=str(replay),feedback_off=str(off),full_moving_material_geometry=True,moving_SST=bool(ri['control'].get('sst')),scope='Actual rotating native momentum and simultaneous IBM/cut mass with full-phase enthalpy/EOS. Source-identified physical split restart and matched first-step causal feedback; first-order embedded thermal closure, not an accuracy/cooling performance certificate.')
    atomic_json(out/'result.json',result);print(json.dumps(result,indent=2))
    if not result['passed']:raise SystemExit(1)


if __name__=='__main__':main()
