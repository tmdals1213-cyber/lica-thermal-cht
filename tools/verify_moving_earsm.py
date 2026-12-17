"""Coupled EARSM restart, nonlinear-stress causality, SST and laminar regression."""
from pathlib import Path
import argparse,os,sys,json,struct,shutil
os.environ.update(OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,psutil
from lica_thermal.moving_checkpoint import load_checkpoint,check_components
from lica_thermal.fan_system import load,read_snapshot
from lica_thermal.runner import atomic_json
from lica_thermal.cht import sha


def difference(x,y):return float(np.nanmax(abs(x-y)))


def first_step(run):
    cp=run/'checkpoints/step_000001';audit,state=check_components(cp,cp/'case/state.fld')
    _,_,faces,p,_,_=read_snapshot(cp,cp/'case/state.fld')
    return audit,state,faces,p


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ['reference','replay','nonlinear-off','sst','zero-k','build','output']:p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();proc=psutil.Process();proc.cpu_affinity([4,5]);proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    a.output.mkdir(parents=True,exist_ok=False);checks={};details={};runs=[a.reference,a.replay,a.nonlinear_off,a.sst,a.zero_k]
    checks['all_five_runs_accepted']=all(load(q/'result.json')['passed'] for q in runs)
    ri,si,oi=[load(q/'identity.json') for q in runs[:3]]
    cp=Path(si['resume_checkpoint']);load_checkpoint(cp,a.build,ri['source_sha256'],ri['control'])
    checks['replay_descends_from_reference']=Path(load(cp/'checkpoint.json')['source_run']).resolve()==a.reference.resolve()
    checks['replay_source_build_control_identity']=si['source_sha256']==ri['source_sha256'] and si['control']==ri['control'] and si['native_build']['dll_sha256']==ri['native_build']['dll_sha256']
    with np.load(a.reference/'fields.npz') as ref,np.load(a.replay/'fields.npz') as replay:
        checks['replay_field_set_matches']=set(ref.files)==set(replay.files)
        details['restart_max_absolute_difference']={n:difference(ref[n],replay[n]) for n in ref.files}
        for n in ref.files:checks['bitwise_restart_'+n]=np.array_equal(ref[n],replay[n],equal_nan=True)
    for n in ['fan_coupling_runtime.bin','fan_cut_geometry_restart.bin','fan_density_restart.bin']:
        checks['native_restart_'+n]=(a.reference/'case'/n).read_bytes()==(a.replay/'case'/n).read_bytes()
    wrong=dict(ri['control']);wrong['turbulence_model']='SST-2003m'
    try:load_checkpoint(cp,a.build,ri['source_sha256'],wrong)
    except ValueError:checks['model_switch_on_resume_rejected']=True
    else:checks['model_switch_on_resume_rejected']=False
    broken=a.output/'intentionally_missing_tensor';shutil.copytree(cp,broken)
    with np.load(broken/'phase_checkpoint.npz') as z:state={n:z[n] for n in z.files if n!='tau_ex_m2_s2'}
    np.savez_compressed(broken/'phase_checkpoint.npz',**state)
    try:check_components(broken,broken/'case/state.fld')
    except ValueError as exc:checks['missing_tensor_checkpoint_rejected']='tensor checkpoint missing' in str(exc)
    else:checks['missing_tensor_checkpoint_rejected']=False
    ra,rs,rv,rp=first_step(a.reference);oa,os_,ov,op=first_step(a.nonlinear_off)
    changed={k for k in set(ri['control'])|set(oi['control']) if ri['control'].get(k)!=oi['control'].get(k)}
    checks['causal_comparison_only_nonlinear_force_changed']=changed=={'nonlinear_stress'}
    checks['causal_comparison_same_time_and_geometry']=ra['time_s']==oa['time_s'] and np.array_equal(rs['phase_volume_m3'],os_['phase_volume_m3'])
    checks['causal_comparison_same_flow_source_build']=ri['flow_sha256']==oi['flow_sha256'] and ri['source_sha256']==oi['source_sha256'] and ri['native_build']['dll_sha256']==oi['native_build']['dll_sha256']
    du=max(difference(x,y) for x,y in zip(rv,ov));dp=difference(rp,op);details.update(nonlinear_stress_velocity_change_m_s=du,nonlinear_stress_pressure_change_Pa=dp)
    checks['nonlinear_stress_changes_native_velocity']=du>1e-10;checks['nonlinear_stress_changes_native_pressure']=dp>1e-8
    for label,now,before in [('SST',a.sst,ROOT/'runs/moving_sst_reference_001'),('EARSM_zero_k',a.zero_k,ROOT/'runs/moving_sst_laminar_001')]:
        na,ns,nv,np_=first_step(now);ba,bs,bv,bp=first_step(before)
        checks[label+'_matched_time']=na['time_s']==ba['time_s']
        checks[label+'_native_UVW_P_bitwise_archived']=all(np.array_equal(x,y) for x,y in zip([*nv,np_],[*bv,bp]))
        for name in ['temperature_K','density_kg_m3','phase_volume_m3']:
            checks[label+'_'+name+'_bitwise_archived']=np.array_equal(ns[name],bs[name],equal_nan=True)
        if label=='SST':
            checks['SST_scalars_bitwise_archived']=all(np.array_equal(ns[n],bs[n],equal_nan=True) for n in ['k_m2_s2','omega_s','nu_t_m2_s'])
        else:
            checks['zero_k_viscosity_and_nonlinear_tensor_exact_zero']=np.max(abs(ns['nu_t_m2_s']))==0 and np.max(abs(ns['tau_ex_m2_s2']))==0
    histories=[load(q/'history.json') for q in runs]
    details['max_mass_residual_kg_m3_s']=max(h['max_native_mass_residual_kg_m3_s'] for history in histories for h in history)
    details['max_heat_defect_J']=max(abs(h['heat']['energy_defect_J']) for history in histories for h in history)
    checks['coupled_mass_heat_EOS_checks']=details['max_mass_residual_kg_m3_s']<1e-5 and details['max_heat_defect_J']<1e-9 and all(h['EOS_residual_kg_m3']<1e-9 for history in histories for h in history)
    details['reference_nonrealizable_cells']=[h['EARSM']['accepted_wall']['stress']['nonrealizable_cells'] for h in histories[0]]
    details['reference_min_covariance_eigenvalue_m2_s2']=[h['EARSM']['accepted_wall']['stress']['minimum_covariance_eigenvalue_m2_s2'] for h in histories[0]]
    result=dict(passed=all(checks.values()),checks={k:bool(v) for k,v in checks.items()},details=details,reference=str(a.reference.resolve()),implementation='EARSMko2005-devS-lowMach-v1',accuracy_validated=False,realizability_established=all(n==0 for n in details['reference_nonrealizable_cells']),scope='Short implementation/conservation/restart/causal checks on the actual rotating CHT/EOS path. No model/grid accuracy claim; negative covariance eigenvalues are reported without clipping.',source_sha256=ri['source_sha256'],native_build_sha256=ri['native_build']['dll_sha256'])
    atomic_json(a.output/'result.json',result);print(json.dumps(dict(passed=result['passed'],checks=result['checks'],details=details),indent=2))
    if not result['passed']:raise SystemExit(1)


if __name__=='__main__':main()
