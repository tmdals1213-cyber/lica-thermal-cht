"""Check native SST stress causality and the zero-k laminar switch."""
from pathlib import Path
import argparse,json,os,sys
os.environ.update(OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,psutil
from lica_thermal.fan_system import load,read_snapshot
from lica_thermal.moving_checkpoint import check_components
from lica_thermal.runner import atomic_json
from lica_thermal.cht import sha


def first_step(path):
    path=Path(path).resolve();identity=load(path/'identity.json')
    if not load(path/'result.json')['passed']:raise ValueError('Run must pass first')
    check=path/'checkpoints/step_000001';audit,state=check_components(check,check/'case/state.fld')
    _,_,faces,p,_,_=read_snapshot(check,check/'case/state.fld')
    return identity,audit,state,faces,p


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ['reference','stress-off','zero-k','laminar','output']:p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();proc=psutil.Process();proc.cpu_affinity([4,5]);proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS);a.output.mkdir(parents=True,exist_ok=False)
    r=first_step(a.reference);s=first_step(a.stress_off);z=first_step(a.zero_k);l=first_step(a.laminar);checks={};details={}
    same=lambda x,y: x[0]['source_sha256']==y[0]['source_sha256'] and x[0]['native_build']['dll_sha256']==y[0]['native_build']['dll_sha256'] and x[0]['flow_sha256']==y[0]['flow_sha256']
    checks['stress_pair_same_build_sources_initial']=same(r,s)
    changed={k for k in r[0]['control'] if r[0]['control'][k]!=s[0]['control'][k]};checks['only_native_stress_changed']=changed=={'sst_stress'}
    checks['stress_pair_same_time_phase']=r[1]['time_s']==s[1]['time_s'] and r[1]['rotor_angle_rad']==s[1]['rotor_angle_rad']
    du=max(float(np.max(abs(x-y))) for x,y in zip(r[3],s[3]));dp=float(np.max(abs(r[4]-s[4])))
    checks['actual_native_velocity_responds_to_stress']=du>1e-8;checks['actual_native_pressure_responds_to_stress']=dp>1e-6
    details['stress_effect']=dict(max_native_velocity_change_m_s=du,max_native_pressure_change_Pa=dp)
    rh=load(a.reference/'history.json')[0]['SST'];sh=load(a.stress_off/'history.json')[0]['SST']
    checks['native_dynamic_eddy_viscosity_enabled']=rh['native_stress']['max_mu_t_Pa_s']>0 and rh['native_stress']['active']==1
    checks['stress_off_native_viscosity_zero']=sh['native_stress']['max_mu_t_Pa_s']==0
    checks['zero_k_same_native_build_sources_initial']=same(z,l)
    checks['zero_k_same_time_phase']=z[1]['time_s']==l[1]['time_s'] and z[1]['rotor_angle_rad']==l[1]['rotor_angle_rad']
    checks['zero_k_zero_eddy_viscosity']=np.nanmax(abs(z[2]['k_m2_s2']))==0 and np.max(abs(z[2]['nu_t_m2_s']))==0
    differences={name:float(np.nanmax(abs(z[2][name]-l[2][name]))) for name in ['temperature_K','density_kg_m3','phase_volume_m3']}
    differences['velocity_m_s']=max(float(np.max(abs(x-y))) for x,y in zip(z[3],l[3]));differences['pressure_Pa']=float(np.max(abs(z[4]-l[4])))
    limits=dict(temperature_K=2e-10,density_kg_m3=1e-12,phase_volume_m3=1e-20,velocity_m_s=2e-8,pressure_Pa=2e-6)
    checks['zero_k_reproduces_laminar']=all(differences[n]<=v for n,v in limits.items());details['zero_k_laminar_differences']=differences
    result=dict(passed=all(checks.values()),checks={k:bool(v) for k,v in checks.items()},details=details,source_sha256=sha(Path(__file__)),scope='Same-clock first-step causal native stress effect and laminar zero-k switch, not turbulence-model accuracy or cooling-performance verification')
    atomic_json(a.output/'result.json',result);print(json.dumps(result,indent=2))
    if not result['passed']:raise SystemExit(1)


if __name__=='__main__':main()
