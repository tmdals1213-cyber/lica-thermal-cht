"""Owned serial continuation: split restart and feedback-off causal check.

Waits for one named reference run, then launches only the specified checks.
This is not a completion controller for moving thermal geometry or moving SST.
"""
from pathlib import Path
import argparse,json,os,sys,time,subprocess
os.environ.update(OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import psutil,numpy as np
from lica_thermal.fan_system import load,read_snapshot
from lica_thermal.runner import atomic_json
from lica_thermal.cht import sha


def live(owner,key='runner'):
    try:return abs(psutil.Process(owner[key+'_pid']).create_time()-owner[key+'_create_time'])<.001
    except (psutil.NoSuchProcess,KeyError):return False


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['reference','build','mass-build','flow-initial','replay','feedback-off','output']:p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();a.reference=a.reference.resolve();a.output=a.output.resolve();proc=psutil.Process();cpus=proc.cpu_affinity();proc.cpu_affinity(cpus[4:6] if len(cpus)>5 else cpus[:2]);proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    owner_path=ROOT/'runs/active_physical_verification.json'
    if owner_path.exists() and load(owner_path).get('active') and live(load(owner_path)):raise RuntimeError('Another coupled verification controller is active')
    a.output.mkdir(parents=True,exist_ok=False)
    owner=dict(active=True,role='serial_coupled_restart_and_feedback_checks',runner_pid=proc.pid,runner_create_time=proc.create_time(),run=str(a.output),reference=str(a.reference),cpu_limit=2)
    atomic_json(owner_path,owner);identity=load(a.reference/'identity.json')
    frozen=dict(identity['source_sha256'])
    for name in ['tools/finish_coupled_fan_checks.py','tools/verify_coupled_fan_restart.py']:frozen[name]=sha(ROOT/name)
    atomic_json(a.output/'frozen_sources.json',frozen)
    def assert_sources():
        changed=[n for n,h in frozen.items() if sha(ROOT/n)!=h]
        if changed:raise RuntimeError('Owned verification source changed: '+', '.join(changed))
    def run(stage,arguments):
        assert_sources();atomic_json(a.output/'status.json',dict(state='running',stage=stage,controller_pid=proc.pid))
        with (a.output/(stage+'.log')).open('w',encoding='utf-8') as log:
            subprocess.run([sys.executable,*map(str,arguments)],cwd=ROOT,check=True,stdout=log,stderr=subprocess.STDOUT)
    common=['tools/run_coupled_fan_thermal.py','--build',a.build,'--mass-build',a.mass_build]
    try:
        atomic_json(a.output/'status.json',dict(state='waiting_reference',reference=str(a.reference),controller_pid=proc.pid))
        while True:
            assert_sources();active=load(ROOT/'runs/active_physical_development.json')
            if active.get('active') and live(active):
                if Path(active['run']).resolve()!=a.reference:raise RuntimeError('Unexpected physical solver owns the next stage')
                time.sleep(2);continue
            if not (a.reference/'result.json').exists() or not load(a.reference/'result.json').get('passed'):
                raise RuntimeError('Reference did not complete successfully')
            break
        if (a.output/'STOP_AFTER_STAGE').exists():raise RuntimeError('Requested stop before verification stages')
        checkpoint=a.reference/'checkpoints/step_000001'
        run('restart_replay',common+['--resume',checkpoint,'--output',a.replay,'--steps','1'])
        run('restart_comparison',['tools/verify_coupled_fan_restart.py','--reference',a.reference,'--replay',a.replay,'--build',a.build,'--output',a.output/'restart'])
        if (a.output/'STOP_AFTER_STAGE').exists():raise RuntimeError('Requested stop after restart stage')
        run('feedback_disabled',common+['--flow-restart',a.flow_initial,'--output',a.feedback_off,'--steps','1','--disable-feedback'])
        off=a.feedback_off.resolve();off_result=load(off/'result.json');off_identity=load(off/'identity.json')
        on_identity=load(checkpoint/'identity.json');on_manifest=load(checkpoint/'checkpoint.json')
        _,_,velocity,pressure,_,meta=read_snapshot(checkpoint,checkpoint/'case/state.fld')
        with np.load(checkpoint/'thermal_checkpoint.npz') as s:on_density=s['density'].copy()
        with np.load(off/'fields.npz') as s:
            velocity_change=max(float(np.max(abs(v-s[n]))) for v,n in zip(velocity,['u','v','w']))
            pressure_change=float(np.max(abs(pressure-s['pressure_Pa'])))
            density_change=float(np.max(abs(on_density-s['density_kg_m3'])))
            time_error=abs(float(s['time_s'])-meta['snapshot_time_s']);phase_error=abs(float(s['rotor_angle_rad'])-on_manifest['rotor_angle_rad'])
            constant_density_error=float(np.max(abs(s['density_kg_m3']-load(off/'input.json')['fluid']['rho_kg_m3'])))
        expected=dict(on_identity['control']);expected['feedback']=False
        checks=dict(both_physical_runs_passed=bool(off_result['passed']),same_initial_flow=off_identity['flow_sha256']==on_identity['flow_sha256'],same_sources=off_identity['source_sha256']==on_identity['source_sha256'],same_native_build=off_identity['live_build']['dll_sha256']==on_identity['live_build']['dll_sha256'],only_feedback_switch_changed=off_identity['control']==expected,same_time=time_error<1e-12,same_rotor_phase=phase_error<1e-12,disabled_density_constant=constant_density_error<1e-13,EOS_changes_density=density_change>1e-8,feedback_changes_native_velocity=velocity_change>1e-6,feedback_changes_native_pressure=pressure_change>1e-5)
        causal=dict(passed=all(checks.values()),checks=checks,max_velocity_change_m_s=velocity_change,max_pressure_change_Pa=pressure_change,max_density_change_kg_m3=density_change,time_error_s=time_error,phase_error_rad=phase_error,scope='Same initial actual rotor, physical step and thermal problem, with density feedback switched off. Establishes causal native flow response; not a converged cooling prediction or full moving thermal-domain acceptance.')
        atomic_json(a.output/'feedback_comparison.json',causal)
        if not causal['passed']:raise RuntimeError('Feedback-off causal comparison failed')
        result=dict(passed=True,restart=load(a.output/'restart/result.json'),feedback=causal,full_moving_thermal_geometry=False,moving_SST=False)
        atomic_json(a.output/'result.json',result);atomic_json(a.output/'status.json',dict(state='complete',passed=True,controller_pid=proc.pid))
        print(json.dumps(dict(passed=True,restart=True,feedback=True,full_request_complete=False),indent=2))
    except BaseException as exc:
        atomic_json(a.output/'status.json',dict(state='failed',error=str(exc),controller_pid=proc.pid));raise
    finally:atomic_json(owner_path,dict(owner,active=False))


if __name__=='__main__':main()
