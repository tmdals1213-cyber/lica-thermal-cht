"""Owned serial SST reference/replay/feedback/stress/zero-k implementation checks."""
from pathlib import Path
import argparse,os,sys,json,subprocess,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import psutil
from lica_thermal.fan_system import load
from lica_thermal.runner import atomic_json
from lica_thermal.cht import sha


def alive(owner):
    pid=owner.get('runner_pid');created=owner.get('runner_create_time')
    if not pid or created is None:return False
    try:return abs(psutil.Process(pid).create_time()-created)<.001
    except psutil.NoSuchProcess:return False


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--reference',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    proc=psutil.Process();proc.cpu_affinity([4,5]);proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    reference=a.reference.resolve();out=a.output.resolve();identity=load(reference/'identity.json');build=ROOT/'build/moving_fan_sst_001'
    if identity['native_build']['dll_sha256']!=load(build/'live_provenance.json')['dll_sha256'] or not identity['control'].get('sst'):raise ValueError('Expected native SST reference')
    owner_path=ROOT/'runs/active_physical_verification.json';old=load(owner_path)
    if old.get('active') and alive(old):raise RuntimeError('Another serial controller owns verification')
    development=load(ROOT/'runs/active_physical_development.json')
    if development.get('active') and alive(development) and Path(development['run']).resolve()!=reference:raise RuntimeError('Another physical calculation is running')
    names={'replay':'moving_sst_replay_001','feedback_off':'moving_sst_feedback_off_001','stress_off':'moving_sst_stress_off_001','zero_k':'moving_sst_zero_k_001','laminar':'moving_sst_laminar_001'}
    runs={n:ROOT/'runs'/v for n,v in names.items()}
    if any(q.exists() or q.with_suffix('.log').exists() for q in runs.values()):raise FileExistsError('Every serial output must be new')
    out.mkdir(parents=True,exist_ok=False);frozen=dict(identity['source_sha256'])
    for n in ['tools/finish_moving_sst_checks.py','tools/launch_moving_fan.py','tools/verify_moving_fan_checks.py','tools/verify_moving_sst_effect.py']:frozen[n]=sha(ROOT/n)
    atomic_json(out/'frozen_sources.json',frozen)
    owner=dict(active=True,role='serial_full_moving_CHT_checks',scenario='moving_SST',runner_pid=proc.pid,runner_create_time=proc.create_time(),run=str(out),child_runs=list(map(str,runs.values())),reference=str(reference),cpu_limit=2);atomic_json(owner_path,owner)
    start=time.monotonic();completed=[]
    def audit_sources():
        changed=[n for n,h in frozen.items() if sha(ROOT/n)!=h]
        if changed:raise RuntimeError('Owned source changed: '+str(changed))
    try:
        # The already-running reference is identified by both PID and creation
        # time. It is not relaunched, terminated or treated as a new child.
        while development.get('active') and alive(development):
            audit_sources();atomic_json(out/'status.json',dict(state='waiting_reference',active=True,completed=completed,elapsed_s=time.monotonic()-start));time.sleep(5)
        if not (reference/'result.json').exists() or not load(reference/'result.json')['passed']:raise RuntimeError('Reference did not pass; inspect its retained status/log')
        completed.append('reference')
        base=[sys.executable,str(ROOT/'tools/launch_moving_fan.py'),'--build',str(build),'--coupling-iterations','24','--steps','1']
        initial=['--flow-restart',str(ROOT/'runs/fan_workflow_002/fin_loaded_mean')]
        sequence=[('replay',base+['--resume',str(reference/'checkpoints/step_000001'),'--output',str(runs['replay']),'--sst']),
                  ('feedback_off',base+initial+['--output',str(runs['feedback_off']),'--sst','--disable-feedback']),
                  ('restart_feedback_compare',[sys.executable,str(ROOT/'tools/verify_moving_fan_checks.py'),'--build',str(build),'--reference',str(reference),'--replay',str(runs['replay']),'--feedback-off',str(runs['feedback_off']),'--output',str(out/'restart_feedback')]),
                  ('stress_off',base+initial+['--output',str(runs['stress_off']),'--sst','--disable-sst-stress']),
                  ('zero_k',base+initial+['--output',str(runs['zero_k']),'--sst','--sst-initial-k','0','--sst-inflow-k','0']),
                  ('laminar',base+initial+['--output',str(runs['laminar'])]),
                  ('native_stress_compare',[sys.executable,str(ROOT/'tools/verify_moving_sst_effect.py'),'--reference',str(reference),'--stress-off',str(runs['stress_off']),'--zero-k',str(runs['zero_k']),'--laminar',str(runs['laminar']),'--output',str(out/'native_stress')])]
        for stage,command in sequence:
            audit_sources();atomic_json(out/'status.json',dict(state='running',active=True,stage=stage,completed=completed,elapsed_s=time.monotonic()-start))
            with (out/(stage+'.log')).open('w',encoding='utf-8') as log:code=subprocess.run(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT).returncode
            if code:raise RuntimeError(f'Stage {stage} exited {code}; inspect retained log/status')
            completed.append(stage)
        audit_sources();rf=load(out/'restart_feedback/result.json');stress=load(out/'native_stress/result.json')
        result=dict(passed=rf['passed'] and stress['passed'],reference=str(reference),runs={n:str(q) for n,q in runs.items()},restart_feedback=rf,native_stress=stress,source_sha256=frozen,elapsed_s=time.monotonic()-start,scope='Short actual rotating native SST/mass/CHT/EOS implementation checks, not model/grid accuracy or settled cooling prediction')
        atomic_json(out/'result.json',result);atomic_json(out/'status.json',dict(state='complete',active=False,passed=result['passed'],completed=completed,elapsed_s=time.monotonic()-start));print(json.dumps({'passed':result['passed'],'elapsed_s':result['elapsed_s'],'completed':completed},indent=2))
    except BaseException as exc:atomic_json(out/'status.json',dict(state='failed',active=False,error=str(exc),completed=completed,elapsed_s=time.monotonic()-start));raise
    finally:atomic_json(owner_path,dict(owner,active=False))


if __name__=='__main__':main()
