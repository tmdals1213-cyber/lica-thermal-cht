"""Owned serial full moving CHT reference/restart/feedback implementation check.

The controller owns its next child even between jobs. Only its descendants and
the explicitly listed new output paths may use that ownership. Source hashes
remain frozen for the complete sequence; failures stop the sequence visibly.
"""
from pathlib import Path
import os,sys,subprocess,time,json,argparse
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import psutil
from lica_thermal.runner import atomic_json
from lica_thermal.cht import sha
from lica_thermal.fan_system import load


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    for name in ['active_physical_development','active_physical_verification']:
        path=ROOT/'runs'/f'{name}.json'
        if not path.exists():continue
        owner=load(path)
        try:alive=abs(psutil.Process(owner['runner_pid']).create_time()-owner['runner_create_time'])<.001
        except psutil.NoSuchProcess:alive=False
        if owner.get('active') and alive:raise RuntimeError('Another physical owner is active')
    proc=psutil.Process();cpus=proc.cpu_affinity();proc.cpu_affinity(cpus[4:6] if len(cpus)>5 else cpus[:2]);proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
    reference=ROOT/'runs/moving_fan_joint_heated_reference_004';replay=ROOT/'runs/moving_fan_joint_heated_replay_003';off=ROOT/'runs/moving_fan_joint_feedback_off_002'
    if any(q.exists() for q in [reference,replay,off]):raise FileExistsError('Serial sequence outputs must all be new')
    names=set(load(ROOT/'runs/moving_fan_joint_heated_reference_003/frozen_sources.json'))|{'tools/finish_moving_fan_checks.py','tools/launch_moving_fan.py','tools/verify_moving_fan_checks.py'}
    frozen={name:sha(ROOT/name) for name in names};atomic_json(out/'frozen_sources.json',frozen)
    owner_path=ROOT/'runs/active_physical_verification.json'
    owner=dict(active=True,role='serial_full_moving_CHT_checks',runner_pid=proc.pid,runner_create_time=proc.create_time(),run=str(out),child_runs=list(map(str,[reference,replay,off])),cpu_limit=2)
    atomic_json(owner_path,owner);start=time.monotonic();completed=[]
    build=ROOT/'build/moving_fan_joint_003';base=[sys.executable,str(ROOT/'tools/launch_moving_fan.py'),'--build',str(build),'--coupling-iterations','24']
    sequence=[('heated_reference',base+['--flow-restart',str(ROOT/'runs/fan_workflow_002/fin_loaded_mean'),'--output',str(reference),'--steps','2']),
              ('split_replay',base+['--resume',str(reference/'checkpoints/step_000001'),'--output',str(replay),'--steps','1']),
              ('feedback_off',base+['--flow-restart',str(ROOT/'runs/fan_workflow_002/fin_loaded_mean'),'--output',str(off),'--steps','1','--disable-feedback']),
              ('compare',[sys.executable,str(ROOT/'tools/verify_moving_fan_checks.py'),'--build',str(build),'--reference',str(reference),'--replay',str(replay),'--feedback-off',str(off),'--output',str(out/'comparison')])]
    try:
        for stage,command in sequence:
            changed=[n for n,h in frozen.items() if sha(ROOT/n)!=h]
            if changed:raise RuntimeError('Owned source changed: '+str(changed))
            atomic_json(out/'status.json',dict(state='running',stage=stage,completed=completed,elapsed_s=time.monotonic()-start))
            with (out/(stage+'.log')).open('w',encoding='utf-8') as log:
                code=subprocess.run(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT).returncode
            if code:raise RuntimeError(f'Stage {stage} exited {code}; inspect retained stage and child logs')
            completed.append(stage)
        result=load(out/'comparison/result.json');result.update(elapsed_s=time.monotonic()-start,source_sha256=frozen)
        atomic_json(out/'result.json',result);atomic_json(out/'status.json',dict(state='complete',active=False,passed=result['passed'],completed=completed));print(json.dumps(result,indent=2))
    except BaseException as exc:
        atomic_json(out/'status.json',dict(state='failed',active=False,error=str(exc),completed=completed,elapsed_s=time.monotonic()-start));raise
    finally:atomic_json(owner_path,dict(owner,active=False))


if __name__=='__main__':main()
