"""Owned two-CPU improved-EARSM physical reference and split restart checks."""
from pathlib import Path
import argparse,sys,json,subprocess,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import psutil
from lica_thermal.fan_system import load
from lica_thermal.runner import atomic_json
from lica_thermal.cht import sha


def alive(owner):
    if not owner.get('runner_pid') or owner.get('runner_create_time') is None:return False
    try:return abs(psutil.Process(owner['runner_pid']).create_time()-owner['runner_create_time'])<.001
    except psutil.NoSuchProcess:return False


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    proc=psutil.Process();proc.cpu_affinity([4,5]);proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    for name in ['active_physical_development','active_physical_verification']:
        owner=load(ROOT/'runs'/f'{name}.json')
        if owner.get('active') and alive(owner):raise RuntimeError('Another physical controller/calculation owns launch')
    out=a.output.resolve();out.mkdir(parents=True,exist_ok=False);build=ROOT/'build/moving_fan_earsm_001'
    runs={n:ROOT/'runs'/('moving_earsm_3d_'+n+'_001') for n in ['reference','replay']}
    if any(q.exists() or q.with_suffix('.log').exists() for q in runs.values()):raise FileExistsError('New outputs required; no automatic retry')
    frozen={n:sha(ROOT/n) for n in load(ROOT/'runs/moving_earsm_reference_001/identity.json')['source_sha256']}
    for n in ['tools/run_earsm_3d_checks.py','tools/launch_moving_fan.py','tools/verify_moving_earsm_3d.py']:frozen[n]=sha(ROOT/n)
    atomic_json(out/'frozen_sources.json',frozen);owner_path=ROOT/'runs/active_physical_verification.json'
    owner=dict(active=True,role='serial_full_moving_CHT_checks',scenario='EARSMko2005a',runner_pid=proc.pid,runner_create_time=proc.create_time(),run=str(out),child_runs=list(map(str,runs.values())),cpu_limit=2);atomic_json(owner_path,owner)
    started=time.monotonic();completed=[]
    base=[sys.executable,str(ROOT/'tools/launch_moving_fan.py'),'--build',str(build),'--coupling-iterations','24','--turbulence-model','EARSMko2005a','--require-realizable']
    sequence=[('reference',base+['--flow-restart',str(ROOT/'runs/fan_workflow_002/fin_loaded_mean'),'--output',str(runs['reference']),'--steps','2']),
              ('replay',base+['--resume',str(runs['reference']/'checkpoints/step_000001'),'--output',str(runs['replay']),'--steps','1']),
              ('comparison',[sys.executable,str(ROOT/'tools/verify_moving_earsm_3d.py'),'--build',str(build),'--reference',str(runs['reference']),'--replay',str(runs['replay']),'--output',str(out/'comparison')])]
    try:
        for stage,command in sequence:
            if any(sha(ROOT/n)!=h for n,h in frozen.items()):raise RuntimeError('Owned source changed')
            atomic_json(out/'status.json',dict(active=True,state='running',stage=stage,completed=completed,elapsed_s=time.monotonic()-started))
            with (out/(stage+'.log')).open('w',encoding='utf-8') as log:subprocess.run(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
            completed.append(stage)
        report=load(out/'comparison/result.json');atomic_json(out/'result.json',dict(report,completed=completed,elapsed_s=time.monotonic()-started));atomic_json(out/'status.json',dict(active=False,state='complete',completed=completed,elapsed_s=time.monotonic()-started));print(json.dumps(dict(passed=report['passed'],details=report['details']),indent=2))
    except BaseException as exc:atomic_json(out/'status.json',dict(active=False,state='failed',completed=completed,error=str(exc),elapsed_s=time.monotonic()-started));raise
    finally:atomic_json(owner_path,dict(owner,active=False))


if __name__=='__main__':main()
