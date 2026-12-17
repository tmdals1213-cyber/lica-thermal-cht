"""Owned serial EARSM checks; no duplicate launches or automatic failed-run retry."""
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
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--reference',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    proc=psutil.Process();proc.cpu_affinity([4,5]);proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    reference=a.reference.resolve();out=a.output.resolve();identity=load(reference/'identity.json');build=ROOT/'build/moving_fan_earsm_001'
    if identity['native_build']['dll_sha256']!=load(build/'live_provenance.json')['dll_sha256'] or identity['control']['turbulence_model']!='EARSMko2005':raise ValueError('Expected selected EARSM reference')
    owner_path=ROOT/'runs/active_physical_verification.json';old=load(owner_path)
    if old.get('active') and alive(old):raise RuntimeError('Another controller owns verification')
    development=load(ROOT/'runs/active_physical_development.json')
    if development.get('active') and alive(development) and Path(development['run']).resolve()!=reference:raise RuntimeError('Another physical calculation is running')
    runs={n:ROOT/'runs'/('moving_earsm_'+n+'_001') for n in ['replay','nonlinear_off','sst','zero_k']}
    if any(q.exists() or q.with_suffix('.log').exists() for q in runs.values()):raise FileExistsError('Every output must be new')
    out.mkdir(parents=True,exist_ok=False);frozen=dict(identity['source_sha256'])
    for n in ['tools/finish_moving_earsm_checks.py','tools/launch_moving_fan.py','tools/verify_moving_earsm.py']:frozen[n]=sha(ROOT/n)
    atomic_json(out/'frozen_sources.json',frozen)
    owner=dict(active=True,role='serial_full_moving_CHT_checks',scenario='moving_EARSM',runner_pid=proc.pid,runner_create_time=proc.create_time(),run=str(out),child_runs=list(map(str,runs.values())),reference=str(reference),cpu_limit=2);atomic_json(owner_path,owner)
    start=time.monotonic();completed=[]
    def audit_sources():
        changed=[n for n,h in frozen.items() if sha(ROOT/n)!=h]
        if changed:raise RuntimeError('Owned source changed: '+str(changed))
    try:
        while development.get('active') and alive(development):
            audit_sources();atomic_json(out/'status.json',dict(state='waiting_reference',active=True,completed=completed,elapsed_s=time.monotonic()-start));time.sleep(5)
        if not (reference/'result.json').exists() or not load(reference/'result.json')['passed']:raise RuntimeError('Reference failed; inspect retained status/log')
        completed.append('reference')
        base=[sys.executable,str(ROOT/'tools/launch_moving_fan.py'),'--build',str(build),'--coupling-iterations','24','--steps','1']
        initial=['--flow-restart',str(ROOT/'runs/fan_workflow_002/fin_loaded_mean')]
        sequence=[('replay',base+['--resume',str(reference/'checkpoints/step_000001'),'--output',str(runs['replay']),'--turbulence-model','EARSMko2005']),
                  ('nonlinear_off',base+initial+['--output',str(runs['nonlinear_off']),'--turbulence-model','EARSMko2005','--disable-nonlinear-stress']),
                  ('sst',base+initial+['--output',str(runs['sst']),'--turbulence-model','SST-2003m']),
                  ('zero_k',base+initial+['--output',str(runs['zero_k']),'--turbulence-model','EARSMko2005','--sst-initial-k','0','--sst-inflow-k','0']),
                  ('comparison',[sys.executable,str(ROOT/'tools/verify_moving_earsm.py'),'--build',str(build),'--reference',str(reference),'--replay',str(runs['replay']),'--nonlinear-off',str(runs['nonlinear_off']),'--sst',str(runs['sst']),'--zero-k',str(runs['zero_k']),'--output',str(out/'comparison')])]
        for stage,command in sequence:
            audit_sources();atomic_json(out/'status.json',dict(state='running',active=True,stage=stage,completed=completed,elapsed_s=time.monotonic()-start))
            with (out/(stage+'.log')).open('w',encoding='utf-8') as log:subprocess.run(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
            completed.append(stage)
        audit_sources();result=load(out/'comparison/result.json');atomic_json(out/'result.json',dict(result,elapsed_s=time.monotonic()-start,completed=completed));atomic_json(out/'status.json',dict(state='complete',active=False,completed=completed,elapsed_s=time.monotonic()-start));print(json.dumps(dict(passed=result['passed'],completed=completed,details=result['details']),indent=2))
    except BaseException as exc:
        atomic_json(out/'status.json',dict(state='failed',active=False,completed=completed,error=str(exc),elapsed_s=time.monotonic()-start));raise
    finally:atomic_json(owner_path,dict(owner,active=False))


if __name__=='__main__':main()
