"""Owned serial execution of the two prepared heatsink application conditions."""
from pathlib import Path
import argparse, json, os, subprocess, sys, time
os.environ.update(OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import psutil
from lica_thermal.runner import atomic_json
from lica_thermal.cht import sha
from run_lowmach_cht import SOURCES


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--study',type=Path,default=ROOT/'runs/heatsink_application_001');args=parser.parse_args()
    study=args.study.resolve()
    if not study.is_relative_to(ROOT/'runs'):raise ValueError('Study must be inside this project runs directory')
    plan=json.loads((study/'plan.json').read_text())
    for file in (ROOT/'runs').glob('active*.json'):
        d=json.loads(file.read_text())
        if not d.get('active'): continue
        try: alive=abs(psutil.Process(d['runner_pid']).create_time()-d['runner_create_time'])<.001
        except psutil.NoSuchProcess: alive=False
        if alive: raise RuntimeError(f'An active project owner exists: {file}')
    proc=psutil.Process(); cpus=proc.cpu_affinity()
    proc.cpu_affinity(cpus[4:6] if len(cpus)>5 else cpus[:2]);proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    frozen={p:sha(ROOT/p) for p in SOURCES+['lica_thermal/case_input.py','tools/run_cht_case.py','tools/run_heatsink_application.py']}
    if (study/'frozen_sources.json').exists():raise FileExistsError('Use a new study; never overwrite an earlier execution')
    atomic_json(study/'frozen_sources.json',frozen)
    owner=dict(active=True,role='serial_heatsink_application',runner_pid=proc.pid,
        runner_create_time=proc.create_time(),run=str(study),cpu_affinity=proc.cpu_affinity(),cpu_limit=2,
        child_runs=[v['run'] for v in plan['variants']])
    ownerfile=ROOT/'runs/active_thermal_application.json';atomic_json(ownerfile,owner)
    started=time.monotonic();completed=[]
    atomic_json(study/'resources.json',dict(cpu_affinity=proc.cpu_affinity(),cpu_percent=psutil.cpu_percent(interval=1),
        free_RAM_GiB=psutil.virtual_memory().available/2**30,priority='below_normal',other_jobs_untouched=True))
    try:
        for v in plan['variants']:
            changed=[p for p,h in frozen.items() if sha(ROOT/p)!=h]
            if changed:raise RuntimeError('Frozen sources changed: '+str(changed))
            command=[sys.executable,str(ROOT/'tools/run_cht_case.py'),'run','--prepared',v['prepared'],'--output',v['run']]
            atomic_json(study/'status.json',dict(state='running',active_solvers=1,current=v['name'],completed=completed))
            with (study/f"{v['name']}.log").open('x',encoding='utf-8') as log:
                child=subprocess.Popen(command,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
                receipt=dict(command=command,pid=child.pid,create_time=psutil.Process(child.pid).create_time(),active=True)
                atomic_json(study/f"{v['name']}_process.json",receipt)
                code=child.wait()
                atomic_json(study/f"{v['name']}_process.json",dict(receipt,active=False,returncode=code))
            if code:raise RuntimeError(f"{v['name']} exited with code {code}; retained log, no automatic retry")
            r=json.loads((Path(v['run'])/'result.json').read_text())
            if not r['passed']:raise RuntimeError(f"{v['name']} did not meet unchanged convergence/balance criteria")
            completed.append(v['name'])
            print(json.dumps(dict(completed=v['name'],elapsed_s=r['elapsed_s'],outer_iterations=r['outer_iterations'])),flush=True)
        changed=[p for p,h in frozen.items() if sha(ROOT/p)!=h]
        if changed:raise RuntimeError('Frozen sources changed: '+str(changed))
        atomic_json(study/'status.json',dict(state='calculations_complete',active_solvers=0,completed=completed,
            elapsed_s=time.monotonic()-started,postprocessing='pending'))
    except BaseException as exc:
        atomic_json(study/'status.json',dict(state='failed',active_solvers=0,completed=completed,error=str(exc)))
        raise
    finally:atomic_json(ownerfile,dict(owner,active=False))


if __name__=='__main__':main()
