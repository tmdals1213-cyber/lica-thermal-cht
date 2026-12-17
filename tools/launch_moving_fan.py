"""Launch the native DLL worker with real file handles and recorded exit status.

Native initialization exits occurred without a Python traceback. The isolated
runtime probe later reproduced a fast-fail inside the legacy formatted timestamp;
stream redirection was not the cause. This launcher retains all output and the
exact exit code, and retires ONLY its own stale child owner after a process exit.
It does not mark a failed physical calculation as accepted or retry it silently.
"""
from pathlib import Path
import os, sys, subprocess, json, time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import psutil
from lica_thermal.runner import atomic_json
from lica_thermal.cht import sha


def main():
    args=sys.argv[1:]
    if args and args[0]=='--':args=args[1:]
    if '--output' not in args:raise ValueError('Explicit new output directory required')
    out=Path(args[args.index('--output')+1]);out=(ROOT/out).resolve() if not out.is_absolute() else out.resolve()
    if not out.is_relative_to(ROOT/'runs') or out.exists():raise ValueError('New run directory must be inside this project runs directory')
    proc=psutil.Process();cpus=proc.cpu_affinity();proc.cpu_affinity(cpus[4:6] if len(cpus)>5 else cpus[:2]);proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    env=os.environ.copy();env.update(GFORTRAN_UNBUFFERED_ALL='y',PYTHONFAULTHANDLER='1')
    command=[sys.executable,str(ROOT/'tools/run_moving_fan_cht.py'),*args]
    log_path=out.with_suffix('.log');receipt=out.with_name(out.name+'_process.json')
    if log_path.exists() or receipt.exists():raise FileExistsError('Do not overwrite a previous launch log/receipt')
    started=time.monotonic()
    with log_path.open('w',encoding='utf-8') as log:
        child=subprocess.Popen(command,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
        identity=psutil.Process(child.pid).create_time()
        record=dict(command=command,launcher_pid=proc.pid,launcher_create_time=proc.create_time(),child_pid=child.pid,child_create_time=identity,cpu_affinity=proc.cpu_affinity(),launcher_sha256=sha(Path(__file__)),native_output='real_file_handle',active=True)
        atomic_json(receipt,record);code=child.wait()
    record.update(active=False,returncode=code,elapsed_s=time.monotonic()-started);atomic_json(receipt,record)
    owner_path=ROOT/'runs/active_physical_development.json'
    if owner_path.exists():
        owner=json.loads(owner_path.read_text(encoding='utf-8'))
        if owner.get('runner_pid')==child.pid and abs(owner.get('runner_create_time',0)-identity)<.001:
            atomic_json(owner_path,dict(owner,active=False))
    if code and out.exists() and not (out/'status.json').exists():
        atomic_json(out/'status.json',dict(state='failed',active_solvers=0,error='Native process exited before an accepted step/status; inspect retained log and process receipt',returncode=code))
    print(json.dumps(record,indent=2))
    if code:raise SystemExit(1)


if __name__=='__main__':main()
