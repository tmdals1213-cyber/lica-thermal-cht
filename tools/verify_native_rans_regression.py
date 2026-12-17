"""Rebuild current native kernels and replay a saved perturbed transient.

This checks that the current solver extensions preserve an established
native periodic-channel trajectory. It is not an inlet/outlet momentum test.
"""
from pathlib import Path
import argparse,hashlib,json,os,subprocess,sys,time
os.environ.update(OMP_NUM_THREADS='2',OMP_DYNAMIC='FALSE',OMP_STACKSIZE='32M',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from lica_thermal.runner import atomic_json
from run_native_rans_channel import build


def main():
    import psutil
    proc=psutil.Process();proc.cpu_affinity(proc.cpu_affinity()[:2])
    if os.name=='nt':proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,required=True);p.add_argument('--compiler',required=True)
    p.add_argument('--baseline-case',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    active_file=ROOT/'runs/active_run.json'
    if active_file.exists():
        owner=json.loads(active_file.read_text())
        if owner.get('active') and owner.get('runner_pid'):
            try:
                other=psutil.Process(owner['runner_pid'])
                if abs(other.create_time()-owner['runner_create_time'])<1e-3:raise RuntimeError('Another native runner is active')
            except psutil.NoSuchProcess:pass
    out=a.output.resolve();out.mkdir(parents=True,exist_ok=False);baseline=a.baseline_case.resolve();case=out/'case';case.mkdir()
    config=json.loads((baseline/'case.json').read_text())
    if 'perturbed' not in config['initialization']:raise ValueError('Use a saved transient from a perturbed profile')
    max_half=(config['checkpoint_build_layout'][1]-1)//2
    owner={'active':True,'run':str(out),'runner_pid':os.getpid(),'runner_create_time':proc.create_time()};atomic_json(active_file,owner)
    env=os.environ.copy();env['PATH']=str(Path(a.compiler).parent)+os.pathsep+env.get('PATH','');start=time.perf_counter()
    try:
        atomic_json(out/'status.json',{'state':'building','active_solvers':0,'cpu_limit':2})
        exe=build(a.source,a.compiler,out/'build',env,max_half)
        for name in ('grid.dat','initial.dat','benchmark.in','case.json'):(case/name).write_bytes((baseline/name).read_bytes())
        atomic_json(out/'status.json',{'state':'running','active_solvers':1,'cpu_limit':2})
        with (case/'solver.log').open('w') as log:
            with subprocess.Popen([str(exe)],cwd=case,env=env,stdout=log,stderr=subprocess.STDOUT) as child:
                atomic_json(active_file,{**owner,'solver_pid':child.pid})
                try:code=child.wait(timeout=180)
                except subprocess.TimeoutExpired:
                    (case/'STOP_AFTER_STEP').write_text('Regression watchdog reached; save checkpoint.\n')
                    try:child.wait(timeout=30)
                    except subprocess.TimeoutExpired:child.kill();child.wait()
                    raise RuntimeError('Regression watchdog reached; saved checkpoint is not accepted evidence')
                if code:raise subprocess.CalledProcessError(code,str(exe))
        current=np.loadtxt(case/'rans_profile.csv',delimiter=',',skiprows=1);expected=np.loadtxt(baseline/'rans_profile.csv',delimiter=',',skiprows=1)
        error=float(abs(current-expected).max());equal=(case/'rans_checkpoint.bin').read_bytes()==(baseline/'rans_checkpoint.bin').read_bytes()
        report={'passed':error==0 and equal,'maximum_profile_difference':error,'checkpoint_binary_identical':equal,
            'baseline_case':str(baseline),'baseline_checkpoint_sha256':hashlib.sha256((baseline/'rans_checkpoint.bin').read_bytes()).hexdigest(),
            'current_executable_sha256':hashlib.sha256(exe.read_bytes()).hexdigest(),'elapsed_s':time.perf_counter()-start,
            'scope':'Current native kernel and open-boundary extensions preserve the saved periodic-channel transient; no inlet/outlet momentum claim.'}
        atomic_json(out/'status.json',{'state':'complete' if report['passed'] else 'failed','active_solvers':0,**report})
        atomic_json(ROOT/'verification/native_rans_regression.json',report);print(json.dumps(report))
        if not report['passed']:raise RuntimeError('Native transient changed; do not inherit old acceptance evidence')
    except BaseException as exc:
        if json.loads((out/'status.json').read_text()).get('state') not in ('complete','failed'):
            atomic_json(out/'status.json',{'state':'failed','active_solvers':0,'error':str(exc)})
        raise
    finally:atomic_json(active_file,{**owner,'active':False,'solver_pid':None})


if __name__=='__main__':main()
