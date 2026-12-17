"""Check the unchanged all-fluid LICA call after masked pressure API extension."""
from pathlib import Path
import argparse,json,os,sys,subprocess,time,shutil
os.environ.update(OMP_NUM_THREADS='2',OMP_DYNAMIC='FALSE',OMP_STACKSIZE='32M',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import psutil
from run_native_open_sst import build
from lica_thermal.runner import atomic_json
from lica_thermal.cht import load,sha


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,required=True);p.add_argument('--compiler',required=True)
    p.add_argument('--reference',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    proc=psutil.Process();proc.cpu_affinity(proc.cpu_affinity()[:2])
    if os.name=='nt':proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    for name in ('active_run.json','active_entrance_verification.json','active_matched_bulk.json'):
        owner=load(ROOT/'runs'/name)
        if owner.get('active'):
            try:q=psutil.Process(owner['runner_pid'])
            except psutil.NoSuchProcess:continue
            if abs(q.create_time()-owner['runner_create_time'])<.001:raise RuntimeError('Another owned runner is active')
    out=a.output.resolve();out.mkdir(parents=True,exist_ok=False);active=ROOT/'runs/active_run.json'
    owner=dict(active=True,run=str(out),runner_pid=proc.pid,runner_create_time=proc.create_time())
    atomic_json(active,owner);start=time.monotonic();env=os.environ.copy();env['PATH']=str(Path(a.compiler).parent)+os.pathsep+env.get('PATH','')
    try:
        grid=(a.reference/'grid.dat').read_text().splitlines()[0].split();nx,ny,nz=[int(s)-1 for s in grid]
        if nz!=4:raise ValueError('Original native build currently requires Nz=4')
        exe=build(a.source.resolve(),a.compiler,out/'build',env,nx,ny//2)
        case=out/'case';case.mkdir();inputs=['grid.dat','inlet.dat','turbulence_inlet.dat','outlet_turbulence.dat','run_control.in','convergence_scales.in','benchmark.in']
        for name in inputs:shutil.copy2(a.reference/name,case/name)
        # Do not copy old checkpoints or case/source provenance into this build.
        atomic_json(out/'command.json',dict(executable=str(exe),cwd=str(case),reference=str(a.reference.resolve()),
            input_sha256={n:sha(case/n) for n in inputs},cpu_limit=2,priority='below_normal'))
        with (case/'solver.log').open('w') as log,subprocess.Popen([str(exe)],cwd=case,env=env,stdout=log,stderr=subprocess.STDOUT) as child:
            atomic_json(active,dict(owner,solver_pid=child.pid))
            try:code=child.wait(timeout=120)
            except subprocess.TimeoutExpired:
                child.kill();child.wait();raise
            if code:raise RuntimeError(f'Native smoke exited {code}')
        original=np.loadtxt(a.reference/'open_sst_fields.csv',delimiter=',',skiprows=1)
        current=np.loadtxt(case/'open_sst_fields.csv',delimiter=',',skiprows=1)
        error=float(abs(current-original).max());same=bool(np.array_equal(current,original))
        completion=(case/'completion.dat').read_text().split()
        report=dict(passed=bool(error<1e-12 and int(completion[1])==12 and float(completion[3])<1e-7),
            steps=int(completion[1]),fields_bit_identical=same,max_field_difference=error,max_divergence_1_s=float(completion[3]),
            reference=str(a.reference.resolve()),elapsed_s=time.monotonic()-start,
            build_provenance_sha256=sha(out/'build/provenance.json'),scope='12-step original LICA/SST all-fluid ABI regression only; does not enable finite-fin momentum or SST wall integration')
        atomic_json(out/'result.json',report);atomic_json(ROOT/'verification/masked_native_abi.json',report);print(json.dumps(report,indent=2))
        atomic_json(out/'status.json',dict(state='complete' if report['passed'] else 'failed',passed=report['passed'],active_solvers=0))
        if not report['passed']:raise RuntimeError('Native unmasked ABI regression failed')
    except BaseException as exc:
        atomic_json(out/'status.json',dict(state='failed',active_solvers=0,error=str(exc)));raise
    finally:atomic_json(active,dict(owner,active=False,solver_pid=None))


if __name__=='__main__':main()
