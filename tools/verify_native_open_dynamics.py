"""Native open-channel compatible transient, timestep and pressure restart checks."""
from pathlib import Path
import argparse,hashlib,json,os,subprocess,sys,time
os.environ.update(OMP_NUM_THREADS='2',OMP_DYNAMIC='FALSE',OMP_STACKSIZE='32M',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from lica_thermal.runner import atomic_json
from run_native_open_channel import build


def main():
    import psutil
    proc=psutil.Process();proc.cpu_affinity(proc.cpu_affinity()[:2])
    if os.name=='nt':proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,required=True);p.add_argument('--compiler',required=True)
    p.add_argument('--native-run',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--grid',type=int,default=16);a=p.parse_args()
    active_file=ROOT/'runs/active_run.json'
    if active_file.exists():
        old=json.loads(active_file.read_text())
        if old.get('active') and old.get('runner_pid'):
            try:
                other=psutil.Process(old['runner_pid'])
                if abs(other.create_time()-old['runner_create_time'])<1e-3:raise RuntimeError('Another native runner is active')
            except psutil.NoSuchProcess:pass
    out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
    native=a.native_run.resolve();baseline=native/f'n{a.grid}_recover';config=json.loads((baseline/'case.json').read_text())
    max_n=config['checkpoint_build_layout'][0]-1
    env=os.environ.copy();env['PATH']=str(Path(a.compiler).parent)+os.pathsep+env.get('PATH','')
    owner={'active':True,'run':str(out),'runner_pid':os.getpid(),'runner_create_time':proc.create_time()};atomic_json(active_file,owner)
    tests=[];start=time.perf_counter()
    def check(name,passed,**details):
        row={'test':name,'passed':bool(passed),**details};tests.append(row);print(json.dumps(row),flush=True)
    try:
        atomic_json(out/'status.json',{'state':'building','active_solvers':0,'cpu_limit':2})
        exe=build(a.source,a.compiler,out/'build',env,max_n)
        def prepare(name,dt,steps,perturb=True):
            folder=out/name;folder.mkdir()
            for filename in ('grid.dat','inlet.dat'):(folder/filename).write_bytes((baseline/filename).read_bytes())
            case={**config,'dt_s':dt,'initial_velocity_factor':1.,'initial_pressure_factor':1.,
                'mode':'divergence-free streamfunction transient','streamfunction_amplitude':.03}
            if perturb:
                (folder/'perturbation.dat').write_text('.03\n')
                signature=hashlib.sha256(json.dumps(case,sort_keys=True).encode()).hexdigest()
                line=f"{dt} {steps} {config['nu_m2_s']} {config['rho_kg_m3']} 1 1 {config['reference_pressure_acceleration_m_s2']}"
                (folder/'benchmark.in').write_text(line+'\n'+signature+'\n');atomic_json(folder/'case.json',case)
            else:
                for filename in ('benchmark.in','case.json'):(folder/filename).write_bytes((baseline/filename).read_bytes())
            return folder
        def execute(folder,tag,expected_failure=False):
            atomic_json(out/'status.json',{'state':'running','active_solvers':1,'cpu_limit':2,'case':folder.name,'checks':tests})
            with (folder/(tag+'.log')).open('w') as log:
                with subprocess.Popen([str(exe)],cwd=folder,env=env,stdout=log,stderr=subprocess.STDOUT) as child:
                    atomic_json(active_file,{**owner,'solver_pid':child.pid,'case_folder':str(folder)})
                    try:code=child.wait(timeout=180)
                    except subprocess.TimeoutExpired:
                        (folder/'STOP_AFTER_STEP').write_text('Verification watchdog; save checkpoint.\n')
                        try:child.wait(timeout=30)
                        except subprocess.TimeoutExpired:child.kill();child.wait()
                        raise RuntimeError('Open dynamics watchdog reached')
            if code and not expected_failure:raise subprocess.CalledProcessError(code,str(exe))
            return code
        replay=prepare('baseline_replay',.001,2000,False);execute(replay,'solver')
        same=(replay/'open_checkpoint.bin').read_bytes()==(baseline/'open_checkpoint.bin').read_bytes()
        check('new_driver_preserves_old_native_trajectory',same,checkpoint_binary_identical=same)
        profiles=[];initial_div=[];records=[];end=.01
        for index,dt in enumerate((.001,.0005,.00025)):
            steps=round(end/dt);folder=prepare(f'dt{index}',dt,steps);execute(folder,'solver')
            fields=np.loadtxt(folder/'flow.csv',delimiter=',',skiprows=1)
            completion=(folder/'completion.dat').read_text().split();history=np.loadtxt(folder/'open_history.csv',delimiter=',',skiprows=1,ndmin=2)
            if int(completion[1])!=steps or abs(history[-1,1]-end)>1e-12:raise RuntimeError('Transient comparison times differ')
            initial_div.append(float((folder/'initial_divergence.dat').read_text()));profiles.append(fields)
            records.append({'dt_s':dt,'steps':steps,'time_s':float(history[-1,1]),'still_transient':completion[0]=='F','max_divergence_1_s':float(completion[3])})
        check('compatible_initial_velocity_and_equal_transient_times',max(initial_div)<1e-10 and all(r['still_transient'] for r in records),initial_divergences_1_s=initial_div,cases=records)
        metrics={}
        # Norms use the physical bulk velocity and pressure scale. This remains
        # meaningful for small transverse velocities, rather than dividing by zero.
        for column,name,scale in ((3,'u',config['analytic_bulk_velocity_m_s']),(4,'v',config['analytic_bulk_velocity_m_s']),
                                  (6,'pressure',config['rho_kg_m3']*config['reference_pressure_acceleration_m_s2']*config['length_m'])):
            delta=[float(np.sqrt(np.mean((profiles[j][:,column]-profiles[j+1][:,column])**2))/scale) for j in (0,1)]
            order=float(np.log2(delta[0]/delta[1])) if min(delta)>0 else None
            floor=max(delta)<1e-11;passed=(floor or (order is not None and order>.7 and delta[1]<delta[0])) and delta[1]<.01
            metrics[name]={'coarse_pair_scaled_L2':delta[0],'fine_pair_scaled_L2':delta[1],'observed_order':order,'roundoff_floor':floor,'passed':passed}
        check('native_open_transient_timestep_refinement',all(m['passed'] for m in metrics.values()),metrics=metrics)
        continuous=prepare('continuous',.001,36);split=prepare('split',.001,18)
        execute(continuous,'continuous');execute(split,'first')
        lines=(split/'benchmark.in').read_text().splitlines();params=lines[0].split();params[1]='36';lines[0]=' '.join(params)
        (split/'benchmark.in').write_text('\n'.join(lines)+'\n');execute(split,'resumed')
        same=(continuous/'open_checkpoint.bin').read_bytes()==(split/'open_checkpoint.bin').read_bytes()
        a1=np.loadtxt(continuous/'flow.csv',delimiter=',',skiprows=1);b1=np.loadtxt(split/'flow.csv',delimiter=',',skiprows=1)
        check('native_velocity_and_physical_pressure_restart',same and np.array_equal(a1,b1),checkpoint_binary_identical=same,max_field_difference=float(abs(a1-b1).max()))
        mismatch=prepare('mismatch',.001,40);(mismatch/'open_checkpoint.bin').write_bytes((split/'open_checkpoint.bin').read_bytes())
        lines=(mismatch/'benchmark.in').read_text().splitlines();lines[1]='0'*64;(mismatch/'benchmark.in').write_text('\n'.join(lines)+'\n')
        code=execute(mismatch,'mismatch',True);explicit='Open restart configuration mismatch' in (mismatch/'mismatch.log').read_text()
        check('wrong_restart_signature_rejected',code!=0 and explicit)
        report={'passed':all(t['passed'] for t in tests),'tests':tests,'elapsed_s':time.perf_counter()-start,
            'executable_sha256':hashlib.sha256(exe.read_bytes()).hexdigest(),
            'scope':'Native laminar open-channel unsteady self-convergence and same-build U/V/W/physical-pressure restart. Not an exact unsteady solution, turbulent open flow or general geometry validation.'}
        atomic_json(out/'status.json',{'state':'complete' if report['passed'] else 'failed','active_solvers':0,**report});atomic_json(ROOT/'verification/native_open_dynamics.json',report)
        if not report['passed']:raise RuntimeError('Open dynamics acceptance failed; results retained')
    except BaseException as exc:
        current=json.loads((out/'status.json').read_text()) if (out/'status.json').exists() else {}
        if current.get('state') not in ('complete','failed'):atomic_json(out/'status.json',{'state':'failed','active_solvers':0,'error':str(exc),'tests':tests})
        raise
    finally:atomic_json(active_file,{**owner,'active':False,'solver_pid':None})


if __name__=='__main__':main()
