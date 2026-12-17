"""Native SST backflow input rejection, use and outflow neutrality checks."""
from pathlib import Path
import argparse,hashlib,json,os,subprocess,sys,time
os.environ.update(OMP_NUM_THREADS='2',OMP_DYNAMIC='FALSE',OMP_STACKSIZE='32M',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from lica_thermal.runner import atomic_json
from run_native_open_sst import build


def main():
    import psutil
    proc=psutil.Process();proc.cpu_affinity(proc.cpu_affinity()[:2])
    if os.name=='nt':proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,required=True);p.add_argument('--compiler',required=True)
    p.add_argument('--baseline-case',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    active_file=ROOT/'runs/active_run.json'
    if active_file.exists():
        old=json.loads(active_file.read_text())
        if old.get('active') and old.get('runner_pid'):
            try:
                other=psutil.Process(old['runner_pid'])
                if abs(other.create_time()-old['runner_create_time'])<1e-3:raise RuntimeError('Another native runner is active')
            except psutil.NoSuchProcess:pass
    baseline=a.baseline_case.resolve();cfg=json.loads((baseline/'case.json').read_text())
    out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
    owner={'active':True,'run':str(out),'runner_pid':os.getpid(),'runner_create_time':proc.create_time()};atomic_json(active_file,owner)
    env=os.environ.copy();env['PATH']=str(Path(a.compiler).parent)+os.pathsep+env.get('PATH','');tests=[];start=time.perf_counter()
    def check(name,passed,**details):
        row={'test':name,'passed':bool(passed),**details};tests.append(row);print(json.dumps(row),flush=True)
    try:
        atomic_json(out/'status.json',{'state':'building','active_solvers':0,'cpu_limit':2})
        exe=build(a.source,a.compiler,out/'build',env,cfg['shape'][0],(cfg['checkpoint_build_layout'][1]-1)//2)
        hashes=json.loads((out/'build/provenance.json').read_text())['compiled_source_sha256']
        def execute(name,backflow_factor=None,preserve=False,expected_failure=False):
            folder=out/name;folder.mkdir()
            for filename in ('grid.dat','inlet.dat','turbulence_inlet.dat'):(folder/filename).write_bytes((baseline/filename).read_bytes())
            if backflow_factor is not None:
                boundary=np.loadtxt(baseline/'turbulence_inlet.dat')*backflow_factor
                np.savetxt(folder/'outlet_turbulence.dat',boundary,fmt='%.17g')
            factors=[1.,1.,1.,1.] if preserve else [.95,.85,1.1,0.]
            steps=1 if preserve else 10
            case={**cfg,'initial_U_k_omega_pressure_factors':factors,'outlet_profile_factor':backflow_factor,'compiled_source_sha256':hashes,
                  'purpose':'Boundary integration check, not stationary physical acceptance'}
            case['input_sha256']={name:hashlib.sha256((folder/name).read_bytes()).hexdigest() for name in ('grid.dat','inlet.dat','turbulence_inlet.dat','outlet_turbulence.dat') if (folder/name).exists()}
            signature=hashlib.sha256(json.dumps(case,sort_keys=True).encode()).hexdigest();atomic_json(folder/'case.json',case)
            (folder/'benchmark.in').write_text(f"{cfg['dt_s']} {steps} {cfg['nu_m2_s']} {cfg['rho_kg_m3']} "+' '.join(map(str,factors))+f" {cfg['reference_pressure_acceleration_m_s2']}\n{signature}\n")
            atomic_json(out/'status.json',{'state':'running','active_solvers':1,'cpu_limit':2,'case':name,'tests':tests})
            with (folder/'solver.log').open('w') as log:
                with subprocess.Popen([str(exe)],cwd=folder,env=env,stdout=log,stderr=subprocess.STDOUT) as child:
                    atomic_json(active_file,{**owner,'solver_pid':child.pid,'case_folder':str(folder)})
                    try:code=child.wait(timeout=600)
                    except subprocess.TimeoutExpired:
                        (folder/'STOP_AFTER_STEP').write_text('Boundary verification watchdog.\n')
                        try:child.wait(timeout=30)
                        except subprocess.TimeoutExpired:child.kill();child.wait()
                        raise RuntimeError('Native backflow check exceeded watchdog')
            if code and not expected_failure:raise subprocess.CalledProcessError(code,str(exe))
            return folder,code
        folder,code=execute('missing',expected_failure=True);log=(folder/'solver.log').read_text()
        check('native_outlet_backflow_without_external_scales_rejected',code!=0 and 'Native k transport failed' in log and 'k transport rejection:          -7' in log,
              diagnostic_lines=[s.strip() for s in log.splitlines() if 'transport rejection:' in s or 'Outlet velocity' in s])
        folder,code=execute('nonpositive',0.,expected_failure=True)
        check('nonpositive_outlet_scales_rejected',code!=0 and 'Outlet backflow scales must be positive' in (folder/'solver.log').read_text())
        supplied,_=execute('supplied',1.);doubled,_=execute('doubled',2.)
        a1=np.loadtxt(supplied/'open_sst_fields.csv',delimiter=',',skiprows=1);b1=np.loadtxt(doubled/'open_sst_fields.csv',delimiter=',',skiprows=1)
        comp=(supplied/'completion.dat').read_text().split();change=float(abs(a1[:,8:10]-b1[:,8:10]).max())
        check('explicit_incoming_scales_used_without_velocity_clipping',np.isfinite(a1).all() and float(comp[9])<0 and int(comp[10])>0 and float(comp[11])>0 and float(comp[3])<1e-7 and float(comp[6])>0 and float(comp[7])>0 and change>1e-10,
              min_outlet_velocity_m_s=float(comp[9]),steps_with_backflow=int(comp[10]),max_reverse_flux_fraction=float(comp[11]),
              max_divergence_1_s=float(comp[3]),maximum_k_omega_change_when_boundary_doubled=change)
        plain,_=execute('outflow_plain',preserve=True);given,_=execute('outflow_given',2.,preserve=True)
        a1=np.loadtxt(plain/'open_sst_fields.csv',delimiter=',',skiprows=1);b1=np.loadtxt(given/'open_sst_fields.csv',delimiter=',',skiprows=1)
        check('backflow_values_do_not_change_pure_outflow_solution',np.array_equal(a1,b1),max_field_difference=float(abs(a1-b1).max()))
        report={'passed':all(t['passed'] for t in tests),'tests':tests,'elapsed_s':time.perf_counter()-start,'compiled_source_sha256':hashes,
                'scope':'Native planar SST boundary integration: explicit external profiles only for incoming outlet advection and closure gradients; zero diffusive outlet flux. No universal backflow stability or experimental validation claim.'}
        atomic_json(out/'status.json',{'state':'complete' if report['passed'] else 'failed','active_solvers':0,**report});atomic_json(ROOT/'verification/native_outlet_backflow.json',report)
        if not report['passed']:raise RuntimeError('Native outlet backflow checks failed')
    except BaseException as exc:
        current=json.loads((out/'status.json').read_text()) if (out/'status.json').exists() else {}
        if current.get('state') not in ('complete','failed'):atomic_json(out/'status.json',{'state':'failed','active_solvers':0,'error':str(exc),'tests':tests})
        raise
    finally:atomic_json(active_file,{**owner,'active':False,'solver_pid':None})


if __name__=='__main__':main()
