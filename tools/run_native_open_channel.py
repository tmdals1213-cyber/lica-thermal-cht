"""Original LICA laminar momentum with velocity inlet and pressure outlet.

Preserves an exact discrete Poiseuille state, then recovers it from a velocity
and pressure perturbation. This does not yet enable SST at open boundaries.
"""
from pathlib import Path
import argparse,hashlib,json,os,re,subprocess,sys,time
os.environ.update(OMP_NUM_THREADS='2',OMP_DYNAMIC='FALSE',OMP_STACKSIZE='32M',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from lica_thermal.runner import atomic_json
from run_native_channel import extract,ROUTINES
from build_lica import FLAGS


def build(source,compiler,folder,env,max_n):
    folder.mkdir();original=source/'src'
    common=(original/'mod_common.f90').read_text()
    common=re.sub(r'M1\s*=\s*105,M2\s*=\s*97,M3\s*=\s*97',f'M1 = {max_n+1},M2 = {max_n+1},M3 = 5',common,count=1)
    (folder/'mod_common.f90').write_text(common)
    (folder/'mod_flowarray.f90').write_bytes((original/'mod_flowarray.f90').read_bytes())
    prefix='! Original LICA copyright Haecheon Choi 2017; noncommercial use with copyrighted mark.\n'
    (folder/'lica_operators.f90').write_text(prefix+extract((original/'lica.f90').read_text(),ROUTINES))
    (folder/'pressure_field.f90').write_text('module mod_ibm_pressure_neumann\nimplicit none\nreal*8,allocatable::pressure_gradient(:,:,:,:)\nend module\n')
    for name in ('thermal_core','pressure_projection','lica_open_channel'):(folder/(name+'.f90')).write_bytes((ROOT/'src'/(name+'.f90')).read_bytes())
    (folder/'open_channel_native.f90').write_bytes((ROOT/'src/benchmarks/open_channel_native.f90').read_bytes())
    names=['mod_common','mod_flowarray','pressure_field','thermal_core','pressure_projection','lica_open_channel','lica_operators','open_channel_native']
    with (folder/'build.log').open('w') as log:
        for name in names:
            subprocess.run([compiler,*FLAGS,'-fmax-stack-var-size=1048576','-fcheck=bounds','-c',name+'.f90','-o',name+'.o'],cwd=folder,env=env,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=120)
        exe=folder/'native_open_channel.exe'
        subprocess.run([compiler,'-fopenmp','-Wl,--stack,134217728',*[n+'.o' for n in names],'-o',str(exe)],cwd=folder,env=env,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=120)
    atomic_json(folder/'provenance.json',{'original_source_sha256':{name:hashlib.sha256((original/(name+'.f90')).read_bytes()).hexdigest() for name in ('mod_common','mod_flowarray','lica')},
        'compiled_source_sha256':{name:hashlib.sha256((folder/(name+'.f90')).read_bytes()).hexdigest() for name in names},
        'scope':'Unmodified extracted original momentum/ADI operators; resized arrays, new open boundary helpers and incremental SI pressure bridge. No original source modification.'})
    return exe


def main():
    import psutil
    proc=psutil.Process();proc.cpu_affinity(proc.cpu_affinity()[:2])
    if os.name=='nt':proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,required=True);p.add_argument('--compiler',required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--grids',default='8,16,32');p.add_argument('--dt',type=float,default=.001)
    p.add_argument('--max-steps',type=int,default=2000);p.add_argument('--wall-seconds',type=float,default=900)
    p.add_argument('--mode',choices=('preserve','recover','both'),default='both');a=p.parse_args()
    grids=[int(v) for v in a.grids.split(',')]
    if min(grids)<4 or a.dt<=0 or a.max_steps<40 or a.wall_seconds<=0:raise ValueError('Invalid open-channel controls')
    active_file=ROOT/'runs/active_run.json'
    if active_file.exists():
        old=json.loads(active_file.read_text())
        if old.get('active') and old.get('runner_pid'):
            try:
                other=psutil.Process(old['runner_pid'])
                if abs(other.create_time()-old['runner_create_time'])<1e-3:raise RuntimeError('Another verification runner is active')
            except psutil.NoSuchProcess:pass
    out=a.output.resolve();out.mkdir(parents=True,exist_ok=False);results=[];start=time.perf_counter()
    owner={'active':True,'run':str(out),'runner_pid':os.getpid(),'runner_create_time':proc.create_time()};atomic_json(active_file,owner)
    env=os.environ.copy();env['PATH']=str(Path(a.compiler).parent)+os.pathsep+env.get('PATH','')
    try:
        atomic_json(out/'status.json',{'state':'building','active_solvers':0,'cpu_limit':2})
        exe=build(a.source,a.compiler,out/'build',env,max(grids))
        for n in grids:
            for mode in (('preserve','recover') if a.mode=='both' else (a.mode,)):
                folder=out/f'n{n}_{mode}';folder.mkdir()
                length=.02;height=.002;span=.002;nu=1e-5;rho=1.2;bulk=.05;driving=12*nu*bulk/height**2
                edges=[np.linspace(0,length,n+1),np.linspace(0,height,n+1),np.linspace(0,span,5)]
                y=.5*(edges[1][1:]+edges[1][:-1]);dy=height/n
                # Half-cell wall treatment: this is the exact discrete parabola.
                inlet=driving/(2*nu)*y*(height-y)+driving*dy**2/(8*nu)
                np.savetxt(folder/'inlet.dat',inlet,fmt='%.17g')
                with (folder/'grid.dat').open('w') as f:
                    f.write(f'{n+1} {n+1} 5\n{length/.02} {height/.02} {span/.02}\n')
                    for e in edges:f.write(' '.join(f'{v/.02:.17g}' for v in e)+'\n')
                factors=(1.,1.) if mode=='preserve' else (.9,0.)
                config={'model':'laminar','mode':mode,'shape':[n,n,4],'length_m':length,'height_m':height,'span_m':span,
                    'nu_m2_s':nu,'rho_kg_m3':rho,'analytic_bulk_velocity_m_s':bulk,'reference_pressure_acceleration_m_s2':driving,
                    'dt_s':a.dt,'initial_velocity_factor':factors[0],'initial_pressure_factor':factors[1],
                    'grid_sha256':hashlib.sha256((folder/'grid.dat').read_bytes()).hexdigest(),'inlet_sha256':hashlib.sha256((folder/'inlet.dat').read_bytes()).hexdigest(),
                    'checkpoint_build_layout':[max(grids)+1,max(grids)+1,5],
                    'boundaries':'Prescribed discrete Poiseuille inlet, no-slip y, periodic z, zero gauge-pressure outlet; predictor outlet extrapolation',
                    'pressure_method':'Incremental: physical pressure gradient in original momentum RHS, pressure correction applied once, p <- p + correction',
                    'body_acceleration_applied':False}
                signature=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest();atomic_json(folder/'case.json',config)
                steps=40 if mode=='preserve' else a.max_steps
                (folder/'benchmark.in').write_text(f'{a.dt} {steps} {nu} {rho} {factors[0]} {factors[1]} {driving:.17g}\n{signature}\n')
                atomic_json(out/'status.json',{'state':'running','active_solvers':1,'cpu_limit':2,'case':folder.name,'completed_cases':results})
                with (folder/'solver.log').open('w') as log:
                    with subprocess.Popen([str(exe)],cwd=folder,env=env,stdout=log,stderr=subprocess.STDOUT) as child:
                        atomic_json(active_file,{**owner,'solver_pid':child.pid,'case_folder':str(folder)})
                        try:code=child.wait(timeout=a.wall_seconds)
                        except subprocess.TimeoutExpired:
                            (folder/'STOP_AFTER_STEP').write_text('Open-channel verification watchdog; save checkpoint.\n')
                            try:child.wait(timeout=30)
                            except subprocess.TimeoutExpired:child.kill();child.wait()
                            raise RuntimeError('Time budget reached; checkpoint is not accepted convergence')
                        if code:raise subprocess.CalledProcessError(code,str(exe))
                completion=(folder/'completion.dat').read_text().split();values=np.loadtxt(folder/'flow.csv',delimiter=',',skiprows=1)
                expected_u=driving/(2*nu)*values[:,1]*(height-values[:,1])+driving*dy**2/(8*nu)
                expected_p=rho*driving*(length-values[:,0]);analytic_u=expected_u-driving*dy**2/(8*nu)
                result={'grid_n':n,'mode':mode,'converged':completion[0]=='T','steps':int(completion[1]),'max_step_change':float(completion[2]),
                    'maximum_divergence_1_s':float(completion[3]),'maximum_relative_flux_defect':float(completion[4]),
                    'velocity_L2_vs_discrete_profile':float(np.linalg.norm(values[:,3]-expected_u)/np.linalg.norm(expected_u)),
                    'velocity_L2_vs_analytic_profile':float(np.linalg.norm(values[:,3]-analytic_u)/np.linalg.norm(analytic_u)),
                    'pressure_L2_vs_linear_solution':float(np.linalg.norm(values[:,6]-expected_p)/np.linalg.norm(expected_p)),
                    'max_transverse_velocity_over_bulk':float(abs(values[:,4:6]).max()/bulk),
                    'bulk_velocity_m_s':float(values[:,3].mean()),'analytic_bulk_relative_error':float(abs(values[:,3].mean()/bulk-1)),
                    'original_momentum_and_open_pressure_executed':True,'body_acceleration_applied':False}
                x=values[:,0];pin=values[x==x.min(),6].mean();pout=values[x==x.max(),6].mean()
                result['pressure_drop_Pa']=float(pin-pout);result['expected_pressure_drop_Pa']=rho*driving*(x.max()-x.min())
                result['pressure_drop_relative_error']=float(abs(result['pressure_drop_Pa']/result['expected_pressure_drop_Pa']-1))
                result['passed']=result['converged'] and result['velocity_L2_vs_discrete_profile']<1e-5 and result['pressure_L2_vs_linear_solution']<1e-4 and result['pressure_drop_relative_error']<1e-4 and result['maximum_divergence_1_s']<1e-7 and result['maximum_relative_flux_defect']<1e-8
                atomic_json(folder/'result.json',result);results.append(result);print(json.dumps(result),flush=True)
                if not result['passed']:raise RuntimeError('Native open-channel acceptance failed; retain diagnostics')
        report={'passed':True,'cases':results,'elapsed_s':time.perf_counter()-start,
            'scope':'Original LICA laminar momentum with incremental physical pressure, prescribed velocity inlet and pressure outlet. Poiseuille preservation/recovery; open SST, general geometry and entrance-flow validation remain pending.'}
        atomic_json(out/'status.json',{'state':'complete','active_solvers':0,**report});atomic_json(ROOT/'verification/native_open_channel.json',report)
    except BaseException as exc:
        atomic_json(out/'status.json',{'state':'failed','active_solvers':0,'error':str(exc),'cases':results});raise
    finally:atomic_json(active_file,{**owner,'active':False,'solver_pid':None})


if __name__=='__main__':main()
