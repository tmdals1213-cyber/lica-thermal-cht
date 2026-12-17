"""Build/run the first native LICA momentum + 3-D SST transport channel fixture.

This case retains fully-developed symmetry. It does not validate arbitrary 3-D
pressure projection, immersed walls, inlet/outlet development, EARSM or heat.
"""
from pathlib import Path
import argparse,hashlib,json,os,re,subprocess,sys,time
os.environ.update(OMP_NUM_THREADS='2',OMP_DYNAMIC='FALSE',OMP_STACKSIZE='32M',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from lica_thermal.channel_rans import geometry,solve_channel
from lica_thermal.runner import atomic_json
from lica_thermal.native_channel_audit import audit_channel
from run_native_channel import extract,ROUTINES
from build_lica import FLAGS


def build(source,compiler,folder,env,max_half_cells):
    folder.mkdir();original=source/'src'
    common=(original/'mod_common.f90').read_text()
    common=re.sub(r'M1\s*=\s*105,M2\s*=\s*97,M3\s*=\s*97',f'M1 = 5,M2 = {2*max_half_cells+1},M3 = 5',common,count=1)
    (folder/'mod_common.f90').write_text(common);(folder/'mod_flowarray.f90').write_bytes((original/'mod_flowarray.f90').read_bytes())
    prefix='! Original LICA copyright Haecheon Choi 2017; noncommercial use with copyrighted mark.\n'
    (folder/'lica_operators.f90').write_text(prefix+extract((original/'lica.f90').read_text(),ROUTINES))
    (folder/'lica_stress_operators.f90').write_text(prefix+extract((original/'lica_sgs.f90').read_text(),['NUTINTERPOL','RHSSGS']))
    (folder/'verification_pressure.f90').write_text('module mod_ibm_pressure_neumann\nimplicit none\nreal*8,allocatable::pressure_gradient(:,:,:,:)\nend module\n')
    for name in ('thermal_core','scalar_transport','sst2003m_core','lica_rans_channel','channel_pressure'):
        (folder/(name+'.f90')).write_bytes((ROOT/'src'/(name+'.f90')).read_bytes())
    driver=(ROOT/'src/benchmarks/rans_channel_native.f90').read_text()
    helpers=(ROOT/'src/benchmarks/startup_channel.f90').read_text().split('\nsubroutine CONVBC',1)[1]
    helpers='subroutine CONVBC'+helpers
    helpers=re.sub(r'(?is)subroutine RHSSGS\b.*?end subroutine','',helpers)
    helpers=re.sub(r'(?im)^.*if\(maxval\(abs\(phi\)\).*$', '! Periodic x/z, impermeable y: no ambient pressure-opening correction.',helpers)
    (folder/'rans_channel_native.f90').write_text(driver+'\n'+helpers)
    names=['mod_common','mod_flowarray','verification_pressure','thermal_core','scalar_transport','sst2003m_core','lica_rans_channel','channel_pressure','lica_operators','lica_stress_operators','rans_channel_native']
    with (folder/'build.log').open('w') as log:
        for name in names:
            subprocess.run([compiler,*FLAGS,'-fmax-stack-var-size=1048576','-fcheck=bounds','-c',name+'.f90','-o',name+'.o'],cwd=folder,env=env,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=120)
        exe=folder/'native_rans_channel.exe'
        subprocess.run([compiler,'-fopenmp','-Wl,--stack,134217728',*[n+'.o' for n in names],'-o',str(exe)],cwd=folder,env=env,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=120)
    atomic_json(folder/'provenance.json',{'original_source_sha256':{name:hashlib.sha256((original/(name+'.f90')).read_bytes()).hexdigest() for name in ('mod_common','mod_flowarray','lica','lica_sgs')},
        'compiled_source_sha256':{name:hashlib.sha256((folder/(name+'.f90')).read_bytes()).hexdigest() for name in names},
        'scope':'Unchanged extracted original momentum/stress operators; array limits resized and channel boundary helpers supplied; new native scalar/SST bridge.',
        'legacy_ILES_flag':'Set to 1 only to activate original variable-viscosity and cross-stress terms; no LES closure/filter is called. Public model selector is SST-2003m.'})
    return exe


def main():
    import psutil
    proc=psutil.Process();proc.cpu_affinity(proc.cpu_affinity()[:2])
    if os.name=='nt':proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,required=True);p.add_argument('--compiler',required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--grids',default='64,128');p.add_argument('--max-steps',type=int,default=8000);p.add_argument('--dt',type=float,default=.0005)
    p.add_argument('--wall-seconds',type=float,default=1800,help='Per-grid verification watchdog; saves a checkpoint when reached')
    p.add_argument('--case',type=Path,default=ROOT/'cases/rans_channel.json',help='Explicit physical reference specification; default unchanged')
    p.add_argument('--no-canonical-receipt',action='store_true',help='Keep this trial local; do not overwrite the canonical periodic verification receipt')
    p.add_argument('--seed-runs',type=Path,nargs='+',help='Validated prior profiles used only as initial U/k/omega fields, never raw cross-build checkpoints')
    a=p.parse_args()
    if a.max_steps<1 or a.dt<=0 or a.wall_seconds<=0:raise ValueError('Positive run controls required')
    output=a.output.resolve();output.mkdir(parents=True,exist_ok=False);results=[];start=time.perf_counter();grids=[int(n) for n in a.grids.split(',')]
    active_file=ROOT/'runs/active_run.json'
    if active_file.exists():
        previous=json.loads(active_file.read_text())
        if previous.get('active') and previous.get('runner_pid'):
            try:
                other=psutil.Process(previous['runner_pid'])
                if abs(other.create_time()-previous['runner_create_time'])<1e-3:
                    raise RuntimeError('Another native verification runner is active; do not duplicate it')
            except psutil.NoSuchProcess:pass
    owner={'run':str(output),'active':True,'runner_pid':os.getpid(),'runner_create_time':proc.create_time()}
    atomic_json(active_file,owner)
    spec=json.loads(a.case.read_text());env=os.environ.copy();env['PATH']=str(Path(a.compiler).parent)+os.pathsep+env.get('PATH','')
    atomic_json(output/'reference_specification.json',spec)
    try:
        atomic_json(output/'status.json',{'state':'building','active_solvers':0,'cpu_limit':2})
        exe=build(a.source,a.compiler,output/'build',env,max(grids))
        for n in grids:
            folder=output/f'half_ny{n}';folder.mkdir()
            reference,fields,history=solve_channel(spec,n)
            if not reference['passed']:raise RuntimeError('Reference grid failed before native comparison')
            atomic_json(folder/'reference_result.json',reference);np.savez_compressed(folder/'reference_fields.npz',**fields)
            h=spec['half_height_m'];half_edges=fields['edges_m'];y_edges=np.r_[half_edges,2*h-half_edges[-2::-1]]
            edges=[np.linspace(0,.04,5),y_edges,np.linspace(0,.02,5)]
            with (folder/'grid.dat').open('w') as f:
                f.write(f'5 {2*n+1} 5\n2 1 1\n')
                for e in edges:f.write(' '.join(f'{v/.02:.17g}' for v in e)+'\n')
            acc=(spec['friction_reynolds_number']*spec['nu_m2_s']/h)**2/h
            config={'model':'SST-2003m','nx':4,'ny':2*n,'nz':4,'dt_s':a.dt,'nu_m2_s':spec['nu_m2_s'],'rho_kg_m3':spec['rho_kg_m3'],
                    'grid_sha256':hashlib.sha256((folder/'grid.dat').read_bytes()).hexdigest(),'checkpoint_build_layout':[5,2*max(grids)+1,5],
                    'acceleration_m_s2':acc,'initialization':'Independent reference profile perturbed: U*0.95, k*0.85, omega*1.1; evolved by native solver',
                    'flow_boundaries':'periodic x/z, no-slip y walls','pressure_correction':'Native channel Poisson correction each RK stage, manufactured-gradient projection checked first'}
            initial=np.column_stack([np.r_[fields[k],fields[k][::-1]]*factor for k,factor in (('u_m_s',.95),('k_m2_s2',.85),('omega_1_s',1.1))])
            if a.seed_runs:
                candidates=[r.resolve()/f'half_ny{n}' for r in a.seed_runs if (r/f'half_ny{n}/result.json').exists()]
                if len(candidates)!=1:raise ValueError(f'Expected exactly one saved profile for half_ny{n}')
                seed=candidates[0];prior=json.loads((seed/'case.json').read_text())
                if not json.loads((seed/'result.json').read_text()).get('passed'):raise ValueError('Cannot initialize from a failed case')
                if hashlib.sha256((seed/'grid.dat').read_bytes()).hexdigest()!=config['grid_sha256']:
                    raise ValueError('Seed mesh file differs')
                for key in ('model','nx','ny','nz','nu_m2_s','rho_kg_m3','acceleration_m_s2','flow_boundaries'):
                    if prior[key]!=config[key]:raise ValueError(f'Seed field configuration differs: {key}')
                values=np.loadtxt(seed/'rans_profile.csv',delimiter=',',skiprows=1)
                if values.shape!=(2*n,5) or not np.allclose(values[:,0],.5*(y_edges[1:]+y_edges[:-1]),rtol=1e-12,atol=1e-15):
                    raise ValueError('Seed field does not match coordinates')
                if not np.isfinite(values).all() or np.any(values[:,2:4]<=0):raise ValueError('Invalid seed scales')
                initial=values[:,1:4]
                config['initialization']='Saved native U/k/omega profile; transverse velocity zero; all operators re-evolved by the new build'
                config['seed_profile']={'path':str(seed/'rans_profile.csv'),'sha256':hashlib.sha256((seed/'rans_profile.csv').read_bytes()).hexdigest()}
            np.savetxt(folder/'initial.dat',initial,fmt='%.17g')
            config['initial_field_sha256']=hashlib.sha256((folder/'initial.dat').read_bytes()).hexdigest()
            config['convergence']={'max_step_change':1e-9,'both_wall_shear_relative_error':1e-6,'consecutive_steps':40,
                                   'final_stationary_residual_max':1e-7,'total_shear_profile_relative_error_max':1e-6}
            signature=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
            atomic_json(folder/'case.json',config)
            (folder/'benchmark.in').write_text(f"{a.dt} {a.max_steps} {acc:.17g} {spec['nu_m2_s']} {spec['rho_kg_m3']}\n{signature}\n")
            atomic_json(output/'status.json',{'state':'running','active_solvers':1,'cpu_limit':2,'half_channel_cells':n,'completed_grids':results})
            with (folder/'solver.log').open('w') as log:
                with subprocess.Popen([str(exe)],cwd=folder,env=env,stdout=log,stderr=subprocess.STDOUT) as child:
                    atomic_json(active_file,{**owner,'solver_pid':child.pid,'case_folder':str(folder)})
                    try:code=child.wait(timeout=a.wall_seconds)
                    except subprocess.TimeoutExpired:
                        (folder/'STOP_AFTER_STEP').write_text('Verification time budget reached; save checkpoint for continuation.\n')
                        try:child.wait(timeout=30)
                        except subprocess.TimeoutExpired:child.kill();child.wait()
                        raise RuntimeError('Verification time budget reached; last checkpoint retained, not an accepted converged result')
                    if code:raise subprocess.CalledProcessError(code,str(exe))
            completion=(folder/'completion.dat').read_text().split();converged=completion[0]=='T'
            projection=np.loadtxt(folder/'projection_test.dat')
            values=np.loadtxt(folder/'rans_profile.csv',delimiter=',',skiprows=1);native=values[:n];dy=np.diff(half_edges)
            comparisons={}
            for column,key in ((1,'u_m_s'),(2,'k_m2_s2'),(3,'omega_1_s'),(4,'nu_t_m2_s')):
                expected=fields[key];comparisons[key]=float(np.sqrt(np.sum(dy*(native[:,column]-expected)**2)/np.sum(dy*expected**2)))
            bulk=float(native[:,1]@dy/h);shear=spec['rho_kg_m3']*spec['nu_m2_s']*native[0,1]/native[0,0]
            exact_shear=spec['rho_kg_m3']*acc*h
            balance=audit_channel(y_edges,values,np.loadtxt(folder/'rans_closure.csv',delimiter=','),spec['nu_m2_s'],acc,np.loadtxt(folder/'profile_symmetry.dat'))
            result={'half_channel_cells':n,'converged':converged,'steps':int(completion[1]),'max_step_change':float(completion[2]),
                    'max_divergence_1_s':float(completion[3]),'bulk_velocity_m_s':bulk,'relative_bulk_difference':abs(bulk/reference['bulk_velocity_m_s']-1),
                    'wall_shear_relative_error':abs(shear/exact_shear-1),'relative_profile_L2_vs_reference':comparisons,
                    'stationary_balance_audit':balance,
                    'native_momentum_and_3d_scalar_transport_executed':True,
                    'projection_manufactured_velocity_error':float(projection[0]),'projection_manufactured_pressure_error':float(projection[1]),
                    'discretization_note':'Original LICA arithmetic viscosity interpolation differs from harmonic FV reference; compare refinement, not bit equality.'}
            result['passed']=converged and result['relative_bulk_difference']<.02 and balance['passed'] and max(comparisons.values())<.1 and result['max_divergence_1_s']<1e-8
            results.append(result);atomic_json(folder/'result.json',result);print(json.dumps(result),flush=True)
            if not result['passed']:raise RuntimeError('Native RANS channel acceptance failed; checkpoint/logs retained')
        report={'passed':True,'cases':results,'elapsed_s':time.perf_counter()-start,
                'scope':'Native LICA momentum/stress operators, periodic-channel pressure projection and native 3D SST scalar transport. Fully-developed channel benchmark only; inlet/outlet, IBM, EARSM and thermal coupling remain pending.'}
        atomic_json(output/'status.json',{'state':'complete','active_solvers':0,**report})
        if not a.no_canonical_receipt:atomic_json(ROOT/'verification/native_rans_channel.json',report)
    except BaseException as exc:
        atomic_json(output/'status.json',{'state':'failed','active_solvers':0,'error':str(exc),'cases':results});raise
    finally:
        atomic_json(active_file,{**owner,'active':False,'solver_pid':None})

if __name__=='__main__':main()
