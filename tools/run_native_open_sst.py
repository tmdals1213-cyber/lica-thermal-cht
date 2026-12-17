"""Transfer verified native SST profiles to actual LICA inlet/outlet flow."""
from pathlib import Path
import argparse,hashlib,json,os,re,subprocess,sys,time
os.environ.update(OMP_NUM_THREADS='2',OMP_DYNAMIC='FALSE',OMP_STACKSIZE='32M',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from lica_thermal.runner import atomic_json
from run_native_channel import extract,ROUTINES
from build_lica import FLAGS


def build(source,compiler,folder,env,nx,max_half):
    folder.mkdir();original=source/'src'
    common=(original/'mod_common.f90').read_text()
    common=re.sub(r'M1\s*=\s*105,M2\s*=\s*97,M3\s*=\s*97',f'M1 = {nx+1},M2 = {2*max_half+1},M3 = 5',common,count=1)
    (folder/'mod_common.f90').write_text(common);(folder/'mod_flowarray.f90').write_bytes((original/'mod_flowarray.f90').read_bytes())
    prefix='! Original LICA copyright Haecheon Choi 2017; noncommercial use with copyrighted mark.\n'
    (folder/'lica_operators.f90').write_text(prefix+extract((original/'lica.f90').read_text(),ROUTINES))
    (folder/'lica_stress_operators.f90').write_text(prefix+extract((original/'lica_sgs.f90').read_text(),['NUTINTERPOL','RHSSGS']))
    (folder/'pressure_field.f90').write_text('module mod_ibm_pressure_neumann\nimplicit none\nreal*8,allocatable::pressure_gradient(:,:,:,:)\nend module\n')
    for name in ('thermal_core','pressure_projection','scalar_transport','sst2003m_core','lica_open_channel','lica_rans_channel'):
        (folder/(name+'.f90')).write_bytes((ROOT/'src'/(name+'.f90')).read_bytes())
    helpers='subroutine CONVBC'+(ROOT/'src/benchmarks/open_channel_native.f90').read_text().split('\nsubroutine CONVBC',1)[1]
    helpers=re.sub(r'(?is)subroutine RHSSGS\b.*?end subroutine','',helpers)
    (folder/'open_sst_native.f90').write_text((ROOT/'src/benchmarks/open_sst_native.f90').read_text()+'\n'+helpers)
    names=['mod_common','mod_flowarray','pressure_field','thermal_core','pressure_projection','scalar_transport','sst2003m_core','lica_open_channel','lica_rans_channel','lica_operators','lica_stress_operators','open_sst_native']
    with (folder/'build.log').open('w') as log:
        for name in names:
            subprocess.run([compiler,*FLAGS,'-fmax-stack-var-size=1048576','-fcheck=bounds','-c',name+'.f90','-o',name+'.o'],cwd=folder,env=env,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=120)
        exe=folder/'native_open_sst.exe'
        subprocess.run([compiler,'-fopenmp','-Wl,--stack,134217728',*[n+'.o' for n in names],'-o',str(exe)],cwd=folder,env=env,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=120)
    atomic_json(folder/'provenance.json',{'original_source_sha256':{name:hashlib.sha256((original/(name+'.f90')).read_bytes()).hexdigest() for name in ('mod_common','mod_flowarray','lica','lica_sgs')},
        'compiled_source_sha256':{name:hashlib.sha256((folder/(name+'.f90')).read_bytes()).hexdigest() for name in names},
        'scope':'Original momentum/stress operators, isolated open pressure/SST bridge and boundary helpers. No SGS closure or filter; legacy ILES only activates variable-viscosity/stress operators.'})
    return exe


def audit(folder,reference,edges):
    config=json.loads((folder/'case.json').read_text());nx,ny,nz=config['shape'];rho=config['rho_kg_m3'];acc=config['reference_pressure_acceleration_m_s2']
    values=np.loadtxt(folder/'open_sst_fields.csv',delimiter=',',skiprows=1)
    if values.shape!=(nx*ny*nz,11) or not np.isfinite(values).all():raise ValueError('Incomplete/nonfinite open SST field')
    grid=values.reshape(nx,ny,nz,11,order='F');dy=np.diff(edges[1]);weights=np.tile(np.repeat(dy,nx),nz)
    metrics={}
    for column,refcolumn,key in ((3,1,'velocity'),(8,2,'k'),(9,3,'omega'),(10,4,'eddy_viscosity')):
        expected=np.tile(np.repeat(reference[:,refcolumn],nx),nz)
        metrics[key]=float(np.sqrt(np.sum(weights*(values[:,column]-expected)**2)/np.sum(weights*expected**2)))
    expected_p=rho*acc*(edges[0][-1]-values[:,0]);pressure_error=float(np.sqrt(np.sum(weights*(values[:,6]-expected_p)**2)/np.sum(weights*expected_p**2)))
    start=values[:,0]==values[:,0].min();end=values[:,0]==values[:,0].max()
    pressure_drop=float(np.average(values[start,6],weights=weights[start])-np.average(values[end,6],weights=weights[end]))
    expected_drop=rho*acc*(values[:,0].max()-values[:,0].min())
    identity=float(abs(values[:,6]-values[:,7]-2*rho*values[:,8]/3).max())
    visc=np.loadtxt(folder/'inlet_viscosity.csv',delimiter=',',skiprows=1)
    nut=grid[0,:,:,10];expected_xz=.5*(nut[:,0]+nut[:,-1]);expected_xy=np.zeros(ny)
    expected_xy[1:]=(dy[:-1]*nut[1:,0]+dy[1:]*nut[:-1,0])/(dy[:-1]+dy[1:])
    stress_error=float(max(abs(visc[:,1]-expected_xz).max(),abs(visc[:,2]-expected_xy).max()))
    complete=(folder/'completion.dat').read_text().split()
    result={'half_channel_cells':ny//2,'mode':config['mode'],'shape':[nx,ny,nz],
        'converged':complete[0]=='T','steps':int(complete[1]),'max_step_change':float(complete[2]),
        'max_divergence_1_s':float(complete[3]),'max_relative_flux_defect':float(complete[4]),'max_scalar_flux_defect':float(complete[5]),
        'minimum_k_m2_s2':float(complete[6]),'minimum_omega_1_s':float(complete[7]),
        'extra_pressure_defect_corrections':int(complete[8]),
        'minimum_outlet_velocity_during_run_m_s':float(complete[9]),'steps_with_outlet_backflow':int(complete[10]),
        'maximum_reverse_outlet_flux_over_inlet_flux':float(complete[11]),'final_minimum_outlet_velocity_m_s':float(complete[12]),
        'profile_L2_vs_verified_periodic_inlet':metrics,'bulk_velocity_m_s':float(np.average(values[:,3],weights=weights)),
        'pressure_modified_L2_vs_linear_solution':pressure_error,'pressure_drop_modified_Pa':pressure_drop,'expected_pressure_drop_Pa':expected_drop,
        'pressure_drop_relative_error':float(abs(pressure_drop/expected_drop-1)),
        'pressure_static_modified_identity_max_error_Pa':identity,'inlet_viscosity_interpolation_max_error_m2_s':stress_error,
        'quadratic_open_x_gradient_max_error':float((folder/'inlet_gradient_test.dat').read_text()),
        'native_momentum_pressure_k_omega_executed':True,'body_acceleration_applied':False}
    result['passed']=result['converged'] and max(metrics.values())<1e-4 and pressure_error<1e-3 and result['pressure_drop_relative_error']<1e-3 and identity<1e-10 and stress_error<1e-12 and result['quadratic_open_x_gradient_max_error']<1e-9 and result['max_relative_flux_defect']<1e-8 and result['max_divergence_1_s']<1e-7 and result['minimum_k_m2_s2']>0 and result['minimum_omega_1_s']>0 and result['final_minimum_outlet_velocity_m_s']>0
    return result


def main():
    import psutil
    proc=psutil.Process();proc.cpu_affinity(proc.cpu_affinity()[:2])
    if os.name=='nt':proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,required=True);p.add_argument('--compiler',required=True)
    p.add_argument('--periodic-run',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--half-grids',default='64')
    p.add_argument('--nx',type=int,default=8);p.add_argument('--dt',type=float,default=.0002);p.add_argument('--max-steps',type=int,default=2000)
    p.add_argument('--build-half-grid',type=int,help='Allocated half-height for a source-identical build across focused mesh campaigns')
    p.add_argument('--outlet-backflow-reference',action='store_true',help='Explicitly prescribe periodic-reference k/omega for fluid entering through the outlet; zero diffusive flux remains')
    p.add_argument('--wall-seconds',type=float,default=1800);p.add_argument('--mode',choices=('preserve','recover','both'),default='both');a=p.parse_args()
    grids=[int(n) for n in a.half_grids.split(',')]
    allocated_half=max(grids) if a.build_half_grid is None else a.build_half_grid
    if allocated_half<max(grids):raise ValueError('Build allocation is smaller than requested grids')
    if a.nx<4 or min(grids)<4 or a.dt<=0 or a.max_steps<40 or a.wall_seconds<=0:raise ValueError('Invalid controls')
    active_file=ROOT/'runs/active_run.json'
    if active_file.exists():
        old=json.loads(active_file.read_text())
        if old.get('active') and old.get('runner_pid'):
            try:
                other=psutil.Process(old['runner_pid'])
                if abs(other.create_time()-old['runner_create_time'])<1e-3:raise RuntimeError('Another native verification runner is active')
            except psutil.NoSuchProcess:pass
    out=a.output.resolve();out.mkdir(parents=True,exist_ok=False);results=[];start=time.perf_counter()
    owner={'active':True,'run':str(out),'runner_pid':os.getpid(),'runner_create_time':proc.create_time()};atomic_json(active_file,owner)
    env=os.environ.copy();env['PATH']=str(Path(a.compiler).parent)+os.pathsep+env.get('PATH','')
    try:
        atomic_json(out/'status.json',{'state':'building','active_solvers':0,'cpu_limit':2})
        exe=build(a.source,a.compiler,out/'build',env,a.nx,allocated_half);provenance=json.loads((out/'build/provenance.json').read_text())
        for half in grids:
            source=a.periodic_run.resolve()/f'half_ny{half}';original=json.loads((source/'case.json').read_text())
            if not json.loads((source/'result.json').read_text()).get('passed'):raise ValueError('Inlet source must be an accepted native case')
            reference=np.loadtxt(source/'rans_profile.csv',delimiter=',',skiprows=1)
            y=np.array([float(v)*.02 for v in (source/'grid.dat').read_text().splitlines()[3].split()])
            edges=[np.linspace(0,.04,a.nx+1),y,np.linspace(0,.02,5)]
            for mode in (('preserve','recover') if a.mode=='both' else (a.mode,)):
                folder=out/f'half_ny{half}_{mode}';folder.mkdir()
                np.savetxt(folder/'inlet.dat',reference[:,1],fmt='%.17g');np.savetxt(folder/'turbulence_inlet.dat',reference[:,2:4],fmt='%.17g')
                input_files=['grid.dat','inlet.dat','turbulence_inlet.dat']
                if a.outlet_backflow_reference:
                    np.savetxt(folder/'outlet_turbulence.dat',reference[:,2:4],fmt='%.17g');input_files.append('outlet_turbulence.dat')
                with (folder/'grid.dat').open('w') as f:
                    f.write(f'{a.nx+1} {2*half+1} 5\n2 1 1\n')
                    for e in edges:f.write(' '.join(f'{v/.02:.17g}' for v in e)+'\n')
                factors=[1.,1.,1.,1.] if mode=='preserve' else [.95,.85,1.1,0.]
                config={'model':'SST-2003m','mode':mode,'shape':[a.nx,2*half,4],'nu_m2_s':original['nu_m2_s'],'rho_kg_m3':original['rho_kg_m3'],
                    'reference_pressure_acceleration_m_s2':original['acceleration_m_s2'],'body_acceleration_applied':False,'dt_s':a.dt,
                    'pressure_linear_relative_tolerance':1e-11,'maximum_allowed_divergence_1_s':1e-7,
                    'pressure_defect_refinement_target_1_s':1e-9,'maximum_projection_solves_per_stage':3,
                    'initial_U_k_omega_pressure_factors':factors,'pressure_variable':'p_modified = p_static + 2*rho*k/3; isotropic stress absorbed once',
                    'outlet_backflow_reference_prescribed':a.outlet_backflow_reference,
                    'boundary_scope':'Planar y walls, periodic z; fixed U/k/omega inlet; zero diffusive scalar outlet flux; modified-pressure outlet; incoming outlet k/omega require explicit external profiles',
                    'inlet_reference':str(source),'inlet_reference_sha256':hashlib.sha256((source/'rans_profile.csv').read_bytes()).hexdigest(),
                    'input_sha256':{name:hashlib.sha256((folder/name).read_bytes()).hexdigest() for name in input_files},
                    'checkpoint_build_layout':[a.nx+1,2*allocated_half+1,5],'compiled_source_sha256':provenance['compiled_source_sha256']}
                signature=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest();atomic_json(folder/'case.json',config)
                (folder/'benchmark.in').write_text(f"{a.dt} {a.max_steps} {config['nu_m2_s']} {config['rho_kg_m3']} "+' '.join(map(str,factors))+f" {config['reference_pressure_acceleration_m_s2']}\n{signature}\n")
                atomic_json(out/'status.json',{'state':'running','active_solvers':1,'cpu_limit':2,'case':folder.name,'completed_cases':results})
                with (folder/'solver.log').open('w') as log:
                    with subprocess.Popen([str(exe)],cwd=folder,env=env,stdout=log,stderr=subprocess.STDOUT) as child:
                        atomic_json(active_file,{**owner,'solver_pid':child.pid,'case_folder':str(folder)})
                        try:code=child.wait(timeout=a.wall_seconds)
                        except subprocess.TimeoutExpired:
                            (folder/'STOP_AFTER_STEP').write_text('SST opening watchdog reached; checkpoint is not acceptance.\n')
                            try:child.wait(timeout=30)
                            except subprocess.TimeoutExpired:child.kill();child.wait()
                            raise RuntimeError('Open SST watchdog reached; checkpoint retained')
                        if code:raise subprocess.CalledProcessError(code,str(exe))
                result=audit(folder,reference,edges);atomic_json(folder/'result.json',result);results.append(result);print(json.dumps(result),flush=True)
                if not result['passed']:raise RuntimeError('Open SST transfer acceptance failed; logs and fields retained')
        report={'passed':True,'cases':results,'elapsed_s':time.perf_counter()-start,
            'scope':'Native original LICA momentum/stress, incremental modified pressure and actual k/omega transport with open x boundaries. Fully-developed periodic-profile transfer only; general inlet/entrance and grid/time/restart gates remain separate.'}
        atomic_json(out/'status.json',{'state':'complete','active_solvers':0,**report});atomic_json(ROOT/'verification/native_open_sst.json',report)
    except BaseException as exc:
        atomic_json(out/'status.json',{'state':'failed','active_solvers':0,'error':str(exc),'cases':results});raise
    finally:atomic_json(active_file,{**owner,'active':False,'solver_pid':None})


if __name__=='__main__':main()
