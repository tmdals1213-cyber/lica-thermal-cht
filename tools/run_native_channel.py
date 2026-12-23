"""Build/run a bounded real-LICA momentum + thermal verification campaign."""
from pathlib import Path
import argparse,hashlib,json,os,re,subprocess,sys,time
# CLI-only bounded defaults must not override an importing caller's allocation.
if __name__ == '__main__':
    os.environ.update(OMP_NUM_THREADS='2',OMP_DYNAMIC='FALSE',OMP_STACKSIZE='32M',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
ACTIVE_OUTPUT=None
import numpy as np
from lica_thermal.model import build
from lica_thermal.runner import atomic_json,export_lica_bundle
from build_lica import FLAGS

ROUTINES=['GEOM','READGRID','INDICES','INDXFIX','MESHES','PHYSPOS','RK3COEF','LHSINIT',
          'RHSNLHS','RHS','RHSINCORPBC','LHSU','LHSV','LHSW','RETRV_UVW','UCALC','CONVRGE1','ALLO_ARRAY',
          'TRDIAG1','TRDIAG1P','TRDIAG2','TRDIAG3','TRDIAG3P']


def extract(source,names):
    starts=list(re.finditer(r'(?im)^\s*subroutine\s+(\w+)',source));out=[]
    for match in starts:
        if match.group(1).upper() not in names:continue
        # Each selected old-style external routine ends with a bare END.
        end=re.search(r'(?im)^\s*end\s*$',source[match.end():])
        if not end:raise ValueError('Missing routine end')
        out.append((match.group(1).upper(),source[match.start():match.end()+end.end()]))
    if {n for n,_ in out}!=set(names):raise ValueError('Missing LICA routines: '+str(set(names)-{n for n,_ in out}))
    return '\n\n'.join(s for _,s in out)+'\n'


def setup_case(ny):
    return {'schema_version':1,'units':'SI','name':f'Actual LICA startup channel ny={ny}',
      'mesh':{'lower_m':[0,0,0],'upper_m':[.02,.002,.002],'cells':[16,ny,4]},
      'background':{'name':'water','material':'water'},'bodies':[],
      'materials':{'water':{'phase':'fluid','rho_kg_m3':1000,'cp_J_kgK':4180,'k_W_mK':.6,'initial_K':300}},
      'contacts':[],'boundaries':{'xmin':{'type':'advective','inflow_K':300},'xmax':{'type':'advective','inflow_K':300},
      'ymin':{'type':'heat_flux','inward_W_m2':10000},'ymax':{'type':'heat_flux','inward_W_m2':10000},
      'zmin':{'type':'adiabatic'},'zmax':{'type':'adiabatic'}},
      'flow':{'mode':'live_lica','acceleration_m_s2':.01,'nu_m2_s':1e-6},'time':{'step_s':.005,'end_s':2}}


def main():
    global ACTIVE_OUTPUT
    import psutil
    proc=psutil.Process();proc.cpu_affinity(proc.cpu_affinity()[:2])
    if os.name=='nt':proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,required=True);p.add_argument('--compiler',required=True);p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    output=args.output.resolve();output.mkdir(parents=True,exist_ok=False);ACTIVE_OUTPUT=output;builddir=output/'build';builddir.mkdir()
    atomic_json(output/'status.json',{'state':'building','active_solvers':0,'cpu_limit':2})
    env=os.environ.copy();env['PATH']=str(Path(args.compiler).parent)+os.pathsep+env.get('PATH','')
    source=(args.source/'src/lica.f90').read_text(encoding='utf-8');selected=extract(source,ROUTINES)
    header='! Extracted unmodified LICA numerical routines.\n! Original copyright: Haecheon Choi, 2017. Noncommercial use with copyrighted mark.\n'
    (builddir/'lica_operators.f90').write_text(header+selected,encoding='utf-8')
    common=(args.source/'src/mod_common.f90').read_text(encoding='utf-8')
    common=re.sub(r'M1\s*=\s*105,M2\s*=\s*97,M3\s*=\s*97','M1 = 17,M2 = 65,M3 = 5',common,count=1)
    (builddir/'mod_common.f90').write_text(common)
    (builddir/'mod_flowarray.f90').write_bytes((args.source/'src/mod_flowarray.f90').read_bytes())
    stub='''module mod_rotor_motion
 implicit none
 real*8::omega_now=0d0,reference_time=.1d0,physical_diameter=.02d0,reference_speed=.2d0
contains
 real*8 function rotor_sdf(x,y,z)result(phi)
 real*8,intent(in)::x,y,z
 phi=1d0
 end function
end module
module mod_ibm_pressure_neumann
 implicit none
 real*8,allocatable::pressure_gradient(:,:,:,:)
end module
'''
    (builddir/'verification_geometry.f90').write_text(stub)
    for name in ('thermal_core','lica_thermal_bridge'):(builddir/(name+'.f90')).write_bytes((ROOT/'src'/(name+'.f90')).read_bytes())
    (builddir/'startup_channel.f90').write_bytes((ROOT/'src/benchmarks/startup_channel.f90').read_bytes())
    names=['mod_common','mod_flowarray','verification_geometry','thermal_core','lica_thermal_bridge','lica_operators','startup_channel']
    start=time.perf_counter()
    with (builddir/'build.log').open('w') as log:
        for name in names:
            subprocess.run([args.compiler,*FLAGS,'-fmax-stack-var-size=1048576','-fcheck=bounds','-c',name+'.f90','-o',name+'.o'],cwd=builddir,env=env,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=120)
        exe=builddir/'startup_channel.exe';subprocess.run([args.compiler,'-fopenmp','-Wl,--stack,134217728',*[n+'.o' for n in names],'-o',str(exe)],cwd=builddir,env=env,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=120)
    results=[]
    atomic_json(output/'status.json',{'state':'running','active_solvers':1,'cpu_limit':2,'cases':[]})
    for ny in (8,16,32):
        folder=output/f'ny{ny}';folder.mkdir();case=setup_case(ny);model=build(case)
        atomic_json(folder/'case.json',case);export_lica_bundle(model,folder/'thermal_model.bin',.02,.1)
        with (folder/'grid.dat').open('w') as stream:
            stream.write('17 '+str(ny+1)+' 5\n1 .1 .1\n')
            for edge in model.edges:stream.write(' '.join(f'{v/.02:.17g}' for v in edge)+'\n')
        (folder/'benchmark.in').write_text('.005 2 .01 .000001\n')
        with (folder/'solver.log').open('w') as log:subprocess.run([str(exe)],cwd=folder,env=env,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=180)
        profile=np.loadtxt(folder/'velocity_profile.csv',skiprows=1,delimiter=',');y=profile[:,0];u=profile[:,1]
        height=.002;nu=1e-6;acc=.01;tend=2.;odd=np.arange(1,201,2.)
        analytic=acc/(2*nu)*y*(height-y)-4*acc*height**2/(nu*np.pi**3)*np.sum(np.sin(odd[:,None]*np.pi*y[None,:]/height)/odd[:,None]**3*np.exp(-nu*(odd[:,None]*np.pi/height)**2*tend),axis=0)
        error=float(np.linalg.norm(u-analytic)/np.linalg.norm(analytic))
        flow=np.loadtxt(folder/'flow_history.csv',skiprows=1,delimiter=',');thermal=np.loadtxt(folder/'thermal_history.csv',skiprows=1,delimiter=',')
        result={'ny':ny,'velocity_relative_L2':error,'max_divergence_1_s':float(abs(flow[:,4]).max()),
                'temperature_max_K':float(thermal[-1,3]),'max_step_energy_defect_J':float(abs(thermal[:,5]).max()),
                'momentum_solved':True,'steps':len(flow),'physical_time_s':float(flow[-1,1])}
        results.append(result);atomic_json(folder/'result.json',result);atomic_json(output/'status.json',{'state':'running','active_solvers':1,'cpu_limit':2,'cases':results});print(json.dumps(result),flush=True)
    errors=[r['velocity_relative_L2'] for r in results];order=float(np.log(errors[0]/errors[1])/np.log(2))
    report={'passed':errors[2]<.003 and errors[2]<errors[1]<errors[0] and order>1.6 and max(r['max_divergence_1_s'] for r in results)<1e-10
            and max(r['max_step_energy_defect_J'] for r in results)<1e-9 and min(r['temperature_max_K'] for r in results)>300,
            'cases':results,'observed_spatial_order':order,'elapsed_s':time.perf_counter()-start,
            'lica_source_sha256':hashlib.sha256((args.source/'src/lica.f90').read_bytes()).hexdigest(),
            'scope':'Actual LICA RHS/ADI/retrieval/projection update with evolving momentum and temperature; fully developed plane-channel symmetry. No IBM bodies or general pressure-Poisson verification.'}
    atomic_json(ROOT/'verification/native_startup_channel.json',report);atomic_json(output/'status.json',{'state':'complete' if report['passed'] else 'failed','active_solvers':0,**report})
    print(json.dumps({'passed':report['passed'],'order':order}))
    if not report['passed']:raise SystemExit(1)

if __name__=='__main__':
    try:main()
    except BaseException as exc:
        if ACTIVE_OUTPUT is not None:atomic_json(ACTIVE_OUTPUT/'status.json',{'state':'failed','active_solvers':0,'error':str(exc)})
        raise
