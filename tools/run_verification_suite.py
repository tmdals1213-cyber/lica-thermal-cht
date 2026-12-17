"""Serial, two-CPU verification of implemented features. Future gates stay pending."""
from pathlib import Path
import argparse,hashlib,json,os,subprocess,sys,time
os.environ.update(OMP_NUM_THREADS='2',OMP_DYNAMIC='FALSE',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from lica_thermal.runner import atomic_json


def main():
    import psutil
    proc=psutil.Process();proc.cpu_affinity(proc.cpu_affinity()[:2])
    if os.name=='nt':proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,required=True);p.add_argument('--compiler',required=True)
    p.add_argument('--vtk-module-dir',type=Path);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--include-native-rans',action='store_true',help='Also run native periodic RANS on three grids with balance, restart and timestep checks')
    p.add_argument('--include-native-open',action='store_true',help='Also run the laminar native open-channel grid, pressure-loss, transient and restart checks')
    p.add_argument('--skip-build',action='store_true',help='Use existing native libraries only after validating their source/dependency hashes')
    a=p.parse_args()
    output=a.output.resolve();output.mkdir(parents=True,exist_ok=False)
    common=['--source',str(a.source.resolve()),'--compiler',a.compiler]
    jobs=[('build_thermal','build_native.py',['--compiler',a.compiler]),
          ('build_sst','build_native.py',['--compiler',a.compiler,'--component','sst2003m']),
          ('build_transport','build_native.py',['--compiler',a.compiler,'--component','transport']),
          ('build_projection','build_native.py',['--compiler',a.compiler,'--component','projection']),
          ('thermal_core','verify_thermal.py',[]),('sst_closure_and_stress','verify_sst.py',[]),
          ('scalar_transport_3d','verify_scalar_transport.py',[]),
          ('scalar_boundary_profiles','verify_scalar_boundaries.py',[]),
          ('open_pressure_projection','verify_pressure_projection.py',[]),
          ('geometry_restart','verify_geometry_restart.py',['--vtk-module-dir',str(a.vtk_module_dir.resolve())] if a.vtk_module_dir else []),
          ('native_adapter','verify_lica_bridge.py',common+['--output',str(output/'bridge')]),
          ('native_laminar_channel','run_native_channel.py',common+['--output',str(output/'native_channel')]),
          ('rans_transport_reference','run_rans_channel.py',['--output',str(output/'rans_channel')]),
          ('dns_model_comparison','compare_channel_dns.py',['--run',str(output/'rans_channel')]),
          ('internal_convection_reference','verify_internal_convection.py',['--rans-run',str(output/'rans_channel'),'--output',str(output/'convection')])]
    if a.include_native_rans:
        jobs.extend([('native_rans_periodic_channel','run_native_rans_channel.py',common+['--output',str(output/'native_rans'),'--grids','64,128,256']),
                     ('native_rans_restart','verify_native_rans_restart.py',['--native-run',str(output/'native_rans'),'--compiler',a.compiler,'--output',str(output/'native_restart')]),
                     ('native_rans_timestep','verify_native_rans_timestep.py',['--native-run',str(output/'native_rans'),'--compiler',a.compiler,'--output',str(output/'native_timestep')]),
                     ('native_rans_refinement','summarize_native_rans_campaign.py',[str(output/'native_rans'),'--require-complete']),
                     ('native_rans_periodic_acceptance','verify_native_periodic_acceptance.py',['--native-run',str(output/'native_rans'),'--restart-run',str(output/'native_restart'),'--timestep-run',str(output/'native_timestep')])])
    if a.include_native_open:
        jobs.extend([('native_open_channel','run_native_open_channel.py',common+['--output',str(output/'native_open')]),
            ('native_open_dynamics','verify_native_open_dynamics.py',common+['--native-run',str(output/'native_open'),'--output',str(output/'open_dynamics')]),
            ('native_open_acceptance','summarize_native_open_channel.py',[str(output/'native_open'),'--dynamics-run',str(output/'open_dynamics')])])
    if a.skip_build:
        for component,source,receipt_name in [('thermal','thermal_core.f90','build.json'),('sst2003m','sst2003m_core.f90','sst2003m_build.json'),('transport','scalar_transport.f90','transport_build.json'),('projection','pressure_projection.f90','projection_build.json')]:
            receipt=json.loads((ROOT/'build'/receipt_name).read_text())
            if receipt['source_sha256']!=hashlib.sha256((ROOT/'src'/source).read_bytes()).hexdigest():
                raise RuntimeError('Existing native library source hash mismatch: '+component)
            for name,digest in receipt.get('dependency_sha256',{}).items():
                if digest!=hashlib.sha256((ROOT/'src'/name).read_bytes()).hexdigest():raise RuntimeError('Native dependency changed: '+name)
            library=ROOT/'build'/(component+'_core.dll' if os.name=='nt' else 'lib'+component+'_core.so')
            if not library.is_file():raise RuntimeError('Missing native library: '+str(library))
        jobs=[job for job in jobs if job[1]!='build_native.py']
    results=[];start=time.perf_counter()
    try:
        for name,script,arguments in jobs:
            atomic_json(output/'status.json',{'state':'running','current_check':name,'active_test_processes':1,'cpu_limit':2,'checks':results})
            tick=time.perf_counter()
            with (output/(name+'.log')).open('w') as log:
                subprocess.run([sys.executable,str(ROOT/'tools'/script),*arguments],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=None if script in ('run_native_rans_channel.py','run_native_open_channel.py','verify_native_open_dynamics.py') else 300)
            results.append({'check':name,'passed':True,'elapsed_s':time.perf_counter()-tick});print(json.dumps(results[-1]),flush=True)
        hashes={str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest()
                for base in ('src','lica_thermal','tools','cases') for f in (ROOT/base).rglob('*') if f.suffix in ('.py','.f90','.json')}
        report={'passed':True,'checks':results,'elapsed_s':time.perf_counter()-start,'cpu_limit':2,'source_sha256':hashes,
                'existing_native_libraries_hash_checked':a.skip_build,
                'native_rans_included':a.include_native_rans,
                'native_open_channel_included':a.include_native_open,
                'unimplemented_gates':['Generic inlet/outlet and immersed-wall RANS coupling','EARSMko2005 implementation','Native RANS heated internal flow','Generic shared IBM material geometry','Sharp-interface coupled CHT'],
                'meaning':'Passing implemented checks is not completion of the pending development gates.'}
        atomic_json(output/'status.json',{'state':'complete','active_test_processes':0,**report});atomic_json(ROOT/'verification/suite.json',report)
    except BaseException as exc:
        atomic_json(output/'status.json',{'state':'failed','active_test_processes':0,'error':str(exc),'checks':results});raise

if __name__=='__main__':main()
