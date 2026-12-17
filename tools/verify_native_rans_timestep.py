"""Compare true native RANS transients at the same physical time on one mesh.

Do not use converged steady profiles to claim temporal accuracy. Each run starts
from the same perturbed field and stops at t=0.1 s, before steady convergence.
"""
from pathlib import Path
import argparse,hashlib,json,os,subprocess,sys,time
os.environ.update(OMP_NUM_THREADS='2',OMP_DYNAMIC='FALSE',OMP_STACKSIZE='32M',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from lica_thermal.runner import atomic_json


def main():
    import psutil
    proc=psutil.Process();proc.cpu_affinity(proc.cpu_affinity()[:2])
    if os.name=='nt':proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--native-run',type=Path,required=True);p.add_argument('--compiler',required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--initial-from',type=Path,help='Compatible case folder containing a perturbed initial field, for a build initialized from older converged results');a=p.parse_args()
    native=a.native_run.resolve();source=sorted(native.glob('half_ny*'),key=lambda f:int(f.name.split('ny')[1]))[0]
    exe=native/'build/native_rans_channel.exe';out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
    env=os.environ.copy();env['PATH']=str(Path(a.compiler).parent)+os.pathsep+env.get('PATH','')
    spec=json.loads((source/'case.json').read_text());parameters=(source/'benchmark.in').read_text().splitlines()[0].split()
    initial_source=a.initial_from.resolve() if a.initial_from else source
    if (initial_source/'grid.dat').read_bytes()!=(source/'grid.dat').read_bytes():raise ValueError('Initial field mesh differs')
    initial_spec=json.loads((initial_source/'case.json').read_text())
    for key in ('model','nu_m2_s','rho_kg_m3','acceleration_m_s2','flow_boundaries'):
        if initial_spec[key]!=spec[key]:raise ValueError(f'Initial field physics differs: {key}')
    if 'perturbed' not in initial_spec['initialization']:raise ValueError('Use a perturbed initial field, not an already converged result')
    reference=np.load(source/'reference_fields.npz');width=np.diff(reference['edges_m']);n=len(width)
    dt_values=[.0005,.00025,.000125];end=.1;profiles=[];records=[];start=time.perf_counter()
    try:
        for index,dt in enumerate(dt_values):
            folder=out/f'dt{index}';folder.mkdir()
            (folder/'grid.dat').write_bytes((source/'grid.dat').read_bytes())
            (folder/'initial.dat').write_bytes((initial_source/'initial.dat').read_bytes())
            case={**spec,'dt_s':dt,'comparison_time_s':end,'initialization':initial_spec['initialization'],
                  'initial_field_sha256':hashlib.sha256((folder/'initial.dat').read_bytes()).hexdigest()}
            case.pop('seed_profile',None);atomic_json(folder/'case.json',case)
            args=parameters.copy();args[0]=f'{dt:.17g}';args[1]=str(round(end/dt))
            signature=hashlib.sha256(json.dumps(case,sort_keys=True).encode()).hexdigest()
            (folder/'benchmark.in').write_text(' '.join(args)+'\n'+signature+'\n')
            atomic_json(out/'status.json',{'state':'running','active_solvers':1,'dt_s':dt,'cpu_limit':2})
            with (folder/'solver.log').open('w') as log:subprocess.run([str(exe)],cwd=folder,env=env,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=180)
            completion=(folder/'completion.dat').read_text().split();flow=np.loadtxt(folder/'rans_history.csv',delimiter=',',skiprows=1)
            if int(completion[1])!=round(end/dt) or abs(flow[-1,1]-end)>1e-10:raise RuntimeError('Transient runs did not reach the same time')
            values=np.loadtxt(folder/'rans_profile.csv',delimiter=',',skiprows=1)[:n]
            profiles.append(values);records.append({'dt_s':dt,'steps':int(completion[1]),'physical_time_s':float(flow[-1,1]),'still_transient':completion[0]=='F','max_divergence_1_s':float(completion[3])})
        metrics={}
        for column,name in ((1,'velocity'),(2,'k'),(3,'omega'),(4,'eddy_viscosity')):
            norm=float(np.sqrt(np.sum(width*profiles[-1][:,column]**2)))
            deltas=[float(np.sqrt(np.sum(width*(profiles[j][:,column]-profiles[j+1][:,column])**2))/norm) for j in (0,1)]
            floor=max(deltas)<1e-10;order=float(np.log2(deltas[0]/deltas[1])) if min(deltas)>0 else None
            accepted=(floor or (order is not None and order>.7 and deltas[1]<deltas[0])) and deltas[1]<.005
            metrics[name]={'coarse_pair_relative_L2':deltas[0],'fine_pair_relative_L2':deltas[1],'observed_order':order,'below_roundoff_comparison_floor':floor,'passed':accepted}
        report={'passed':all(v['passed'] for v in metrics.values()) and all(r['still_transient'] and r['max_divergence_1_s']<1e-8 for r in records),
                'cases':records,'metrics':metrics,'elapsed_s':time.perf_counter()-start,'executable_sha256':hashlib.sha256(exe.read_bytes()).hexdigest(),
                'initial_field_sha256':hashlib.sha256((initial_source/'initial.dat').read_bytes()).hexdigest(),
                'acceptance':{'minimum_observed_order':.7,'fine_pair_relative_L2_max':.005,'same_physical_time_s':end},
                'scope':'Transient native periodic-channel timestep self-convergence on one mesh; not an exact unsteady SST solution or general-flow validation.'}
        atomic_json(out/'status.json',{'state':'complete' if report['passed'] else 'failed','active_solvers':0,**report});atomic_json(ROOT/'verification/native_rans_timestep.json',report);print(json.dumps(report))
        if not report['passed']:raise SystemExit(1)
    except BaseException as exc:
        if not (out/'status.json').exists() or json.loads((out/'status.json').read_text()).get('state')=='running':atomic_json(out/'status.json',{'state':'failed','active_solvers':0,'error':str(exc)})
        raise

if __name__=='__main__':main()
