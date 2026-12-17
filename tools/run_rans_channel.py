"""Run true wall-normal U/k/omega transport with native SST closure, on 3 grids."""
from pathlib import Path
import argparse,json,os,sys,time
os.environ.update(OMP_NUM_THREADS='2',OMP_DYNAMIC='FALSE',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from lica_thermal.channel_rans import solve_channel
from lica_thermal.runner import atomic_json


def main():
    import psutil
    proc=psutil.Process();proc.cpu_affinity(proc.cpu_affinity()[:2])
    if os.name=='nt':proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--case',type=Path,default=ROOT/'cases/rans_channel.json');p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    output=a.output.resolve();output.mkdir(parents=True,exist_ok=False);spec=json.loads(a.case.read_text());atomic_json(output/'case.json',spec)
    results=[];start=time.perf_counter()
    try:
        for n in spec['grids']:
            folder=output/f'ny{n}';folder.mkdir()
            def progress(record):
                atomic_json(output/'status.json',{'state':'running','active_solvers':1,'cpu_limit':2,'grid':n,**record,'completed_grids':results})
            result,fields,history=solve_channel(spec,n,progress);result['cells']=n;results.append(result)
            atomic_json(folder/'result.json',result);atomic_json(folder/'history.json',history);np.savez_compressed(folder/'fields.npz',**fields)
            np.savetxt(folder/'profile.csv',np.column_stack([fields[k] for k in ('y_m','u_m_s','k_m2_s2','omega_1_s','nu_t_m2_s','y_plus','u_plus')]),delimiter=',',header='y_m,u_m_s,k_m2_s2,omega_1_s,nu_t_m2_s,y_plus,u_plus',comments='')
            print(json.dumps(result),flush=True)
            if not result['passed']:raise RuntimeError('Channel did not satisfy convergence/physics checks')
        ub_change=abs(results[-1]['bulk_velocity_m_s']/results[-2]['bulk_velocity_m_s']-1)
        cf_change=abs(results[-1]['friction_coefficient']/results[-2]['friction_coefficient']-1)
        limits=spec['acceptance'];passed=ub_change<limits['fine_pair_bulk_change_max'] and cf_change<limits['fine_pair_cf_change_max']
        report={'passed':passed,'cases':results,'fine_pair_bulk_relative_change':ub_change,'fine_pair_cf_relative_change':cf_change,'elapsed_s':time.perf_counter()-start,
                'scope':'SST-2003m wall-normal coupled U/k/omega transport, prescribed pressure gradient; no prescribed velocity or turbulence profiles. Python FV/SciPy transport reference with native Fortran closure. Not yet 3D LICA RANS, no EARSM or heat equation in this case.',
                'external_reference_validation':'pending; no DNS/experimental accuracy claim'}
        atomic_json(output/'status.json',{'state':'complete' if passed else 'failed','active_solvers':0,**report})
        atomic_json(ROOT/'verification/rans_channel.json',report)
        if not passed:raise RuntimeError('RANS channel grid sensitivity not yet acceptable')
    except BaseException as exc:
        atomic_json(output/'status.json',{'state':'failed','active_solvers':0,'error':str(exc),'completed_grids':results})
        raise

if __name__=='__main__':main()
