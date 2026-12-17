"""Separate platform reproducibility from grid and operating-point sensitivity."""
from pathlib import Path
import os,sys,json,argparse
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np
ROOT=Path(__file__).resolve().parents[1]


def compare(out,local,suffix):
    remote=ROOT/'runs'/('gyroid_hpc_001_base24'+suffix)
    a=json.loads((local/'result.json').read_text());b=json.loads((remote/'result.json').read_text())
    if not a['passed'] or not b['passed']:raise ValueError('Require converged platform pair')
    ta=np.load(local/'temperature.npz')['temperature_K'];tb=np.load(remote/'temperature.npz')['temperature_K']
    if not np.array_equal(np.isfinite(ta),np.isfinite(tb)):raise ValueError('Material support changed across platforms')
    metrics=dict(max_temperature_difference_K=float(np.nanmax(abs(ta-tb))),
        relative_heat_transfer_difference=abs(a['heat_transfer_W']-b['heat_transfer_W'])/a['heat_transfer_W'])
    for name in ('hot','cold'):
        if suffix:
            ao=json.loads((local/(name+'_operator.json')).read_text());bo=json.loads((remote/(name+'_operator.json')).read_text())
            if ao['ghost_topology_sha256']!=bo['ghost_topology_sha256']:raise ValueError('Platform ghost topology differs')
        x=np.load(local/(name+'_checkpoint.npz'));y=np.load(remote/(name+'_checkpoint.npz'))
        error=max(np.max(abs(x['velocity_'+str(d)]-y['velocity_'+str(d)])) for d in range(3))
        scale=max(np.max(abs(x['velocity_'+str(d)])) for d in range(3))
        metrics[name+'_relative_max_velocity_difference']=float(error/scale)
    limits=dict(max_temperature_difference_K=1e-3,relative_heat_transfer_difference=1e-4,
                hot_relative_max_velocity_difference=1e-4,cold_relative_max_velocity_difference=1e-4)
    platform=dict(passed=all(metrics[k]<limits[k] for k in metrics),metrics=metrics,tolerances=limits,
        scope='Windows/GCC14/eight threads vs Linux/GCC7/sixteen threads; implementation reproducibility, not physical accuracy')
    cases=[]
    for tag in ('base24','fine36','flow2x'):
        folder=ROOT/'runs'/('gyroid_hpc_001_'+tag+suffix)
        if not (folder/'result.json').exists():continue
        r=json.loads((folder/'result.json').read_text())
        if not r.get('passed'):continue
        cases.append(dict(case=tag,cells=r['geometry']['cells'],spacing_mm=r['geometry']['spacing_m']*1000,
            mass_flow_each_kg_h=r['streams']['hot']['prescribed_port_net_kg_s']*3600,
            hot_outlet_C=r['streams']['hot']['outlet_K']-273.15,cold_outlet_C=r['streams']['cold']['outlet_K']-273.15,
            heat_W=r['heat_transfer_W'],effectiveness=r['effectiveness'],heat_balance=r['relative_heat_balance'],
            heat_change_vs_base_fraction=r['heat_transfer_W']/b['heat_transfer_W']-1,
            native_residual_max=max(q['nonlinear_residual'] for q in r['flows']),elapsed_s=r['elapsed_s']))
    result=dict(platform_reproducibility=platform,cases=cases,
        scope='Two grid levels establish sensitivity only; no observed order, GCI or mesh-independent validation. Flow-rate changes are a separate physical comparison.')
    out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
    if not platform['passed']:raise RuntimeError('Platform reproducibility tolerance exceeded')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    p.add_argument('--local',type=Path,default=ROOT/'runs/gyroid_surface_cht_002');p.add_argument('--suffix',default='')
    a=p.parse_args();compare(a.output,a.local,a.suffix)
