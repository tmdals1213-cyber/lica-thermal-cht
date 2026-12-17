"""Check two-passage topology, exact reflection, heat coupling and distance reuse."""
from pathlib import Path
import os,sys,json
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='8')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import psutil
from scipy.sparse.linalg import spilu,LinearOperator,gmres
from lica_thermal.gyroid_exchanger import make_geometry,check_package,reflect_faces,combine_flows,WATER
from lica_thermal.shared_geometry import wall_distances,lattice_wall_distances
from lica_thermal.model import build,inside
from lica_thermal.cht import native_channel,assemble,load
from lica_thermal.runner import atomic_json


def main():
    proc=psutil.Process();proc.cpu_affinity(list(range(16,24)));proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    checks=[];prepared=ROOT/'verification/water_gyroid_smoke_prepared_001';run=ROOT/'verification/water_gyroid_smoke_001'
    check_package(prepared)
    audits=[]
    for n in (12,24,48):
        _,_,audit=make_geometry(n);audits.append(audit)
    checks.append('two isolated through-passages and a connected enclosure at 12/24/48 cells per period')
    for folder in [ROOT/'runs/cylindrical_pin_002',run/'hot_flow/case']:
        m=build(load(folder/'thermal_model.json'));slow=wall_distances(m);fast=lattice_wall_distances(m)
        assert np.allclose(slow,fast,rtol=2e-13,atol=2e-16)
    checks.append('half-cell lattice distances agree with exact rectangle distances on curved and porous masks')
    spec=load(prepared/'thermal_model.json');m=build(spec)
    with np.load(prepared/'regions.npz') as a:region=a['region']
    hot=native_channel(run/'hot_flow',require_steady=False);cold=native_channel(run/'cold_flow',require_steady=False)
    reflected=reflect_faces(cold[2]);twice=reflect_faces(reflected)
    assert all(np.array_equal(a,b) for a,b in zip(cold[2],twice))
    def div(v):return sum(np.diff(v[a],axis=a)/np.diff(m.edges[a]).reshape(tuple(-1 if b==a else 1 for b in range(3))) for a in range(3))
    assert np.allclose(div(reflected),div(cold[2])[::-1],rtol=0,atol=1e-12)
    checks.append('cold staggered-face reflection is an involution and preserves cell divergence')
    faces,nut=combine_flows(region,hot[2],cold[2],hot[3],cold[3])
    p=assemble(m,faces,nut,WATER['rho_kg_m3'],WATER['cp_J_kgK'],.9,{},periodic_z=False)
    A=(p.conduction-p.transport).tocsr();b=m.source+p.advective_source
    T0=302.3;ilu=spilu(A.tocsc(),drop_tol=1e-4,fill_factor=8)
    d,info=gmres(A,b-A@np.full(m.n,T0),M=LinearOperator(A.shape,ilu.solve),rtol=1e-10,atol=1e-12,restart=60)
    with np.load(run/'fields.npz') as a:expected=a['temperature_K'].ravel(order='F')
    error=float(np.max(abs(d+T0-expected)));assert info==0 and error<1e-6
    checks.append('fine-grid iterative thermal algorithm agrees with the direct coupled solution')
    spec['boundaries']['xmin']['inflow_K']=305.;spec['boundaries']['xmax']['inflow_K']=305.
    uniform=build(spec);p=assemble(uniform,faces,nut,WATER['rho_kg_m3'],WATER['cp_J_kgK'],.9,{},periodic_z=False)
    err=float(np.max(abs((p.conduction-p.transport)@np.full(m.n,305.)-uniform.source-p.advective_source)))
    assert err<1e-7
    checks.append('equal inlet temperatures preserve the uniform equilibrium on the actual two-flow field')
    xyz=list(np.meshgrid(*[(e[1:]+e[:-1])/2 for e in m.edges],indexing='ij'));xyz[0]=xyz[0]+1e-5
    try:inside(spec['bodies'][0]['geometry'],xyz,ROOT)
    except ValueError:pass
    else:raise AssertionError('Mismatched cell-mask coordinates accepted')
    checks.append('cell mask rejects coordinate mismatch')
    r=load(run/'result.json')
    assert r['state']=='smoke_only_not_steady' and not r['passed'] and r['relative_heat_balance']<1e-8
    assert r['streams']['hot']['inlet']['side']=='xmin' and r['streams']['cold']['inlet']['side']=='xmax'
    for name in ('hot','cold'):
        resource=load(run/name.__add__('_flow')/'resources.json')
        assert resource['cpu_limit']==8 and resource['cpu_affinity']==list(range(16,24))
    checks.append('actual native two-stream execution, opposite inlets, energy balance and eight-CPU limits')
    result=dict(passed=True,checks=checks,geometry_audits=audits,iterative_temperature_error_K=error,
        uniform_equilibrium_residual_W=err,scope='Implementation and conservation checks only; short flow is not a converged performance result')
    atomic_json(ROOT/'verification/water_gyroid_implementation_001.json',result)
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
