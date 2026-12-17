"""Run two isolated native water flows and one common solid/fluid energy solve."""
from pathlib import Path
import argparse,json,os,sys,time,shutil
os.environ.update(OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_DYNAMIC='FALSE',OMP_STACKSIZE='32M')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import psutil
from scipy.sparse.linalg import spsolve,spilu,LinearOperator,gmres
from lica_thermal.gyroid_exchanger import prepare,check_package,combine_flows,WATER
from lica_thermal.model import build
from lica_thermal.cht import native_channel,assemble,interface_report,load,sha
from lica_thermal.runner import atomic_json
from run_native_solid import execute
from build_native_solid import build_solid
from native_build_cache import NativeBuildCache


def energy_solve(prepared,flows,out,require_steady=True):
    study=load(prepared/'study.json');spec=load(prepared/'thermal_model.json');model=build(spec)
    with np.load(prepared/'regions.npz') as a:region=a['region'].copy()
    imported=[native_channel(flows[name],require_steady=require_steady) for name in ('hot','cold')]
    hot,cold=imported
    faces,nut=combine_flows(region,hot[2],cold[2],hot[3],cold[3])
    # Native periodic-z faces are entirely solid; thus their flow is zero. The
    # actual heat problem uses insulated enclosure faces, not a periodic wall.
    if np.max(abs(faces[2][:,:,[0,-1]]))>1e-14:raise ValueError('Outer enclosure leaks through z')
    record=dict(velocity_origin='Two original LICA native solutions, cold staggered faces reflected exactly',
                hot=hot[4],cold=cold[4],thermal_feedback_to_momentum=False,
                reason='Fixed incompressible water properties and fixed geometry decouple hydrodynamics from temperature')
    problem=assemble(model,faces,nut,WATER['rho_kg_m3'],WATER['cp_J_kgK'],.9,record,periodic_z=False,
                     geometry='Two isolated water regions and their one shared whole-cell conducting wall')
    A=(problem.conduction-problem.transport).tocsr();b=model.source+problem.advective_source
    reference=.5*(study['hot_inlet_K']+study['cold_inlet_K']);rhs=b-A@np.full(model.n,reference)
    started=time.monotonic();residuals=[]
    if model.n<=100000:
        delta=spsolve(A,rhs);method='direct sparse';info=0
    else:
        if psutil.virtual_memory().available<16*2**30:raise RuntimeError('Insufficient free memory for fine thermal solve; inputs retained')
        ilu=spilu(A.tocsc(),drop_tol=1e-4,fill_factor=8)
        M=LinearOperator(A.shape,ilu.solve)
        def progress(value):
            residuals.append(float(value))
            if len(residuals)%10==0:atomic_json(out/'thermal_progress.json',dict(state='solving',iterations=len(residuals),preconditioned_residual=float(value)))
        delta,info=gmres(A,rhs,M=M,rtol=1e-10,atol=1e-12,restart=60,maxiter=300,callback=progress,callback_type='pr_norm')
        method='GMRES with incomplete LU'
    if info:raise RuntimeError(f'Thermal linear solve did not converge: {info}')
    temp=delta+reference
    residual=float(np.max(abs(A@temp-b)/np.maximum(abs(A)@abs(temp)+abs(b),1e-30)))
    if not np.isfinite(temp).all() or residual>1e-9:raise RuntimeError('Thermal residual/finite check failed')
    if temp.min()<study['cold_inlet_K']-1e-6 or temp.max()>study['hot_inlet_K']+1e-6:
        raise RuntimeError('Thermal field exceeds inlet temperature bounds')
    T=temp.reshape(model.shape,order='F');rho=WATER['rho_kg_m3'];cp=WATER['cp_J_kgK']
    area=np.diff(model.edges[1])[:,None]*np.diff(model.edges[2])[None,:]
    details={}
    for name,phase,inlet_side,Tin in [('hot',1,0,study['hot_inlet_K']),('cold',2,1,study['cold_inlet_K'])]:
        sides=[]
        for side,cell,face in [(0,0,0),(1,-1,-1)]:
            mask=region[cell]==phase;q=faces[0][face]*area*rho*(-1 if side==0 else 1)
            if side==inlet_side:
                if np.any(q[mask]>1e-12):raise RuntimeError('Prescribed inlet has reverse flow')
                m=float(-q[mask].sum());bulk=Tin
            else:
                if np.any(q[mask]<-1e-12):raise RuntimeError('Outlet backflow requires a larger port extension')
                m=float(q[mask].sum());bulk=float(np.sum(q[mask]*T[cell][mask])/m)
            sides.append(dict(side='xmin' if side==0 else 'xmax',mass_kg_s=m,bulk_K=bulk))
        si,so=sides[inlet_side],sides[1-inlet_side]
        defect=abs(si['mass_kg_s']-so['mass_kg_s'])/si['mass_kg_s']
        if defect>1e-8:raise RuntimeError(name+' mass balance failed')
        qfluid=cp*(so['mass_kg_s']*(so['bulk_K']-reference)-si['mass_kg_s']*(Tin-reference))
        # Static pressure difference between first/last cell planes in native
        # stream coordinates. These include the straight port extensions.
        native=flows[name];cfg,edges,v,_,_=imported[0 if name=='hot' else 1]
        fields=np.loadtxt(native/'case/open_sst_fields.csv',delimiter=',',skiprows=1).reshape((*model.shape,11),order='F')
        p=fields[...,7];vm=[.5*(a.take(range(a.shape[j]-1),axis=j)+a.take(range(1,a.shape[j]),axis=j)) for j,a in enumerate(v)]
        pt=p+.5*rho*sum(a*a for a in vm)
        means=[]
        for i in (0,-1):
            weights=np.maximum(vm[0][i],0)*rho*area
            means.append(float(np.sum(pt[i]*weights)/weights.sum()))
        details[name]=dict(inlet=si,outlet=so,heat_gained_W=qfluid,relative_mass_defect=defect,
            total_pressure_difference_Pa=means[0]-means[1],pressure_scope='First/last cell planes including straight extensions; not isolated core pressure loss')
    Qh=-details['hot']['heat_gained_W'];Qc=details['cold']['heat_gained_W']
    balance=abs(Qh-Qc)/max(abs(Qh),abs(Qc),1e-12)
    if min(Qh,Qc)<=0 or balance>1e-7:raise RuntimeError('Hot/cold energy balance failed')
    if abs(details['hot']['inlet']['mass_kg_s']-study['mass_flow_each_kg_s'])>1e-10:raise RuntimeError('Hot inlet flow differs from specified flow')
    if abs(details['cold']['inlet']['mass_kg_s']-study['mass_flow_each_kg_s'])>1e-10:raise RuntimeError('Cold inlet flow differs from specified flow')
    interface=interface_report(problem,temp)
    by_stream={}
    for name,phase in [('hot',1),('cold',2)]:
        selected=region.ravel(order='F')[problem.interface['fluid']]==phase
        power=float(np.sum(interface['interface_flux_W_m2'][selected]*problem.interface['area'][selected]))
        by_stream[name]=power
        if abs(power+details[name]['heat_gained_W'])>1e-6*max(Qh,Qc):raise RuntimeError('Stream/interface heat mismatch')
    Q=.5*(Qh+Qc);capacity=cp*min(details[n]['inlet']['mass_kg_s'] for n in details)
    effectiveness=Q/(capacity*(study['hot_inlet_K']-study['cold_inlet_K']))
    if not 0<effectiveness<=1+1e-8:raise RuntimeError('Invalid exchanger effectiveness')
    u=[.5*(v.take(range(v.shape[a]-1),axis=a)+v.take(range(1,v.shape[a]),axis=a)) for a,v in enumerate(faces)]
    saved=dict(temperature_K=T,region=region,solid_mask=region==0,nu_t_m2_s=nut,
               u_m_s=u[0],v_m_s=u[1],w_m_s=u[2],**{'edges_'+a:e for a,e in zip('xyz',model.edges)})
    saved.update({'face_velocity_'+str(a):v for a,v in enumerate(faces)})
    np.savez_compressed(out/'fields.npz',**saved)
    report=dict(passed=bool(require_steady),state='complete' if require_steady else 'smoke_only_not_steady',
        streams=details,heat_transfer_W=Q,effectiveness=effectiveness,relative_heat_balance=balance,
        interface_fluid_to_solid_W=by_stream,thermal_scaled_residual=residual,
        temperature_min_K=float(temp.min()),temperature_max_K=float(temp.max()),
        thermal_solver=method,thermal_seconds=time.monotonic()-started,thermal_iterations=len(residuals),
        shape=list(model.shape),active_solvers=0,study=study,flow_provenance=record,
        scope='Stationary counterflow water-water CHT; actual independent native flow fields coupled through one energy system. Constant 30 C water properties, whole-cell walls, no buoyancy/phase change, no mesh-independence or experimental-reproduction claim.')
    atomic_json(out/'result.json',report);atomic_json(out/'status.json',report)
    return report


def run(prepared,out,stop_steps=None,parent_owner=None):
    prepared=Path(prepared).resolve();out=Path(out).resolve();check_package(prepared)
    study=load(prepared/'study.json');proc=psutil.Process();cpus=study['resources']['cpu_affinity']
    if not set(cpus)<=set(proc.cpu_affinity()) or len(cpus)>12:raise ValueError('Requested CPU allocation not available')
    proc.cpu_affinity(cpus)
    if os.name=='nt':proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    if psutil.virtual_memory().available<16*2**30:raise RuntimeError('Less than 16 GiB free; do not launch a water job')
    for path in (ROOT/'runs').glob('active*.json'):
        owner=load(path)
        if owner.get('active'):
            try:p=psutil.Process(owner['runner_pid'])
            except psutil.NoSuchProcess:continue
            if abs(p.create_time()-owner['runner_create_time'])<.001:
                allowed=(parent_owner is not None and owner==parent_owner and p.pid==proc.pid
                         and str(out) in owner.get('children',[]))
                if not allowed:raise RuntimeError('Another project controller owns '+str(path))
    out.mkdir(parents=True,exist_ok=False)
    owner=dict(active=True,role='serial_water_exchanger',run=str(out),runner_pid=proc.pid,
               runner_create_time=proc.create_time(),cpu_affinity=cpus,cpu_limit=len(cpus))
    active=ROOT/'runs/active_run.json';atomic_json(active,owner);started=time.monotonic()
    code=[]
    for pattern in ('lica_thermal/*.py','src/*.f90','src/benchmarks/*.f90'):
        code.extend(ROOT.glob(pattern))
    code.extend(ROOT/'tools'/n for n in ['run_water_gyroid.py','run_native_solid.py','build_native_solid.py',
        'native_build_cache.py','build_lica.py','run_native_channel.py','run_native_sst_entrance.py'])
    hashes={str(p.relative_to(ROOT)):sha(p) for p in code}
    atomic_json(out/'frozen_sources.json',hashes)
    for rel in hashes:
        dst=out/'source_snapshot'/rel;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/rel,dst)
    def guard():
        check_package(prepared)
        changed=[n for n,v in hashes.items() if sha(ROOT/n)!=v]
        if changed:raise RuntimeError('Guarded solver source changed: '+str(changed))
    local=load(ROOT/'private/local_environment.json');source=Path(local['lica_source']);compiler=local['compiler']
    shape=load(prepared/'geometry_audit.json')['shape']
    cache=NativeBuildCache(ROOT,out/'native_build_cache',source,compiler,shape,build_solid)
    atomic_json(out/'study.json',study);atomic_json(out/'input_package.json',dict(prepared=str(prepared),manifest=load(prepared/'manifest.json')))
    atomic_json(out/'resources.json',dict(**study['resources'],available_GiB=psutil.virtual_memory().available/2**30))
    flows={}
    try:
        for name in ('hot','cold'):
            guard();atomic_json(out/'status.json',dict(state='solving_'+name+'_water',active_solvers=1,threads=len(cpus)))
            flows[name]=out/(name+'_flow')
            r=execute(prepared/(name+'_flow.json'),source,compiler,flows[name],stop_steps=stop_steps,
                      build_callback=cache,parent_owner=owner)
            if not r['execution_integrity_passed'] or (stop_steps is None and not r['steady_converged']):
                raise RuntimeError(name+' water native flow has not converged')
        guard();atomic_json(out/'status.json',dict(state='solving_shared_temperature',active_solvers=0,active_thermal_solves=1))
        result=energy_solve(prepared,flows,out,require_steady=stop_steps is None)
        result.update(elapsed_s=time.monotonic()-started,native_builds=cache.builds,cpu_affinity=cpus)
        atomic_json(out/'result.json',result);atomic_json(out/'status.json',result)
        return result
    except BaseException as exc:
        atomic_json(out/'status.json',dict(state='failed',active_solvers=0,error=str(exc)));raise
    finally:atomic_json(active,parent_owner if parent_owner is not None else dict(owner,active=False))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--prepared',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--stop-after-steps',type=int);a=p.parse_args()
    print(json.dumps(run(a.prepared,a.output,a.stop_after_steps),indent=2))


if __name__=='__main__':main()
