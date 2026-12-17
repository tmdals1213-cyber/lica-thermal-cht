"""Shared-geometry SST cross-section + spatial steady CHT for a long plate fin."""
from pathlib import Path
import argparse,json,os,sys,time
os.environ.update(OMP_NUM_THREADS='2',OMP_DYNAMIC='FALSE',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import psutil
from scipy.sparse.linalg import spsolve
from lica_thermal.model import build
from lica_thermal.longitudinal import solve_section
from lica_thermal.cht import assemble,interface_report,load,sha
from lica_thermal.runner import engine,atomic_json


def segment(lo,hi,n,stretch):
    s=np.linspace(-1,1,n+1)
    return lo+(hi-lo)*.5*(1+(s if stretch==0 else np.tanh(stretch*s)/np.tanh(stretch)))


def make_model(spec,with_fin=True):
    geo=spec['geometry'];mesh=spec['mesh'];L,H,W=geo['length_m'],geo['height_m'],geo['width_m']
    b,h,t=geo['base_thickness_m'],geo['fin_height_m'],geo['fin_thickness_m'];zlo=(W-t)/2;zhi=(W+t)/2
    if not 0<h<H or not 0<t<W or min(L,b)<=0:raise ValueError('Invalid fin dimensions')
    x=np.linspace(0,L,mesh['nx']+1)
    y=np.r_[np.linspace(-b,0,mesh['base_cells']+1)[:-1],segment(0,h,mesh['y_segment_cells'],mesh['stretch'])[:-1],segment(h,H,mesh['y_segment_cells'],mesh['stretch'])]
    z=np.r_[segment(0,zlo,mesh['z_fluid_segment_cells'],mesh['stretch'])[:-1],np.linspace(zlo,zhi,mesh['fin_thickness_cells']+1)[:-1],segment(zhi,W,mesh['z_fluid_segment_cells'],mesh['stretch'])]
    def body(name,lo,hi):return dict(name=name,material=name,geometry=dict(type='box',lower_m=lo,upper_m=hi))
    bodies=[body('base',[0,-b,0],[L,0,W])]
    if with_fin:bodies.append(body('fin',[0,0,zlo],[L,h,zhi]))
    thermal=dict(schema_version=1,units='SI',name=spec['name'],motion='stationary',coupling='constant_property_forced',
        mesh=dict(edges_m=[e.tolist() for e in (x,y,z)]),background=dict(name='fluid',material='fluid'),
        bodies=bodies,materials=spec['materials'],contacts=[dict(bodies=['base','fin'],resistance_m2K_W=spec['contact_resistance_m2K_W'])] if with_fin else [],
        boundaries=dict(xmin=dict(type='advective',inflow_K=spec['thermal']['inlet_K']),xmax=dict(type='advective',inflow_K=spec['thermal']['backflow_K']),
            ymin=dict(type='temperature',temperature_K=spec['thermal']['base_outer_K']),ymax=dict(type='adiabatic'),zmin=dict(type='adiabatic'),zmax=dict(type='adiabatic')))
    return build(thermal)


def couple(model,flow_fields,spec,record):
    nx,ny,nz=model.shape;u=flow_fields['u_m_s']
    velocities=[np.broadcast_to(u,(nx+1,ny,nz)).copy(),np.zeros((nx,ny+1,nz)),np.zeros((nx,ny,nz+1))]
    nut=np.broadcast_to(flow_fields['nu_t_m2_s'],model.shape).copy();fluid=spec['materials']['fluid']
    return assemble(model,velocities,nut,fluid['rho_kg_m3'],fluid['cp_J_kgK'],spec['flow']['Pr_t'],record,
                    geometry='Shared aligned Cartesian base and longitudinal fin bodies')


def solve_steady(problem):
    m=problem.model;matrix=problem.conduction-problem.transport;rhs=m.source+problem.advective_source
    temp=spsolve(matrix,rhs)
    if not np.isfinite(temp).all() or temp.min()<=0:raise RuntimeError('Invalid steady CHT temperature')
    scaled_residual=float(np.max(abs(matrix@temp-rhs)/np.maximum(abs(matrix)@abs(temp)+abs(rhs),1e-30)))
    interface=interface_report(problem,temp);outer=float(np.sum(m.source-m.bcdiag*temp))
    adv=problem.transport@temp+problem.advective_source;enthalpy=float(adv.sum())
    scale=max(abs(outer),abs(interface['fluid_to_solid_W']),1e-12);imbalance=abs(outer+enthalpy)/scale
    return temp,interface,dict(heat_solid_to_fluid_W=-interface['fluid_to_solid_W'],heat_entering_base_W=outer,
        enthalpy_rise_W=-enthalpy,relative_energy_imbalance=imbalance,scaled_equation_residual=scaled_residual,
        steady_solver='Sparse FV steady energy solve; same conductances as native thermal kernel')


def one_case(spec,out,with_fin):
    out.mkdir();model=make_model(spec,with_fin);atomic_json(out/'thermal_model.json',model.spec)
    def progress(record):atomic_json(out/'status.json',dict(state='solving_sst_cross_section',active_solvers=1,**record))
    flow,fields,history=solve_section(model,spec['flow'],progress)
    atomic_json(out/'flow_result.json',flow);atomic_json(out/'flow_history.json',history)
    np.savez_compressed(out/'flow_fields.npz',**fields)
    if not flow['passed']:raise RuntimeError('Cross-section flow failed implementation convergence checks')
    record=dict(velocity_origin='Calculated fully developed cross-section U(y,z)',nut_source='Calculated cross-section SST field',
                thermal_feedback_to_momentum=False,flow_sha256=sha(out/'flow_fields.npz'))
    problem=couple(model,fields,spec,record);atomic_json(out/'status.json',dict(state='solving_steady_cht',active_solvers=1))
    temp,interface,thermal=solve_steady(problem)
    # A steady state must remain stationary through the existing native kernel
    # when given its computed conservative convection power.
    power=model.source+problem.transport@temp+problem.advective_source
    preserved,meta=engine().step(model,temp,power,1.,tolerance=1e-12,max_iterations=10000)
    native_error=float(abs(preserved-temp).max());native_ok=native_error<1e-5
    inlet=np.sum(fields['u_m_s']*np.diff(model.edges[1])[:,None]*np.diff(model.edges[2])[None,:])
    outlet_T=float(np.sum(temp.reshape(model.shape,order='F')[-1]*fields['u_m_s']*np.diff(model.edges[1])[:,None]*np.diff(model.edges[2])[None,:])/inlet)
    labels=model.labels.ravel(order='F');body_exchange={}
    for n,name in enumerate(model.body_names):
        if name=='fluid':continue
        selected=labels[problem.interface['solid']]==n
        body_exchange[name]=float(-np.sum(problem.interface['g'][selected]*(temp[problem.interface['fluid'][selected]]-temp[problem.interface['solid'][selected]])))
    contact_records=[]
    for face in model.internal:
        i,j=face['i'],face['j'];contact=(labels[i]!=labels[j])&~model.fluid[i]&~model.fluid[j]
        if contact.any():
            q=face['g'][contact]*(temp[i[contact]]-temp[j[contact]])
            contact_records.append(dict(axis=face['axis'],heat_first_to_second_W=float(q.sum()),
                area_m2=float(face['area'][contact].sum()),max_temperature_jump_K=float(np.max(abs(q/face['area'][contact]*face['contact_R'][contact])))))
    lo=min(spec['thermal']['inlet_K'],spec['thermal']['base_outer_K']);hi=max(spec['thermal']['inlet_K'],spec['thermal']['base_outer_K'])
    result=dict(passed=bool(flow['passed'] and thermal['relative_energy_imbalance']<1e-8 and thermal['scaled_equation_residual']<1e-10 and native_ok and temp.min()>=lo-1e-7 and temp.max()<=hi+1e-7),
        state='complete',flow=flow,thermal=thermal,body_heat_to_fluid_W=body_exchange,solid_contacts=contact_records,
        outlet_bulk_temperature_K=outlet_T,min_temperature_K=float(temp.min()),max_temperature_K=float(temp.max()),
        native_stationary_temperature_change_K=native_error,native_stationary_check=meta,mesh=problem.audit,
        interface_temperature_jump_max_K=interface['interface_temperature_jump_max_K'],
        interface_flux_continuity='One shared face heat flux with equal and opposite signs',active_solvers=0,scope=spec['scope'])
    centre=np.meshgrid(*[.5*(e[1:]+e[:-1]) for e in model.edges],indexing='ij')
    positions=np.column_stack([c.ravel(order='F')[problem.interface['solid']] for c in centre])
    # Set each normal coordinate to its shared face, not the solid cell centre.
    for axis in range(3):
        select=problem.interface['axis']==axis;idx=problem.interface['solid'][select];jdx=problem.interface['fluid'][select]
        a=np.unravel_index(idx,model.shape,order='F')[axis];b=np.unravel_index(jdx,model.shape,order='F')[axis]
        positions[select,axis]=model.edges[axis][np.maximum(a,b)]
    np.savez_compressed(out/'fields.npz',temperature_K=temp.reshape(model.shape,order='F'),body_ids=model.labels,
        fluid_mask=model.fluid.reshape(model.shape,order='F'),edges_x=model.edges[0],edges_y=model.edges[1],edges_z=model.edges[2],
        interface_positions_m=positions,interface_heat_solid_to_fluid_W_m2=-interface['interface_flux_W_m2'],
        interface_axis=problem.interface['axis'],**fields)
    atomic_json(out/'result.json',result);atomic_json(out/'status.json',result)
    if not result['passed']:raise RuntimeError('Fin CHT implementation checks failed')
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--case',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--no-baseline',action='store_true');a=p.parse_args()
    proc=psutil.Process();proc.cpu_affinity(proc.cpu_affinity()[:2])
    if os.name=='nt':proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    for name in ('active_run.json','active_entrance_verification.json','active_matched_bulk.json'):
        path=ROOT/'runs'/name
        if not path.exists():continue
        owner=load(path)
        if owner.get('active'):
            try:other=psutil.Process(owner['runner_pid'])
            except psutil.NoSuchProcess:continue
            if abs(other.create_time()-owner['runner_create_time'])<.001:raise RuntimeError('Another owned solver is active')
    for stem,source in [('build','thermal_core'),('sst2003m_build','sst2003m_core')]:
        if load(ROOT/'build'/f'{stem}.json')['source_sha256']!=sha(ROOT/'src'/f'{source}.f90'):
            raise RuntimeError('Native library source mismatch')
    spec=load(a.case)
    if spec['schema_version']!=1 or spec['units']!='SI':raise ValueError('SI schema 1 required')
    if spec['flow']['rho_kg_m3']!=spec['materials']['fluid']['rho_kg_m3']:raise ValueError('Flow/thermal densities differ')
    out=a.output.resolve();out.mkdir(parents=True,exist_ok=False);active=ROOT/'runs/active_run.json'
    owner=dict(active=True,run=str(out),runner_pid=proc.pid,runner_create_time=proc.create_time(),solver_pid=proc.pid,solver_kind='Native SST closure + FV cross-section flow + steady CHT')
    atomic_json(active,owner);started=time.monotonic()
    try:
        atomic_json(out/'case.json',spec);atomic_json(out/'command.json',dict(argv=sys.argv,cwd=str(Path.cwd()),cpu_limit=2,priority='below_normal'))
        atomic_json(out/'code_provenance.json',{name:sha(ROOT/name) for name in ['lica_thermal/cht.py','lica_thermal/longitudinal.py','lica_thermal/model.py','lica_thermal/rans.py','src/sst2003m_core.f90','src/thermal_core.f90','tools/run_longitudinal_fin.py']})
        atomic_json(out/'status.json',dict(state='running',active_solvers=1,cpu_limit=2))
        fin=one_case(spec,out/'fin',True);baseline=None
        if not a.no_baseline:baseline=one_case(spec,out/'no_fin',False)
        summary=dict(state='complete',passed=fin['passed'] and (baseline is None or baseline['passed']),active_solvers=0,
            fin=fin,baseline=baseline,elapsed_s=time.monotonic()-started,comparison_condition='Same pressure gradient, length, inlet temperature and base temperature',scope=spec['scope'])
        if baseline:
            summary['heat_transfer_ratio_fin_to_no_fin']=fin['thermal']['heat_solid_to_fluid_W']/baseline['thermal']['heat_solid_to_fluid_W']
            summary['volume_flow_ratio_fin_to_no_fin']=fin['flow']['volume_flow_m3_s']/baseline['flow']['volume_flow_m3_s']
        atomic_json(out/'result.json',summary);atomic_json(out/'status.json',summary)
        print(json.dumps({k:v for k,v in summary.items() if k not in ('fin','baseline')},indent=2))
    except BaseException as exc:
        atomic_json(out/'status.json',dict(state='failed',active_solvers=0,error=str(exc)));raise
    finally:atomic_json(active,dict(owner,active=False,solver_pid=None))


if __name__=='__main__':main()
