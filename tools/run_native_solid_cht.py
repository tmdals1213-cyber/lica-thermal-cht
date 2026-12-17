"""Steady shared-geometry CHT from a converged original-LICA solid flow run."""
from pathlib import Path
import argparse,json,os,sys,time
os.environ.update(OMP_NUM_THREADS='2',OMP_DYNAMIC='FALSE',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import psutil
from lica_thermal.cht import native_channel,assemble,load,sha
from lica_thermal.model import build
from lica_thermal.runner import engine,atomic_json
from run_longitudinal_fin import solve_steady


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--flow-run',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--prt',type=float,default=.9);a=p.parse_args()
    proc=psutil.Process();proc.cpu_affinity(proc.cpu_affinity()[:2])
    if os.name=='nt':proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    for name in ('active_run.json','active_entrance_verification.json','active_matched_bulk.json'):
        owner=load(ROOT/'runs'/name)
        if owner.get('active'):
            try:q=psutil.Process(owner['runner_pid'])
            except psutil.NoSuchProcess:continue
            if abs(q.create_time()-owner['runner_create_time'])<.001:raise RuntimeError('Another owned solver is active')
    cfg,edges,faces,nut,record=native_channel(a.flow_run)
    if cfg['geometry']['type']!='whole_cell_solid':raise ValueError('Native whole-cell solid case required')
    spec=load(a.flow_run/'case/thermal_model.json');model=build(spec)
    if any(not np.allclose(x,y,rtol=1e-14,atol=1e-16) for x,y in zip(edges,model.edges)):raise ValueError('Flow/thermal grid differs')
    fluid=spec['materials'][spec['background']['material']]
    if fluid['rho_kg_m3']!=cfg['fluid']['rho_kg_m3']:raise ValueError('Flow/thermal density mismatch')
    out=a.output.resolve();out.mkdir(parents=True,exist_ok=False);active=ROOT/'runs/active_run.json'
    owner=dict(active=True,run=str(out),runner_pid=proc.pid,runner_create_time=proc.create_time(),solver_pid=proc.pid)
    atomic_json(active,owner);start=time.monotonic()
    try:
        if load(ROOT/'build/build.json')['source_sha256']!=sha(ROOT/'src/thermal_core.f90'):raise ValueError('Stale thermal library')
        atomic_json(out/'thermal_model.json',spec);atomic_json(out/'flow_provenance.json',record)
        atomic_json(out/'command.json',dict(argv=sys.argv,cwd=str(Path.cwd()),cpu_limit=2,priority='below_normal'))
        problem=assemble(model,faces,nut,fluid['rho_kg_m3'],fluid['cp_J_kgK'],a.prt,record,periodic_z=True,
            geometry='Same whole-cell finite-fin body map as original LICA momentum/SST')
        temp,interface,thermal=solve_steady(problem)
        power=model.source+problem.transport@temp+problem.advective_source
        preserved,meta=engine().step(model,temp,power,1.,tolerance=1e-12,max_iterations=10000)
        native_error=float(abs(preserved-temp).max());mesh=model.shape;tf=temp.reshape(mesh,order='F')
        area=np.diff(edges[1])[:,None]*np.diff(edges[2])[None,:]
        outflow=faces[0][-1]*area
        outlet_T=float(np.sum(outflow*tf[-1])/outflow.sum())
        # All interface surfaces carry the same shared thermal flux used by both bodies.
        f=problem.interface;positions=np.zeros((len(f['solid']),3));centres=[.5*(e[:-1]+e[1:]) for e in edges]
        inds=np.column_stack(np.unravel_index(f['solid'],mesh,order='F'));inf=np.column_stack(np.unravel_index(f['fluid'],mesh,order='F'))
        for axis in range(3):
            positions[:,axis]=centres[axis][inds[:,axis]];sel=f['axis']==axis
            positions[sel,axis]=edges[axis][np.maximum(inds[sel,axis],inf[sel,axis])]
        cell_velocity=[.5*(v.take(range(v.shape[axis]-1),axis=axis)+v.take(range(1,v.shape[axis]),axis=axis)) for axis,v in enumerate(faces)]
        passed=thermal['relative_energy_imbalance']<1e-8 and native_error<1e-5 and interface['interface_temperature_jump_max_K']<1e-8
        result=dict(state='complete',passed=bool(passed),active_solvers=0,thermal=thermal,outlet_bulk_temperature_K=outlet_T,
            native_stationary_temperature_change_K=native_error,native_stationary_check=meta,mesh=problem.audit,
            interface_temperature_jump_max_K=interface['interface_temperature_jump_max_K'],flow=record,
            max_transverse_velocity_m_s=max(float(abs(v).max()) for v in cell_velocity[1:]),elapsed_s=time.monotonic()-start,
            scope='Original LICA solved 3D U/V/W and SST over a finite whole-cell fin, frozen for constant-property 3D fluid-solid CHT. No temperature-to-density/momentum feedback; no sharp-interface IBM or accuracy claim.')
        np.savez_compressed(out/'fields.npz',temperature_K=tf,body_ids=model.labels,fluid_mask=model.fluid.reshape(mesh,order='F'),
            u_m_s=cell_velocity[0],v_m_s=cell_velocity[1],w_m_s=cell_velocity[2],nu_t_m2_s=nut,
            edges_x=edges[0],edges_y=edges[1],edges_z=edges[2],interface_positions_m=positions,interface_axis=f['axis'],
            interface_heat_solid_to_fluid_W_m2=-interface['interface_flux_W_m2'])
        atomic_json(out/'result.json',result);atomic_json(out/'status.json',result)
        atomic_json(out/'code_provenance.json',{n:sha(ROOT/n) for n in ['lica_thermal/cht.py','lica_thermal/model.py','src/thermal_core.f90','tools/run_native_solid_cht.py','tools/run_longitudinal_fin.py']})
        print(json.dumps(result,indent=2))
        if not passed:raise RuntimeError('Native finite-fin CHT implementation checks failed')
    except BaseException as exc:
        atomic_json(out/'status.json',dict(state='failed',active_solvers=0,error=str(exc)));raise
    finally:atomic_json(active,dict(owner,active=False,solver_pid=None))


if __name__=='__main__':main()
