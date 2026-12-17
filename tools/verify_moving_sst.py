"""Moving SST component checks on saved actual fan cut geometry and mass flux."""
from pathlib import Path
import os,sys,json,argparse,time,importlib.util
os.environ.update(OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,psutil
from lica_thermal.fan_phase_geometry import FanPhaseGeometry
from lica_thermal.fan_thermal_graph import assemble_fan_thermal_graph
from lica_thermal.moving_energy import phase_enthalpy_step
from lica_thermal.moving_sst import MovingSST,fluid_centres,fluid_gradient
from lica_thermal.fan_system import read_snapshot
from lica_thermal.runner import atomic_json
from lica_thermal.cht import sha


def archived_module(name,file):
    spec=importlib.util.spec_from_file_location('lica_thermal.'+name,file);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    proc=psutil.Process();proc.cpu_affinity([4,5]);proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    owner_path=ROOT/'runs/active_physical_development.json';prior=json.loads(owner_path.read_text())
    try:alive=abs(psutil.Process(prior['runner_pid']).create_time()-prior['runner_create_time'])<.001
    except psutil.NoSuchProcess:alive=False
    if prior.get('active') and alive:raise RuntimeError('Physical owner already active')
    a.output.mkdir(parents=True,exist_ok=False);owner=dict(active=True,role='moving_SST_component',runner_pid=proc.pid,runner_create_time=proc.create_time(),run=str(a.output.resolve()),cpu_limit=2);atomic_json(owner_path,owner);start=time.monotonic()
    sources=['lica_thermal/moving_sst.py','lica_thermal/turbulence.py','src/sst2003m_core.f90','lica_thermal/material_scalar.py','lica_thermal/moving_energy.py','lica_thermal/fan_thermal_graph.py','lica_thermal/fan_phase_geometry.py','lica_thermal/fan_cut_geometry.py','tools/verify_moving_sst.py'];frozen={n:sha(ROOT/n) for n in sources};atomic_json(a.output/'frozen_sources.json',frozen)
    try:
        checks={};details={};baseline=ROOT/'verification/full_moving_implementation_001/source_snapshot/lica_thermal'
        legacy_heat=archived_module('_legacy_heat',baseline/'moving_energy.py');legacy_graph=archived_module('_legacy_graph',baseline/'fan_thermal_graph.py')
        z=np.load(ROOT/'verification/full_fan_phase_geometry_001/geometry.npz');r=json.loads((ROOT/'verification/full_fan_phase_geometry_001/result.json').read_text());spec=json.loads((ROOT/'runs/moving_fan_joint_heated_reference_004/input.json').read_text())
        edges=[z[f'edge_{d}_m'] for d in range(3)];geometry=FanPhaseGeometry(spec,edges);old=geometry.at_angle(r['rotor_sweep']['old_angle_rad']);new=geometry.at_angle(r['rotor_sweep']['new_angle_rad']);old['volume_m3']=z['volume_old_m3'];new['volume_m3']=z['volume_new_m3'];new['angle_rad']=r['rotor_sweep']['new_angle_rad']
        contacts={tuple(sorted(['base',b['name']])):0. for b in spec['geometry']['heatsink_boxes_mm'] if b['name']!='base'}
        graph=assemble_fan_thermal_graph(geometry,new,new['angle_rad'],contacts=contacts);prior_graph=legacy_graph.assemble_fan_thermal_graph(geometry,new,new['angle_rad'],contacts=contacts)
        checks['default_thermal_edges_bitwise_legacy']=all(np.array_equal(x,y) for x,y in zip(graph['exchange'],prior_graph['exchange']))
        checks['actual_rotor_surface_velocity']=np.max(abs(graph['fluid_walls']['velocity_m_s'][graph['fluid_walls']['solid_phase']==2]))>0
        checks['stationary_wall_velocity_zero']=np.max(abs(graph['fluid_walls']['velocity_m_s'][graph['fluid_walls']['solid_phase']!=2]))==0
        field=np.full_like(new['volume_m3'],spec['thermal']['solid_k_W_mK']);field[0]=spec['fluid']['k_W_mK']+np.indices(geometry.shape)[0]*1e-5
        eddy=assemble_fan_thermal_graph(geometry,new,new['angle_rad'],contacts=contacts,phase_conductivity=field)
        i,j,g=graph['exchange'];ei,ej,eg=eddy['exchange'];cells=int(np.prod(geometry.shape));solid=(i>=cells)&(j>=cells)
        checks['turbulent_heat_keeps_solid_contact']=np.array_equal(g[solid],eg[solid])
        checks['spatial_fluid_heat_diffusion_changes']=np.max(eg[~solid]-g[~solid])>0 and np.min(eg[~solid]-g[~solid])>=-1e-16
        massdata=np.load(ROOT/'verification/moving_mass_001/fields.npz');mass=[massdata[f'corrected_mass_{d}_kg'] for d in range(3)];rho=np.full(geometry.shape,spec['fluid']['rho_kg_m3']);dt=float(z['dt_s'])
        mo=old['volume_m3']*graph['rho_kg_m3'][:,None,None,None];mn=new['volume_m3']*graph['rho_kg_m3'][:,None,None,None]
        transport=[z[f'solid_swept_volume_{d}_m3']*graph['rho_kg_m3'][:,None,None,None] for d in range(3)]
        for d in range(3):transport[d][0]=mass[d]
        temp=np.full_like(mo,300.);temp[mo==0]=np.nan;temp[3:][mo[3:]>0]=330.
        kw=dict(exchange=graph['exchange'],power_W=graph['power_W'],inflow_K=np.full((7,3,2),300.))
        legacy,la=legacy_heat.phase_enthalpy_step(temp,mo,mn,transport,graph['cp_J_kgK'],dt,**kw)
        shared,sa=phase_enthalpy_step(temp,mo,mn,transport,graph['cp_J_kgK'],dt,**kw)
        checks['heat_wrapper_bitwise_archived_oracle']=np.array_equal(legacy,shared,equal_nan=True) and la['energy_defect_J']==sa['energy_defect_J'];details['heat_balance_J']=sa['energy_defect_J']
        walls=graph['fluid_walls'];centres=fluid_centres(geometry,new,walls);matrix=np.array([[2.,3.,-1.],[-2.,1.,4.],[.5,-.4,2.]])
        affine=centres@matrix.T+np.array([.1,.2,.3]);wv=walls['point_m']@matrix.T+np.array([.1,.2,.3])
        gradient,ga=fluid_gradient(affine,geometry,new,walls,centres,wv);active=new['volume_m3'][0]>0
        error=float(np.max(abs(gradient[active]-matrix)));checks['independent_affine_wall_gradient']=error<2e-8;details['affine_gradient']=dict(error=error,**ga)
        # Use saved native instantaneous face velocities solely as coefficient
        # input; the saved conservative cut mass supplies the scalar transport.
        restart=ROOT/'runs/fan_workflow_002/fin_loaded_mean';snapshot=sorted((restart/'case').glob('fld[0-9]*'))[-1]
        _,_,faces,_,_,_=read_snapshot(restart,snapshot)
        sst=MovingSST(geometry,inflow_k=np.full((3,2),1e-4),inflow_omega=np.full((3,2),100.),pr_t=.9)
        ko=np.where(old['volume_m3'][0]>0,1e-4,np.nan);wo=np.where(old['volume_m3'][0]>0,100.,np.nan)
        k,w,closure,audit=sst.advance(ko,wo,rho,rho,faces,mass,old,new,graph,dt)
        checks['finite_positive_moving_scalars']=np.isfinite(k[active]).all() and np.min(k[active])>=0 and np.isfinite(w[active]).all() and np.min(w[active])>0
        checks['k_and_omega_balance']=max(audit[n]['relative_balance_defect'] for n in ['k','omega'])<2e-10
        checks['SST_nut_nonnegative_finite']=np.isfinite(closure['nu_t']).all() and np.min(closure['nu_t'])>=0 and np.max(closure['nu_t'])>0
        checks['physical_dt_unchanged']=audit['physical_dt_s']==dt
        checks['occupied_cells_have_scalar_state']=np.all(np.isfinite(k[active])) and np.all(np.isfinite(w[active]))
        details['newly_occupied_in_saved_interval']=int(np.count_nonzero((old['volume_m3'][0]==0)&active))
        details['new_cell_oracle_receipt']='verification/material_scalar_002/result.json; synthetic nonempty transfer case'
        details['SST']=audit;details['nut_range_m2_s']=[float(closure['nu_t'][active].min()),float(closure['nu_t'][active].max())]
        np.savez_compressed(a.output/'fields.npz',k_m2_s2=k,omega_s=w,nu_t_m2_s=closure['nu_t'],fluid_volume_m3=new['volume_m3'][0])
        checks['owned_sources_unchanged']=all(sha(ROOT/n)==h for n,h in frozen.items())
        result=dict(passed=all(checks.values()),checks={k:bool(v) for k,v in checks.items()},details=details,source_sha256=frozen,elapsed_s=time.monotonic()-start,scope='SST scalar/closure and thermal assembly component with saved native geometry/mass. Not a native turbulent momentum run or complete moving SST integration.')
        atomic_json(a.output/'result.json',result);print(json.dumps(result,indent=2))
        if not result['passed']:raise RuntimeError('Moving SST component check failed')
    except BaseException as exc:atomic_json(a.output/'failure.json',dict(passed=False,error=str(exc),elapsed_s=time.monotonic()-start));raise
    finally:atomic_json(owner_path,dict(owner,active=False))


if __name__=='__main__':main()
