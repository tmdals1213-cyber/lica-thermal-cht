"""Native moving-aperture pressure/enthalpy component checks, not full fan CFD."""
from pathlib import Path
import argparse, os, sys, time, json, hashlib
os.environ.update(OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='2')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,psutil
from lica_thermal.moving_mass import MovingMassProjection
from lica_thermal.transient_mass import TransientMassProjection
from lica_thermal.moving_energy import phase_enthalpy_step
from lica_thermal.fan_system import read_snapshot
from lica_thermal.runner import atomic_json


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['build','fixed-build','geometry','checkpoint','output']:p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();proc=psutil.Process();cpus=proc.cpu_affinity();proc.cpu_affinity(cpus[4:6] if len(cpus)>5 else cpus[:2]);proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    owner_path=ROOT/'runs/active_physical_development.json'
    prior=json.loads(owner_path.read_text(encoding='utf-8'))
    try:alive=abs(psutil.Process(prior['runner_pid']).create_time()-prior['runner_create_time'])<.001
    except psutil.NoSuchProcess:alive=False
    if prior.get('active') and alive:raise RuntimeError('Another physical-development check is active')
    a.output.mkdir(parents=True,exist_ok=False);start=time.monotonic();owner=dict(active=True,role='native_moving_mass_component',runner_pid=proc.pid,runner_create_time=proc.create_time(),run=str(a.output.resolve()),cpu_limit=2);atomic_json(owner_path,owner)
    try:
        kernel=MovingMassProjection(a.build);checks={};details={}
        edges=[np.arange(4.),np.arange(2.),np.arange(2.)];shape=(3,1,1);mass=np.ones(shape);dt=.2
        faces=[np.zeros((4,1,1)),np.zeros((3,2,1)),np.zeros((3,1,2))]
        areas=[np.array([1.,.5,.25,1.]).reshape(4,1,1),np.ones((3,2,1)),np.ones((3,1,2))]
        flux,pressure,report=kernel.project(edges,faces,dt,mass,mass,areas,pressure_value=(1.,0.,0.,0.,0.,0.))
        expected=dt**2/(.5+2+4+.5)
        checks['independent_aperture_resistance_solution']=bool(np.max(abs(flux[0]-expected))<1e-13 and report['relative_integrated_mass_defect']<1e-11)
        details['aperture_series_resistance']=dict(report,expected_integrated_mass_kg=expected,calculated_flux_kg=flux[0].ravel().tolist())
        old=np.array([1.,.5,0.]).reshape(shape);new=np.array([0.,.5,1.]).reshape(shape)
        closed_area=[np.array([0.,.5,.5,0.]).reshape(4,1,1),np.zeros((3,2,1)),np.zeros((3,1,2))]
        flux,pressure,report=kernel.project(edges,faces,.1,old,new,closed_area,pressure_kind=(0,)*6)
        checks['covered_uncovered_mass_storage']=bool(np.max(abs(flux[0].ravel()-[0.,1.,1.,0.]))<1e-12)
        temperature=np.where(old[None]>0,300.,np.nan)
        temp,heat=phase_enthalpy_step(temperature,old[None],new[None],[q[None] for q in flux],[1005.],.1)
        checks['covered_uncovered_enthalpy']=bool(np.nanmax(abs(temp-300.))<1e-9 and abs(heat['energy_defect_J'])<1e-9)
        details['cell_occupancy']=dict(mass=report,heat=heat)
        # Zero-area faces must not falsely connect separately sealed pockets.
        disconnected=[np.zeros_like(q) for q in closed_area]
        try:kernel.project(edges,faces,.1,old,new,disconnected,pressure_kind=(0,)*6)
        except RuntimeError as exc:checks['incompatible_closed_pockets_rejected']='-6' in str(exc)
        else:checks['incompatible_closed_pockets_rejected']=False
        rng=np.random.default_rng(26);edges=[np.linspace(0,.04,5),np.linspace(0,.03,4),np.linspace(0,.02,3)];shape=(4,3,2);widths=[np.diff(e) for e in edges]
        volume=widths[0][:,None,None]*widths[1][None,:,None]*widths[2][None,None,:];rates=[];area=[]
        for d in range(3):
            dim=list(shape);dim[d]+=1;q=rng.normal(0,.001,dim)
            if d>0:
                sl=[slice(None)]*3;sl[d]=0;q[tuple(sl)]=0.;sl[d]=-1;q[tuple(sl)]=0.
            w=widths.copy();w[d]=np.ones(shape[d]+1);area.append(w[0][:,None,None]*w[1][None,:,None]*w[2][None,None,:]);rates.append(q)
        old=np.ones(shape)*1.18;new=old*(1+1e-5*rng.random(shape));dt=.0001
        reference,p_ref,_=TransientMassProjection(a.fixed_build).project(edges,rates,dt,old,new,fluid=np.ones(shape,dtype=bool),bc_kind=(1,1,0,0,0,0))
        flux,p_new,report=kernel.project(edges,[q*f*dt for q,f in zip(rates,area)],dt,old*volume,new*volume,area)
        difference=max(float(np.max(abs(q/(f*dt)-ref))) for q,f,ref in zip(flux,area,reference));pdiff=float(np.max(abs(p_new-p_ref)))
        checks['all_open_reuses_fixed_native_operator']=difference<1e-11 and pdiff<1e-9
        details['all_open_equivalence']=dict(max_mass_flux_density_difference_kg_m2_s=difference,max_pressure_difference_Pa=pdiff)
        atomic_json(a.output/'status.json',dict(state='native_fan_geometry_projection',basic_checks=checks))
        geometry_result=json.loads((a.geometry/'result.json').read_text(encoding='utf-8'))
        if not geometry_result['passed']:raise ValueError('Full phase geometry must pass first')
        with np.load(a.geometry/'geometry.npz') as f:geometry={k:f[k].copy() for k in f.files}
        spec,edges,velocity,_,_,meta=read_snapshot(a.checkpoint,a.checkpoint/'case/state.fld')
        if abs(meta['snapshot_time_s']-float(geometry['time_s']))>1e-12:raise ValueError('Saved native velocity and geometry clocks differ')
        dt=float(geometry['dt_s']);ro=spec['fluid']['rho_kg_m3'];vo=geometry['volume_old_m3'];vn=geometry['volume_new_m3'];area=[geometry[f'fluid_mean_area_{d}_m2'] for d in range(3)]
        predicted=[ro*v*ar*dt for v,ar in zip(velocity,area)]
        flux,pressure,report=kernel.project(edges,predicted,dt,ro*vo[0],ro*vn[0],area,tolerance=1e-12)
        checks['actual_rotor_cut_mass_conserved']=report['relative_integrated_mass_defect']<1e-9
        rho=np.array([ro]+[spec['thermal']['solid_rho_kg_m3']]*(len(vo)-1));cp=np.array([spec['fluid']['cp_J_kgK']]+[spec['thermal']['solid_cp_J_kgK']]*(len(vo)-1))
        mo=vo*rho[:,None,None,None];mn=vn*rho[:,None,None,None];transport=[geometry[f'solid_swept_volume_{d}_m3']*rho[:,None,None,None] for d in range(3)]
        for d,q in enumerate(flux):transport[d][0]=q
        initial=np.full_like(mo,300.);initial[mo==0]=np.nan;incoming=np.full((len(vo),3,2),300.)
        temp,heat=phase_enthalpy_step(initial,mo,mn,transport,cp,dt,inflow_K=incoming)
        max_temp=float(np.nanmax(abs(temp-300.)))
        checks['full_geometry_uniform_heat_preserved']=max_temp<3e-6
        checks['full_geometry_total_energy_conserved']=abs(heat['energy_defect_J'])<1e-9
        corrected_velocity=[np.divide(q,ro*ar*dt,out=np.zeros_like(q),where=ar>0) for q,ar in zip(flux,area)]
        corrections=[float(np.max(abs(v[ar>0]-oldv[ar>0]))) for v,oldv,ar in zip(corrected_velocity,velocity,area)]
        details['actual_native_input']=dict(mass=report,heat=heat,max_uniform_temperature_error_K=max_temp,max_face_velocity_correction_m_s=corrections,
            scope='Saved actual native fan velocities, reference-density component oracle and full moving cut geometry. Projection has NOT been jointly reconciled with native IBM interpolation constraints; corrected velocities are not an accepted fan flow solution.')
        np.savez_compressed(a.output/'fields.npz',pressure_correction_Pa=pressure,temperature_K=temp,**{f'corrected_mass_{d}_kg':q for d,q in enumerate(flux)})
        sources=['tools/verify_moving_mass.py','lica_thermal/moving_mass.py','lica_thermal/moving_energy.py']
        result=dict(passed=all(checks.values()),checks=checks,details=details,source_sha256={n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in sources},native_build=str(a.build.resolve()),geometry=str(a.geometry.resolve()),elapsed_s=time.monotonic()-start,
                    scope='Shared-aperture native moving-fluid pressure and full-domain phase enthalpy conservation components. Full rotating momentum/IBM/heat-exchange/EOS iteration and moving SST are still not integrated.')
        atomic_json(a.output/'result.json',result);print(json.dumps(result,indent=2))
        if not result['passed']:raise RuntimeError('Moving mass/enthalpy component checks failed')
    except BaseException as exc:
        atomic_json(a.output/'failure.json',dict(passed=False,error=str(exc),elapsed_s=time.monotonic()-start));raise
    finally:atomic_json(owner_path,dict(owner,active=False))


if __name__=='__main__':main()
