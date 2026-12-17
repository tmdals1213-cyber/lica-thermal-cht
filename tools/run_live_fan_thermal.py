"""Same-clock instantaneous native fan flow and downstream transient CHT.

Commissioning stage: constant-density, one-way coupling; adiabatic upstream fan
outside the stationary thermal subdomain. Does NOT enable EOS flow feedback.
The two-way fixed-geometry solver and moving-boundary integration remain separate.
"""
from pathlib import Path
import os,sys,json,argparse,shutil,time,hashlib
os.environ.update(OMP_NUM_THREADS='2',OMP_DYNAMIC='FALSE',OMP_STACKSIZE='64M',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import psutil,numpy as np
from lica_thermal.live_fan import LiveFan
from lica_thermal.fan_system import fixed_model,load,read_snapshot
from lica_thermal.transient_mass import TransientMassProjection
from lica_thermal.transient_energy import TransientCHTEnergy
from lica_thermal.runner import atomic_json
from lica_thermal.cht import sha


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--build',type=Path,required=True);parser.add_argument('--mass-build',type=Path,required=True)
    parser.add_argument('--flow-restart',type=Path,required=True);parser.add_argument('--thermal-initial',type=Path,required=True);parser.add_argument('--output',type=Path,required=True);parser.add_argument('--steps',type=int,default=20);a=parser.parse_args()
    proc=psutil.Process();cpus=proc.cpu_affinity();proc.cpu_affinity(cpus[4:6] if len(cpus)>5 else cpus[:2]);proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    out=a.output.resolve();out.mkdir(parents=True,exist_ok=False);case=out/'case';case.mkdir();restart=a.flow_restart.resolve();spec=load(restart/'input.json')
    if spec['density_model']!='constant' or spec['model']!='laminar_commissioning' or not spec['thermal']['fan_adiabatic']:
        raise ValueError('This live commissioning stage requires constant-density laminar flow and the adiabatic upstream fan assumption')
    if a.steps<1:raise ValueError('Positive number of physical steps required')
    if load(restart/'status.json').get('active_solvers'):raise ValueError('Cannot import an active native restart')
    initial_file=sorted((restart/'case').glob('fld[0-9]*'))[-1];_,edges,_,_,_,meta=read_snapshot(restart,initial_file);t0=meta['snapshot_time_s']
    model,start=fixed_model(spec,edges);mask=model.fluid.reshape(model.shape,order='F');rho=np.full(model.shape,spec['fluid']['rho_kg_m3'])
    with np.load(a.thermal_initial/'fields.npz') as old:
        if not np.array_equal(old['body_ids'],model.labels):raise ValueError('Initial thermal material map differs')
        temp=old['temperature_K'].ravel(order='F').copy()
    if not load(a.thermal_initial/'result.json').get('passed'):raise ValueError('Explicit accepted initial thermal state required')
    for name in ['grid.dat','lica.in','rotor.in','fan_geometry.in','observer.in']:shutil.copy2(restart/'case'/name,case/name)
    shutil.copy2(initial_file,case/'initial.fld');shutil.copy2(restart/'case/fan_average_restart.bin',case/'fan_average_restart.bin')
    lines=(case/'lica.in').read_text().splitlines();params=lines[1].split();params[2]='1';lines[1]=' '.join(params);lines[14]='initial.fld';(case/'lica.in').write_text('\n'.join(lines)+'\n')
    tref=60/(abs(spec['rotor']['rpm'])*np.pi);(case/'run_limit.in').write_text(f'{(t0+(a.steps+1)*spec["solve"]["dt_cap_s"])/tref:.17g}\n')
    atomic_json(out/'input.json',spec);atomic_json(out/'thermal_model.json',model.spec)
    identity=dict(flow_initial=str(initial_file),flow_sha256=sha(initial_file),thermal_initial=str(a.thermal_initial),thermal_sha256=sha(a.thermal_initial/'fields.npz'),
        live_api=load(a.build/'live_provenance.json'),code={n:sha(ROOT/n) for n in ['tools/run_live_fan_thermal.py','lica_thermal/live_fan.py','lica_thermal/transient_energy.py','lica_thermal/transient_mass.py']})
    atomic_json(out/'identity.json',identity);owner=dict(active=True,role='same_clock_fan_thermal_commissioning',runner_pid=proc.pid,runner_create_time=proc.create_time(),cpu_limit=2,run=str(out));active=ROOT/'runs/active_physical_development.json'
    atomic_json(active,owner);started=time.monotonic();projection=TransientMassProjection(a.mass_build);thermal=TransientCHTEnergy(model,spec['fluid']['cp_J_kgK']);history=[];fan=None
    allowed=[]
    for axis in range(3):
        shape=list(model.shape);shape[axis]+=1;keep=np.ones(shape,dtype=bool);lo=[slice(None)]*3;hi=lo.copy();middle=lo.copy();lo[axis]=slice(None,-1);hi[axis]=slice(1,None);middle[axis]=slice(1,-1)
        keep[tuple(middle)]=mask[tuple(lo)]&mask[tuple(hi)];lo[axis]=0;hi[axis]=-1;keep[tuple(lo)]=mask[tuple(lo)];keep[tuple(hi)]=mask[tuple(hi)];allowed.append(keep)
    np.savez_compressed(out/'thermal_initial.npz',temperature_K=temp.reshape(model.shape,order='F'),time_s=t0)
    try:
        fan=LiveFan(a.build,case);clock=t0
        for step in range(1,a.steps+1):
            now,dt=fan.advance(spec['solve']['dt_cap_s']);u,v,w,pressure,observed,angle=fan.fields()
            if dt<=0 or abs(now-clock-dt)>1e-12 or abs(observed-now)>1e-12:raise RuntimeError('Flow/thermal physical clocks differ')
            raw=[f[start:,:,:].copy()*rho.flat[0] for f in [u,v,w]]
            raw[1][:,0,:]=0;raw[1][:,-1,:]=0;raw[2][:,:,0]=0;raw[2][:,:,-1]=0
            mass,correction,mapping=projection.project(model.edges,raw,dt,rho,rho,fluid=mask)
            fraction=float(np.sqrt(sum(np.sum((a[k]-b[k])**2) for a,b,k in zip(mass,raw,allowed))/max(sum(np.sum(b[k]**2) for b,k in zip(raw,allowed)),1e-30)))
            if fraction>.2:raise RuntimeError(f'Instantaneous IBM-to-whole-cell flux mapping exceeds 20% RMS: {fraction}')
            previous=temp.copy();temp,heat=thermal.step(temp,rho,rho,mass,dt);clock=now
            record=dict(step=step,time_s=now,dt_s=dt,rotor_angle_rad=angle,thermal_mapping_relative_RMS=fraction,
                max_temperature_increment_K=float(np.max(abs(temp-previous))),temperature_max_K=float(temp.max()),**heat)
            history.append(record);atomic_json(out/'history.json',history);atomic_json(out/'status.json',dict(state='running',active_solvers=1,elapsed_s=time.monotonic()-started,**record))
            if step%5==0 or step==a.steps:np.savez_compressed(out/f'frame_{step:04d}.npz',temperature_K=temp.reshape(model.shape,order='F'),mass_x=mass[0],mass_y=mass[1],mass_z=mass[2],pressure_Pa=pressure[start:],time_s=now,rotor_angle_rad=angle)
        fan.close();fan=None
        result=dict(passed=max(abs(h['energy_defect_J']) for h in history)<1e-9,state='same_clock_one_way_transient_CHT_completed',steps=a.steps,
            start_time_s=t0,end_time_s=clock,elapsed_s=time.monotonic()-started,max_energy_defect_J=max(abs(h['energy_defect_J']) for h in history),
            max_mapping_relative_RMS=max(h['thermal_mapping_relative_RMS'] for h in history),
            actual_rotating_native_momentum=True,instantaneous_flow_each_step=True,mean_flow_used=False,
            physical_transient_CHT_downstream=True,temperature_to_density_to_flow_feedback=False,moving_thermal_material_map=False,moving_SST=False,
            scope='Original moving-IBM rotor and downstream fixed-domain transient CHT at each physical step. Constant-density one-way commissioning with quantified instantaneous flux mapping and prescribed supply temperature on incoming crop faces. Adiabatic upstream fan is outside thermal domain; no full moving thermal or density feedback claim.')
        atomic_json(out/'result.json',result);atomic_json(out/'status.json',dict(active_solvers=0,**result));print(json.dumps(result,indent=2))
        if not result['passed']:raise RuntimeError('Live thermal conservation check failed')
    except BaseException as exc:
        if fan is not None:fan.close()
        atomic_json(out/'status.json',dict(state='failed',active_solvers=0,error=str(exc)));raise
    finally:atomic_json(active,dict(owner,active=False))


if __name__=='__main__':main()
