"""Check full-domain moving phase conduction/contact with actual geometry."""
from pathlib import Path
import argparse,os,sys,json,time,hashlib
os.environ.update(OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='2')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,psutil
from lica_thermal.fan_phase_geometry import FanPhaseGeometry
from lica_thermal.fan_thermal_graph import assemble_fan_thermal_graph
from lica_thermal.moving_energy import phase_enthalpy_step
from lica_thermal.runner import atomic_json


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['geometry','mass-result','checkpoint','output']:p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();proc=psutil.Process();cpus=proc.cpu_affinity();proc.cpu_affinity(cpus[4:6] if len(cpus)>5 else cpus[:2]);proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    owner_path=ROOT/'runs/active_physical_development.json';prior=json.loads(owner_path.read_text(encoding='utf-8'))
    try:alive=abs(psutil.Process(prior['runner_pid']).create_time()-prior['runner_create_time'])<.001
    except psutil.NoSuchProcess:alive=False
    if prior.get('active') and alive:raise RuntimeError('Physical-development owner is active')
    a.output.mkdir(parents=True,exist_ok=False);start=time.monotonic();owner=dict(active=True,role='full_fan_thermal_exchange_component',runner_pid=proc.pid,runner_create_time=proc.create_time(),run=str(a.output.resolve()),cpu_limit=2);atomic_json(owner_path,owner)
    try:
        spec=json.loads((a.checkpoint/'input.json').read_text(encoding='utf-8'));geometry_report=json.loads((a.geometry/'result.json').read_text(encoding='utf-8'));mass_report=json.loads((a.mass_result/'result.json').read_text(encoding='utf-8'))
        if not geometry_report['passed'] or not mass_report['passed']:raise ValueError('Conservative moving geometry/mass must pass first')
        with np.load(a.geometry/'geometry.npz') as f:data={k:f[k].copy() for k in f.files}
        with np.load(a.mass_result/'fields.npz') as f:fluid_faces=[f[f'corrected_mass_{d}_kg'].copy() for d in range(3)]
        edges=[data[f'edge_{d}_m'] for d in range(3)];model=FanPhaseGeometry(spec,edges);angle=geometry_report['rotor_sweep']['new_angle_rad'];state=model.at_angle(angle);state['volume_m3']=data['volume_new_m3']
        contacts={tuple(sorted(['base',b['name']])):0. for b in spec['geometry']['heatsink_boxes_mm'] if b['name']!='base'}
        graph=assemble_fan_thermal_graph(model,state,angle,contacts=contacts);checks={};details={}
        rotor=spec['rotor'];a0=(rotor['tip_radius_mm']-rotor['hub_radius_mm'])*.001;b=rotor['chord_mm']*.001;c=rotor['thickness_mm']*.001;r=rotor['hub_radius_mm']*.001;length=2*rotor['hub_half_length_mm']*.001
        expected=dict(rotor=rotor['blades']*2*(a0*b+a0*c+b*c)+2*np.pi*r*(length+r),casing=2*np.pi*spec['geometry']['casing_radius_mm']*.001*np.ptp(edges[0]))
        for box in spec['geometry']['heatsink_boxes_mm']:
            x,y,z=(np.asarray(box['upper_mm'])-box['lower_mm'])*.001;expected[box['name']]=2*(x*y+x*z+y*z)
        errors={name:abs(graph['audit']['interface_surface_area_m2'][name]-area)/area for name,area in expected.items()}
        checks['native_surface_patches_cover_once']=max(errors.values())<2e-10
        i,j,g=graph['exchange'];cells=int(np.prod(model.shape));ip=i//cells;jp=j//cells;base=model.names.index('base');fins=np.array([model.names.index(b['name']) for b in spec['geometry']['heatsink_boxes_mm'] if b['name']!='base'])
        contact=((ip==base)&np.isin(jp,fins))|((jp==base)&np.isin(ip,fins));total_g=float(g[contact].sum())
        expected_area=sum((box['upper_mm'][0]-box['lower_mm'][0])*(box['upper_mm'][2]-box['lower_mm'][2])*1e-6 for box in spec['geometry']['heatsink_boxes_mm'] if box['name']!='base')
        expected_g=expected_area*spec['thermal']['solid_k_W_mK']/model.widths[1][0]
        checks['aligned_contact_matches_FV_resistance']=abs(total_g/expected_g-1)<1e-11
        for key in contacts:contacts[key]=1e-4
        resistive=assemble_fan_thermal_graph(model,state,angle,contacts=contacts);ri,rj,rg=resistive['exchange'];rip=ri//cells;rjp=rj//cells;selected=((rip==base)&np.isin(rjp,fins))|((rjp==base)&np.isin(rip,fins))
        expected_resistive=expected_area/(model.widths[1][0]/spec['thermal']['solid_k_W_mK']+1e-4)
        checks['explicit_contact_resistance_applied']=abs(float(rg[selected].sum())/expected_resistive-1)<1e-11
        rho=graph['rho_kg_m3'];cp=graph['cp_J_kgK'];vo=data['volume_old_m3'];vn=data['volume_new_m3'];mo=vo*rho[:,None,None,None];mn=vn*rho[:,None,None,None];dt=float(data['dt_s'])
        transport=[data[f'solid_swept_volume_{d}_m3']*rho[:,None,None,None] for d in range(3)]
        for d,q in enumerate(fluid_faces):transport[d][0]=q
        initial=np.full_like(mo,300.);initial[mo==0]=np.nan;incoming=np.full((len(vo),3,2),300.)
        uniform,audit0=phase_enthalpy_step(initial,mo,mn,transport,cp,dt,exchange=graph['exchange'],inflow_K=incoming)
        checks['uniform_heat_with_exchange_preserved']=float(np.nanmax(abs(uniform-300.)))<3e-6
        hot=initial.copy();hot[2,mo[2]>0]=320.
        for phase in [base,*fins]:hot[phase,mo[phase]>0]=330.
        temperature,audit=phase_enthalpy_step(hot,mo,mn,transport,cp,dt,exchange=graph['exchange'],power_W=graph['power_W'],inflow_K=incoming)
        checks['full_heat_and_source_conserved']=abs(audit['energy_defect_J'])<1e-9
        checks['equal_opposite_material_heat']=abs(sum(audit['phase_exchange_heat_W']))<1e-8
        checks['rotor_and_heatsink_heat_reach_fluid']=audit['phase_exchange_heat_W'][0]>0 and audit['phase_exchange_heat_W'][2]<0 and sum(audit['phase_exchange_heat_W'][base:])<0
        checks['temperature_finite_positive']=bool(np.isfinite(temperature[mn>0]).all() and np.min(temperature[mn>0])>0)
        details.update(surface_relative_errors=errors,analytic_surface_area_m2=expected,ideal_contact_G_W_K=total_g,expected_contact_G_W_K=expected_g,resistive_contact_G_W_K=float(rg[selected].sum()),uniform=audit0,heated=audit,
                       fluid_temperature_max_K=float(np.nanmax(temperature[0])),phase_temperature_max_K=[float(np.nanmax(q)) for q in temperature])
        np.savez_compressed(a.output/'fields.npz',temperature_K=temperature,initial_temperature_K=hot,volume_new_m3=vn,edge_i=i,edge_j=j,conductance_W_K=g)
        sources=['lica_thermal/fan_thermal_graph.py','lica_thermal/fan_phase_geometry.py','lica_thermal/moving_energy.py','tools/verify_fan_thermal_graph.py']
        result=dict(passed=all(checks.values()),checks={k:bool(v) for k,v in checks.items()},graph=graph['audit'],details=details,source_sha256={n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in sources},elapsed_s=time.monotonic()-start,
                    scope='Full moving material heat exchange and enthalpy using geometry-projected saved native velocities. Embedded diffusion uses an explicit first-order volume-fraction distance closure. No native IBM reconciliation, density-feedback iteration or moving SST is performed in this component check.')
        atomic_json(a.output/'result.json',result);print(json.dumps(result,indent=2))
        if not result['passed']:raise RuntimeError('Thermal graph component checks failed')
    except BaseException as exc:
        atomic_json(a.output/'failure.json',dict(passed=False,error=str(exc),elapsed_s=time.monotonic()-start));raise
    finally:atomic_json(owner_path,dict(owner,active=False))


if __name__=='__main__':main()
