"""Audit saved common-input native CHT mass, heat, contact and input provenance."""
from pathlib import Path
import argparse,json,os,sys
os.environ.update(OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from lica_thermal.case_input import check_package,digest
from lica_thermal.cht import load,assemble
from lica_thermal.model import build
from lica_thermal.lowmach import thermo
from lica_thermal.runner import atomic_json
from run_longitudinal_fin import solve_steady


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True)
    p.add_argument('--prepared',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    manifest=check_package(a.prepared);spec=load(a.run/'input.json');r=load(a.run/'result.json')
    if spec!=load(a.prepared/'compiled_case.json'):raise ValueError('Executed input differs from prepared case')
    f=np.load(a.run/'fields.npz');m=build(spec['thermal_model']);rho,cp,_=thermo(spec)
    faces=[f[f'face_velocity_{i}'] for i in range(3)];rf=[f[f'face_density_{i}'] for i in range(3)]
    temperature=f['temperature_K'].ravel(order='F');ids=np.arange(m.n).reshape(m.shape,order='F')
    # Independent Cartesian divergence of saved dimensional face mass rates.
    net=np.zeros(m.shape);through=np.zeros(m.shape);blocked=0.
    for axis in range(3):
        other=[k for k in range(3) if k!=axis];area=np.diff(m.edges[other[0]])[:,None]*np.diff(m.edges[other[1]])[None,:]
        area=np.expand_dims(area,axis=axis);mass=faces[axis]*rf[axis]*area
        left=[slice(None)]*3;right=left.copy();left[axis]=slice(None,-1);right[axis]=slice(1,None)
        net+=mass[tuple(right)]-mass[tuple(left)];through+=abs(mass[tuple(right)])+abs(mass[tuple(left)])
        internal=[slice(None)]*3;internal[axis]=slice(1,-1);i,j=m.internal[axis]['i'],m.internal[axis]['j']
        blocked=max(blocked,float(abs(mass[tuple(internal)].ravel(order='F')[~(m.fluid[i]&m.fluid[j])]).max(initial=0)))
    defect=float(abs(net).max()/max(through.max(),1e-30))
    problem=assemble(m,faces,f['nu_t_m2_s'],rho,cp,.9,{},periodic_z=True,
        density_field=f['density_kg_m3'],face_density=rf)
    matrix=problem.conduction-problem.transport;rhs=m.source+problem.advective_source
    residual=float(np.max(abs(matrix@temperature-rhs)/np.maximum(abs(matrix)@abs(temperature)+abs(rhs),1e-30)))
    lab=m.labels.ravel(order='F');inter=problem.interface
    heat=-inter['g']*(temperature[inter['fluid']]-temperature[inter['solid']])
    bybody={name:float(heat[lab[inter['solid']]==k].sum()) for k,name in enumerate(m.body_names) if k>0}
    contacts=[]
    for face in m.internal:
        i,j=face['i'],face['j'];selected=(lab[i]!=lab[j])&~m.fluid[i]&~m.fluid[j]
        for l,rid in set(zip(lab[i[selected]].tolist(),lab[j[selected]].tolist())):
            sel=selected&(lab[i]==l)&(lab[j]==rid);q=face['g'][sel]*(temperature[i[sel]]-temperature[j[sel]])
            contacts.append(dict(first=m.body_names[l],second=m.body_names[rid],axis=face['axis'],
                heat_first_to_second_W=float(q.sum()),area_m2=float(face['area'][sel].sum()),
                contact_surface_jump_max_K=float(abs(q/face['area'][sel]*face['contact_R'][sel]).max())))
    pin_heat=bybody.get('pin');contact_pin=sum(c['heat_first_to_second_W']*(1 if c['second']=='pin' else -1 if c['first']=='pin' else 0) for c in contacts)
    pin_defect=abs(pin_heat-contact_pin)/max(abs(pin_heat),1e-30) if pin_heat is not None else None
    # Change only the thermal contact resistance and keep the saved flow/density.
    # This isolates assembly behavior; it is not another coupled operating point.
    ideal=json.loads(json.dumps(spec['thermal_model']))
    for c in ideal['contacts']:c['resistance_m2K_W']=0.
    im=build(ideal);ip=assemble(im,faces,f['nu_t_m2_s'],rho,cp,.9,{},periodic_z=True,
        density_field=f['density_kg_m3'],face_density=rf)
    it,ii,ir=solve_steady(ip);pin_id=m.body_names.index('pin') if 'pin' in m.body_names else None
    pin_shift=float((it-temperature)[lab==pin_id].mean()) if pin_id is not None else None
    code=load(a.run/'code_provenance.json')
    current=all(digest(ROOT/name)==value for name,value in code['code'].items())
    environment=load(ROOT/'private/local_environment.json');source=Path(environment['lica_source'])/'src'
    unchanged=all(digest(source/(name+'.f90'))==value for name,value in code['original'].items())
    geometry_equal=np.array_equal(m.labels,f['body_ids'])
    values=dict(passed=bool(r['passed'] and defect<1e-8 and residual<1e-10 and blocked<1e-14 and geometry_equal and current and unchanged
                           and (pin_defect is None or pin_defect<1e-8) and (pin_shift is None or pin_shift>0)),
        run=str(a.run),prepared=str(a.prepared),outer_iterations=r['outer_iterations'],elapsed_s=r['elapsed_s'],
        same_native_thermal_body_map=bool(geometry_equal),independent_mass_defect=defect,blocked_mass_max_kg_s=blocked,
        reconstructed_energy_residual=residual,heat_balance_relative_defect=r['thermal']['relative_energy_imbalance'],
        metrics=r['metrics'],heat_to_fluid_by_body_W=bybody,contacts=contacts,pin_contact_heat_balance_relative_defect=pin_defect,
        perfect_contact_pin_mean_temperature_increase_K_at_frozen_flow=pin_shift,
        current_equation_sources_match=bool(current),original_LICA_unchanged=bool(unchanged),
        scope='Coarse steady common-input integration/contact check; frozen-flow contact response, not model/grid accuracy validation')
    atomic_json(a.output,values);print(json.dumps(values,indent=2))
    if not values['passed']:raise SystemExit(1)


if __name__=='__main__':main()
