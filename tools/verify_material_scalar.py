"""Implicit moving scalar sink and heat-extraction equivalence checks."""
from pathlib import Path
import os,sys,argparse,json
os.environ.update(OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,psutil
from lica_thermal.material_scalar import material_scalar_step
from lica_thermal.moving_energy import phase_enthalpy_step
from lica_thermal.runner import atomic_json
from lica_thermal.cht import sha


def zero_faces(shape):
    result=[]
    for d in range(1,4):dims=list(shape);dims[d]+=1;result.append(np.zeros(dims))
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    proc=psutil.Process();proc.cpu_affinity([6,7]);proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS);a.output.mkdir(parents=True,exist_ok=False)
    checks={};details={};mass=np.full((1,1,1,1),2.);old=np.zeros_like(mass)
    value,audit=material_scalar_step(old,mass,mass,zero_faces(mass.shape),[1.],.3,power_W=np.full_like(mass,4.),linear_sink=np.full_like(mass,6.))
    checks['nonnegative_scalar_with_implicit_source_sink']=abs(value.item()-1.2/3.8)<1e-14
    checks['sink_included_in_physical_balance']=abs(audit['energy_defect_J'])<1e-14 and abs(audit['implicit_sink_amount']-.3*6*value.item())<1e-14
    checks['generic_quantity_report_matches_balance']=audit['stored_quantity_change']==audit['energy_storage_change_J'] and audit['net_external_quantity']==audit['net_external_energy_J'] and audit['balance_defect']==audit['energy_defect_J']
    details['source_sink']=dict(value=value.item(),expected=1.2/3.8,audit=audit)
    value,audit=material_scalar_step(np.full_like(mass,.4),mass,mass,zero_faces(mass.shape),[1.],.3,linear_sink=np.full_like(mass,6.))
    checks['independent_implicit_decay']=abs(value.item()-.4/1.9)<1e-14
    value,audit=material_scalar_step(np.ones_like(mass),mass,mass,zero_faces(mass.shape),[1.],.1,power_W=np.full_like(mass,8*300.),linear_sink=np.full_like(mass,8.),strictly_positive=True)
    checks['implicit_wall_reservoir']=abs(value.item()-242/2.8)<1e-12 and abs(audit['energy_defect_J'])<1e-12
    old_mass=np.array([1.,0.]).reshape(1,2,1,1);new_mass=np.array([0.,1.]).reshape(old_mass.shape)
    faces=zero_faces(old_mass.shape);faces[0][0,:,0,0]=[0.,1.,0.]
    value,audit=material_scalar_step(np.array([.3,np.nan]).reshape(old_mass.shape),old_mass,new_mass,faces,[1.],.2,linear_sink=new_mass)
    checks['newly_exposed_fluid_scalar_transported']=np.isnan(value[0,0,0,0]) and abs(value[0,1,0,0]-.3/1.2)<1e-14 and abs(audit['energy_defect_J'])<1e-14
    try:material_scalar_step(old,mass,mass,zero_faces(mass.shape),[1.],.1,strictly_positive=True)
    except ValueError:checks['heat_positive_guard_retained']=True
    else:checks['heat_positive_guard_retained']=False
    rng=np.random.default_rng(97);mass=rng.uniform(.8,1.2,(2,3,2,2));old=rng.uniform(300,330,mass.shape);faces=zero_faces(mass.shape)
    ids=np.arange(mass.size);exchange=(ids[:-1],ids[1:],rng.uniform(.1,10,len(ids)-1));source=rng.normal(0,1,mass.shape)
    original,heat=phase_enthalpy_step(old,mass,mass,faces,[1005.,800.],.02,exchange=exchange,power_W=source)
    extracted,scalar=material_scalar_step(old,mass,mass,faces,[1005.,800.],.02,exchange=exchange,power_W=source,strictly_positive=True)
    checks['heat_fields_bitwise_equal']=bool(np.array_equal(original,extracted))
    checks['heat_balance_unchanged']=heat['energy_defect_J']==scalar['energy_defect_J'] and heat['net_external_energy_J']==scalar['net_external_energy_J']
    details['heat_equivalence']=dict(max_difference=float(np.max(abs(original-extracted))),original_balance=heat['energy_defect_J'],extracted_balance=scalar['energy_defect_J'])
    result=dict(passed=all(checks.values()),checks={k:bool(v) for k,v in checks.items()},details=details,source_sha256={n:sha(ROOT/n) for n in ['lica_thermal/material_scalar.py','lica_thermal/moving_energy.py','tools/verify_material_scalar.py']},scope='Conservative moving scalar/source/sink component for upcoming SST transport; existing heat driver has not been changed and moving SST is not enabled.')
    atomic_json(a.output/'result.json',result);print(json.dumps(result,indent=2))
    if not result['passed']:raise SystemExit(1)


if __name__=='__main__':main()
