"""Implementation checks for physical mass storage and transient CHT components."""
from pathlib import Path
import os,sys,argparse,json
os.environ.update(OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,psutil
from lica_thermal.transient_mass import TransientMassProjection
from lica_thermal.transient_energy import TransientCHTEnergy
from lica_thermal.projection import PressureProjection
from lica_thermal.model import build
from lica_thermal.runner import atomic_json


def zero_faces(shape):
    out=[]
    for a in range(3):s=list(shape);s[a]+=1;out.append(np.zeros(s))
    return out


def simple_model(solid=False):
    edges=[np.linspace(0,.01,9),np.linspace(0,.004,5),np.linspace(0,.003,4)]
    rho=101325/(287.05*300);materials=dict(air=dict(phase='fluid',rho_kg_m3=rho,cp_J_kgK=1005,k_W_mK=.026,initial_K=300))
    bodies=[]
    if solid:
        materials['base']=dict(phase='solid',rho_kg_m3=2700,cp_J_kgK=900,k_W_mK=150,initial_K=300)
        bodies=[dict(name='base',material='base',geometry=dict(type='box',lower_m=[0,0,0],upper_m=[.01,.001,.003]))]
    boundaries={a+s:dict(type='adiabatic') for a in 'xyz' for s in ['min','max']};boundaries['xmax']=dict(type='advective',inflow_K=300)
    return build(dict(schema_version=1,units='SI',name='Transient implementation fixture',mesh=dict(edges_m=[e.tolist() for e in edges]),
        background=dict(name='air',material='air'),materials=materials,bodies=bodies,contacts=[],boundaries=boundaries))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--build',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    proc=psutil.Process();available=proc.cpu_affinity();proc.cpu_affinity(available[4:6] if len(available)>5 else available[:2])
    if os.name=='nt':proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    projection=TransientMassProjection(a.build);m=simple_model();shape=m.shape;mask=m.fluid.reshape(shape,order='F');rho0=101325/(287.05*300)
    old=np.full(shape,rho0);new=old-.02;dt=.01
    faces,pressure,audit=projection.project(m.edges,zero_faces(shape),dt,old,new,fluid=mask)
    expected=(old.flat[0]-new.flat[0])/dt*m.edges[0]
    err=float(np.max(abs(faces[0]-expected[:,None,None])))
    results=[dict(name='uniform_density_expansion',passed=err<1e-10,face_mass_error_kg_m2_s=err,**audit)]
    newT,energy=TransientCHTEnergy(m,1005).step(m.initial,old,new,faces,dt)
    temp_error=float(np.max(abs(newT-300)));results.append(dict(name='uniform_temperature_with_density_storage',passed=temp_error<1e-9,max_temperature_error_K=temp_error,**energy))
    # Steady-density path must preserve the existing native pressure result.
    rng=np.random.default_rng(23);trial=[rng.normal(size=f.shape)*.001 for f in zero_faces(shape)]
    trial[0][0]=0;trial[1][:,0,:]=trial[1][:,-1,:]=0;trial[2][:,:,0]=trial[2][:,:,-1]=0
    f1,p1,_=projection.project(m.edges,trial,dt,old,old,fluid=mask)
    f2,p2,_=PressureProjection().project(m.edges,trial,dt,rho=1.,bc_kind=(0,1,0,0,0,0),fluid=mask)
    equivalence=max(float(np.max(abs(x-y))) for x,y in zip(f1+[p1],f2+[p2]))
    results.append(dict(name='zero_storage_legacy_equivalence',passed=equivalence<1e-12,max_difference=equivalence))
    try:projection.project(m.edges,zero_faces(shape),dt,old,new,fluid=mask,bc_kind=(0,)*6)
    except RuntimeError:rejected=True
    else:rejected=False
    results.append(dict(name='closed_volume_incompatible_mass_rejected',passed=rejected))
    # Uniform ideal gas heated in an open rigid volume. T_n=T_0*(1+a*dt)^n
    # is the independently derived discrete conservative upwind/BE solution.
    engine=TransientCHTEnergy(m,1005);T=m.initial.copy();rho=old.copy();qvol=1e6;stepdt=.001;history=[];power=qvol*m.volume
    for step in range(1,11):
        guess=T.copy()
        for iteration in range(30):
            target=101325/(287.05*guess.reshape(shape,order='F'))
            mass,pc,check=projection.project(m.edges,zero_faces(shape),stepdt,rho,target,fluid=mask)
            candidate,heat=engine.step(T,rho,target,mass,stepdt,extra_power_W=power)
            if np.max(abs(candidate-guess))<1e-10:break
            guess=candidate
        else:raise RuntimeError('Thermal expansion fixed-point did not converge')
        T=candidate;rho=target
        out_mass=float(np.sum(mass[0][-1])*np.diff(m.edges[1])[0]*np.diff(m.edges[2])[0])
        history.append(dict(step=step,physical_time_s=step*stepdt,temperature_K=float(T.mean()),density_kg_m3=float(rho.mean()),outlet_mass_kg_s=out_mass,**heat))
    expected=300*(1+qvol*stepdt/(rho0*1005*300))**10;oracle_error=float(np.max(abs(T-expected)))
    results.append(dict(name='ideal_gas_heating_expansion_components',passed=oracle_error<1e-8 and max(abs(h['energy_defect_J']) for h in history)<1e-10,
        expected_temperature_K=expected,max_temperature_error_K=oracle_error,scope='Thermal/EOS/mass-projection coupling fixture; no native momentum predictor or rotating body'))
    # Shared fluid-solid conduction and capacity remain equal-and-opposite.
    solid=simple_model(True);engine=TransientCHTEnergy(solid,1005);r=np.full(solid.shape,rho0);extra=np.zeros(solid.n);extra[~solid.fluid]=.2/np.count_nonzero(~solid.fluid)
    T,heat=engine.step(solid.initial,r,r,zero_faces(solid.shape),.01,extra_power_W=extra)
    results.append(dict(name='transient_solid_fluid_heat_storage',passed=abs(heat['energy_defect_J'])<1e-10 and heat['solid_to_fluid_heat_W']>0,**heat))
    out=a.output.resolve();out.mkdir(parents=True,exist_ok=False);atomic_json(out/'result.json',dict(passed=all(r['passed'] for r in results),checks=results,
        full_rotating_transient_CHT_implemented=False,native_momentum_coupled=False,scope='New physical-time mass/enthalpy components only; full native rotating coupled driver is still required'))
    atomic_json(out/'thermal_expansion_history.json',history);print(json.dumps(dict(passed=all(r['passed'] for r in results),checks=results),indent=2))
    if not all(r['passed'] for r in results):raise RuntimeError('Transient implementation check failed')


if __name__=='__main__':main()
