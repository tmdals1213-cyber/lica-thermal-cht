"""Short integrated implementation checks; no turbulence accuracy campaign."""
from pathlib import Path
import os,sys,json,argparse
os.environ.update(OMP_NUM_THREADS='2',OMP_DYNAMIC='FALSE',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,psutil
from lica_thermal.model import build
from lica_thermal.runner import atomic_json
from lica_thermal.transient_mass import TransientMassProjection
from lica_thermal.transient_energy import TransientCHTEnergy
from lica_thermal.physical_momentum import PhysicalMomentum,face_density
from lica_thermal.physical_cht import PhysicalCHT


def case():
    rho=101325/(287.05*300)
    return dict(schema_version=1,units='SI',name='Physical-time heated wall with native flow',
        mesh=dict(lower_m=[0,0,0],upper_m=[.02,.004,.002],cells=[16,8,4]),
        background=dict(name='air',material='air'),
        materials=dict(air=dict(phase='fluid',rho_kg_m3=rho,cp_J_kgK=1005,k_W_mK=.026,initial_K=300),
            base=dict(phase='solid',rho_kg_m3=2700,cp_J_kgK=900,k_W_mK=150,initial_K=330)),
        bodies=[dict(name='base',material='base',geometry=dict(type='box',lower_m=[0,0,0],upper_m=[.02,.001,.002]))],contacts=[],
        boundaries={**{axis+side:dict(type='adiabatic') for axis in 'xyz' for side in ('min','max')},
            'xmin':dict(type='advective',inflow_K=300),'xmax':dict(type='advective',inflow_K=300)})


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--momentum',type=Path,required=True);p.add_argument('--mass',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--fin',action='store_true');a=p.parse_args()
    proc=psutil.Process();cpus=proc.cpu_affinity();proc.cpu_affinity(cpus[4:6] if len(cpus)>5 else cpus[:2])
    if os.name=='nt':proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    out=a.output.resolve();out.mkdir(parents=True,exist_ok=False);spec=case()
    if a.fin:
        spec['name']='Physical-time 3-D finite fin with explicit contact'
        spec['bodies'].append(dict(name='fin',material='base',geometry=dict(type='box',lower_m=[.0075,.001,.0005],upper_m=[.0125,.0025,.0015])))
        spec['contacts']=[dict(bodies=['base','fin'],resistance_m2K_W=1e-4)]
    m=build(spec);atomic_json(out/'input.json',spec)
    ref=101325/(287.05*300);rho=np.full(m.shape,ref);dt=.0001;steps=30
    inlet=np.full(m.shape[1],.02);inlet[:2]=0
    native=PhysicalMomentum(a.momentum,out/'native',m,1.5e-5,ref,inlet)
    projection=TransientMassProjection(a.mass);energy=TransientCHTEnergy(m,1005,periodic=(False,False,True));engine=PhysicalCHT(m,native,projection,energy)
    initial=[]
    for ax in range(3):s=list(m.shape);s[ax]+=1;initial.append(np.zeros(s))
    initial[0][:]=inlet[None,:,None]
    initial_mass,_,_=projection.project(m.edges,[f*ref for f in initial],dt,rho,rho,fluid=m.fluid.reshape(m.shape,order='F'),periodic=(0,0,1))
    initial=[f/ref for f in initial_mass]
    records={};states={}
    for tag,feedback,heat in [('isothermal',True,False),('heated_feedback',True,True),('heated_fixed_density',False,True),('three_dimensional_heating',True,True)]:
        T=m.initial.copy() if heat else np.full(m.n,300.);r=rho.copy();u=[f.copy() for f in initial];history=[]
        if tag=='three_dimensional_heating':
            cells=T.reshape(m.shape,order='F');zc=.5*(m.edges[2][1:]+m.edges[2][:-1]);profile=5*np.cos(2*np.pi*zc/.002)
            cells[:,:2,:]+=profile[None,None,:]
        for step in range(1,steps+1):
            T,r,u,p,audit=engine.step(T,r,u,dt,feedback=feedback)
            history.append(dict(step=step,time_s=step*dt,temperature_min_K=float(T.min()),temperature_max_K=float(T.max()),density_min_kg_m3=float(r.min()),**audit))
            if tag=='heated_feedback' and step==12:np.savez(out/'checkpoint.npz',T=T,rho=r,u=u[0],v=u[1],w=u[2],step=step)
        records[tag]=history;states[tag]=(T,r,u,p)
        np.savez(out/(tag+'.npz'),temperature=T,density=r,u=u[0],v=u[1],w=u[2],pressure=p)
        atomic_json(out/(tag+'_history.json'),history)
    # Every predictor call overwrites its whole old state: reload a physical
    # checkpoint and require a numerically identical continuation.
    with np.load(out/'checkpoint.npz') as cp:T=cp['T'].copy();r=cp['rho'].copy();u=[cp[k].copy() for k in ['u','v','w']]
    for step in range(13,steps+1):T,r,u,p,audit=engine.step(T,r,u,dt)
    reference=states['heated_feedback'];restart=max(np.max(abs(x-y)) for x,y in zip([T,r,*u,p],[reference[0],reference[1],*reference[2],reference[3]]))
    delta=max(np.max(abs(x-y)) for x,y in zip(states['heated_feedback'][2],states['heated_fixed_density'][2]))
    checks=[dict(name='isothermal_preservation',passed=np.max(abs(states['isothermal'][0]-300))<1e-9,error_K=float(np.max(abs(states['isothermal'][0]-300)))),
        dict(name='temperature_density_flow_feedback',passed=delta>1e-7 and states['heated_feedback'][1].min()<ref,max_velocity_difference_m_s=float(delta),density_drop_kg_m3=float(ref-states['heated_feedback'][1].min())),
        dict(name='checkpoint_replay',passed=restart<1e-11,max_state_difference=float(restart)),
        dict(name='physical_mass_energy_balance',passed=max(abs(h['global_mass_residual_kg_s']) for series in records.values() for h in series)<1e-12 and max(abs(h['heat']['energy_defect_J']) for series in records.values() for h in series)<1e-10,
            max_global_mass_residual_kg_s=max(abs(h['global_mass_residual_kg_s']) for series in records.values() for h in series),max_energy_defect_J=max(abs(h['heat']['energy_defect_J']) for series in records.values() for h in series)),
        dict(name='three_dimensional_thermal_expansion',passed=np.max(abs(states['three_dimensional_heating'][2][2]))>1e-7,
            max_spanwise_velocity_m_s=float(np.max(abs(states['three_dimensional_heating'][2][2]))))]
    for check in checks:check['passed']=bool(check['passed'])
    result=dict(passed=all(c['passed'] for c in checks),checks=checks,physical_time_s=steps*dt,physical_dt_s=dt,
        native_momentum_coupled=True,fixed_geometry_transient_CHT=True,temperature_density_mass_momentum_feedback=True,
        full_rotating_transient_CHT_implemented=False,moving_SST_connected=False,
        finite_fin_with_contact=a.fin,
        scope='Operational physical-time coupling checks using original LICA operators and shared material/contact map. Explicit first-order laminar momentum and periodic z; not a validation of fan cooling accuracy.')
    atomic_json(out/'result.json',result);print(json.dumps(result,indent=2))
    if not result['passed']:raise RuntimeError('Physical coupling implementation check failed')


if __name__=='__main__':main()
