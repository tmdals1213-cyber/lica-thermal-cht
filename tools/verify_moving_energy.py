"""Moving-phase heat storage checks including occupied/uncovered 3D cells."""
from pathlib import Path
import argparse, os, sys, time
os.environ.update(OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='2')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import psutil
from lica_thermal.moving_volume import rigid_box_sweep
from lica_thermal.moving_energy import phase_enthalpy_step
from lica_thermal.runner import atomic_json


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    proc=psutil.Process();allowed=proc.cpu_affinity();proc.cpu_affinity(allowed[6:8] if len(allowed)>7 else allowed[:2]);proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    args.output.mkdir(parents=True,exist_ok=False);start=time.monotonic();checks={};details={}
    # Analytic material translation: the original material leaves one cell,
    # crosses a second cell, and occupies a previously empty third cell.
    old=np.array([2.,1.,0.]).reshape(1,3,1,1);new=np.array([0.,1.,2.]).reshape(old.shape)
    mx=np.array([0.,2.,2.,0.]).reshape(1,4,1,1);faces=[mx,np.zeros((1,3,2,1)),np.zeros((1,3,1,2))]
    temp=np.where(old>0,425.,np.nan)
    translated,audit=phase_enthalpy_step(temp,old,new,faces,[900.],.25)
    checks['occupied_cells_receive_enthalpy']=bool(np.max(abs(translated[new>0]-425.))<1e-10 and np.isnan(translated[new==0]).all() and abs(audit['energy_defect_J'])<1e-9)
    details['translation']=audit
    # Two thermal masses connected by one actual finite conductance, without
    # transport. Independent backward-Euler solution for their temperature gap.
    masses=np.array([2.,3.]).reshape(2,1,1,1);cp=np.array([1000.,500.]);initial=np.array([400.,300.]).reshape(masses.shape)
    face_zero=[np.zeros((2,2,1,1)),np.zeros((2,1,2,1)),np.zeros((2,1,1,2))];dt=2.;conductance=50.
    result,audit=phase_enthalpy_step(initial,masses,masses,face_zero,cp,dt,exchange=(np.array([0]),np.array([1]),np.array([conductance])))
    capacity=np.array([2000.,1500.]);gap=100/(1+dt*conductance*np.sum(1/capacity));mean=np.dot(capacity,[400.,300.])/sum(capacity)
    expected=np.array([mean+capacity[1]/sum(capacity)*gap,mean-capacity[0]/sum(capacity)*gap])
    checks['paired_contact_exact_implicit_solution']=bool(np.max(abs(result.ravel()-expected))<1e-10 and abs(audit['energy_defect_J'])<1e-9 and abs(sum(audit['phase_exchange_heat_W']))<1e-12)
    details['contact']=dict(audit,expected_K=expected.tolist(),calculated_K=result.ravel().tolist())
    # Opposing transports cannot be replaced by their net zero when heat is
    # carried in both directions. The exact 2x2 implicit exchange is known.
    m=np.ones((1,2,1,1));positive=np.array([0.,.2,0.]).reshape(1,3,1,1)
    reversal=[(positive,positive),np.zeros((1,2,2,1)),np.zeros((1,2,1,2))]
    result,audit=phase_enthalpy_step(np.array([400.,300.]).reshape(m.shape),m,m,reversal,[1.],1.)
    expected=np.array([350.+50/1.4,350.-50/1.4])
    checks['face_reversal_retains_heat_transport']=bool(np.max(abs(result.ravel()-expected))<1e-10)
    try:phase_enthalpy_step(temp,old,new,[np.zeros_like(mx),faces[1],faces[2]],[900.],.25)
    except ValueError as error:checks['nonconservative_material_change_rejected']='mass/GCL mismatch' in str(error)
    else:checks['nonconservative_material_change_rejected']=False

    edges=[np.linspace(-.02,.02,n+1) for n in [8,9,10]];shape=tuple(len(e)-1 for e in edges)
    dt=.15;omega=np.array([3.,0.,0.])
    sweep=rigid_box_sweep(edges,[.0003,.007,0.],np.eye(3),[.002,.006,.001],origin=[0,0,0],angular_velocity=omega,dt=dt)
    volume=np.diff(edges[0])[:,None,None]*np.diff(edges[1])[None,:,None]*np.diff(edges[2])[None,None,:]
    solid0=sweep['old']['solid_volume_m3'];solid1=sweep['new']['solid_volume_m3'];rho=np.array([1.18,2700.]);cp=np.array([1005.,900.])
    mass0=np.stack([volume-solid0,solid0])*rho[:,None,None,None];mass1=np.stack([volume-solid1,solid1])*rho[:,None,None,None]
    centres=[.5*(e[1:]+e[:-1]) for e in edges];transports=[]
    for d,solid_swept in enumerate(sweep['swept_solid_volume_m3']):
        coordinates=centres.copy();coordinates[d]=edges[d];xyz=np.stack(np.meshgrid(*coordinates,indexing='ij'),axis=-1)
        widths=[np.diff(e) if axis!=d else np.ones(len(e)) for axis,e in enumerate(edges)]
        area=widths[0][:,None,None]*widths[1][None,:,None]*widths[2][None,None,:]
        total_swept=np.cross(omega,xyz)[...,d]*area*dt
        transports.append(np.stack([total_swept-solid_swept,solid_swept])*rho[:,None,None,None])
    uniform=np.broadcast_to(np.array([300.,425.])[:,None,None,None],mass0.shape).copy();uniform[mass0==0]=np.nan
    incoming=np.broadcast_to(np.array([300.,425.])[:,None,None],(2,3,2))
    result,audit=phase_enthalpy_step(uniform,mass0,mass1,transports,cp,dt,inflow_K=incoming)
    uniform_error=[float(np.max(abs(result[p][mass1[p]>0]-[300.,425.][p]))) for p in range(2)]
    checks['rotating_phase_uniform_temperatures_preserved']=max(uniform_error)<2e-6
    checks['covered_uncovered_thermal_cells']=audit['newly_occupied_phase_cells']>0 and audit['newly_emptied_phase_cells']>0
    checks['rotating_energy_conserved']=abs(audit['energy_defect_J'])<1e-9
    details['rotating_uniform']=dict(audit,max_temperature_error_K=uniform_error,geometry=sweep['audit'])
    # Nonuniform solid temperature, solid is wholly internal, no heat exchange.
    # Its integrated heat must be conserved while geometry changes, regardless
    # of the finite-volume numerical diffusion of this first-order method.
    x,y,z=np.meshgrid(*centres,indexing='ij');nonuniform=uniform.copy();nonuniform[1]=425.+5000.*y
    nonuniform[1,mass0[1]==0]=np.nan
    result,audit=phase_enthalpy_step(nonuniform,mass0,mass1,transports,cp,dt,inflow_K=incoming)
    initial_solid_J=float(np.nansum(mass0[1]*cp[1]*nonuniform[1]));final_solid_J=float(np.nansum(mass1[1]*cp[1]*result[1]))
    old_min=float(np.nanmin(nonuniform[1]));old_max=float(np.nanmax(nonuniform[1]))
    checks['nonuniform_rotor_heat_conserved']=abs(final_solid_J-initial_solid_J)<1e-9
    checks['nonuniform_transport_bounded']=bool(np.nanmin(result[1])>=old_min-2e-6 and np.nanmax(result[1])<=old_max+2e-6)
    details['rotating_nonuniform']=dict(audit,initial_solid_energy_J=initial_solid_J,final_solid_energy_J=final_solid_J,old_range_K=[old_min,old_max],new_range_K=[float(np.nanmin(result[1])),float(np.nanmax(result[1]))])
    np.savez_compressed(args.output/'fields.npz',mass_old_kg=mass0,mass_new_kg=mass1,temperature_old_K=nonuniform,temperature_new_K=result,**{f'edge_{d}_m':e for d,e in enumerate(edges)})
    result=dict(passed=all(checks.values()),checks=checks,details=details,elapsed_s=time.monotonic()-start,scope='Moving material enthalpy component and exact rotating-box geometric transport. Co-rotating fluid is prescribed solely for this conservation oracle, not a substitute for the native fan calculation. Interface conductance is tested separately, not yet derived for this rotating geometry; full native moving CHT/EOS/SST remains incomplete.')
    atomic_json(args.output/'result.json',result);print(result)
    if not result['passed']:raise SystemExit(1)


if __name__=='__main__':main()
