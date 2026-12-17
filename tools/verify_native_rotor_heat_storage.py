"""Check moving rotor heat storage with native geometry and physical step size."""
from pathlib import Path
import argparse, os, sys, time, json, struct
os.environ.update(OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='2')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np, psutil
from lica_thermal.fan_cut_geometry import native_rotor_sweep
from lica_thermal.moving_energy import phase_enthalpy_step
from lica_thermal.runner import atomic_json


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    proc=psutil.Process();allowed=proc.cpu_affinity();proc.cpu_affinity(allowed[6:8] if len(allowed)>7 else allowed[:2]);proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    a.output.mkdir(parents=True,exist_ok=False);start=time.monotonic()
    spec=json.loads((a.checkpoint/'input.json').read_text(encoding='utf-8'));checkpoint=json.loads((a.checkpoint/'checkpoint.json').read_text(encoding='utf-8'))
    edges=[np.linspace(lo,hi,n+1)*.001 for lo,hi,n in zip(spec['mesh']['lower_mm'],spec['mesh']['upper_mm'],spec['mesh']['cells'])]
    runtime=(a.checkpoint/'case/fan_coupling_runtime.bin').read_bytes()
    if runtime[:8]!=b'FANRT001':raise ValueError('Native runtime clock version differs')
    native_dt=struct.unpack_from('<d',runtime,40)[0]
    reference_time=60/(abs(spec['rotor']['rpm'])*np.pi)
    dt=native_dt*reference_time;sweep=native_rotor_sweep(spec,edges,checkpoint['time_s'],dt)
    rho=spec['thermal']['solid_rho_kg_m3'];cp=spec['thermal']['solid_cp_J_kgK']
    old=rho*sweep['old_solid_volume_m3'][None];new=rho*sweep['new_solid_volume_m3'][None]
    faces=[rho*q[None] for q in sweep['swept_solid_volume_m3']]
    uniform=np.full_like(old,350.);uniform[old==0]=np.nan
    temperature,audit=phase_enthalpy_step(uniform,old,new,faces,[cp],dt)
    uniform_error=float(np.nanmax(abs(temperature-350.)))
    checks=dict(native_checkpoint_phase_matches=abs(sweep['audit']['old_angle_rad']-checkpoint['rotor_angle_rad'])<1e-12,
                uniform_temperature_preserved=uniform_error<3e-6,solid_heat_conserved=abs(audit['energy_defect_J'])<1e-9)
    centres=[.5*(e[1:]+e[:-1]) for e in edges];x,y,z=np.meshgrid(*centres,indexing='ij')
    nonuniform=np.broadcast_to(350.+3000.*y,old.shape).copy();nonuniform[old==0]=np.nan
    result,heated=phase_enthalpy_step(nonuniform,old,new,faces,[cp],dt)
    checks['nonuniform_heat_conserved']=abs(heated['energy_defect_J'])<1e-9
    checks['nonuniform_temperature_bounded']=bool(np.nanmin(result)>=np.nanmin(nonuniform)-3e-6 and np.nanmax(result)<=np.nanmax(nonuniform)+3e-6)
    np.savez_compressed(a.output/'fields.npz',old_mass_kg=old,new_mass_kg=new,temperature_old_K=nonuniform,temperature_new_K=result)
    report=dict(passed=all(checks.values()),checks=checks,geometry=sweep['audit'],uniform=dict(audit,max_temperature_error_K=uniform_error),nonuniform=heated,elapsed_s=time.monotonic()-start,
                scope='Actual native rotor dimensions and checkpoint phase; conservative moving solid heat storage using the last accepted native physical dt (not a prediction of its next adaptive dt). No fluid temperature, rotor-fluid exchange, momentum feedback or SST integration in this component check.')
    atomic_json(a.output/'result.json',report);print(report)
    if not report['passed']:raise SystemExit(1)


if __name__=='__main__':main()
