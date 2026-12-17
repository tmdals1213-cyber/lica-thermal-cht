"""Check callable full-rotor time steps against the existing native pilot."""
from pathlib import Path
import os,sys,argparse,json,shutil,time
os.environ.update(OMP_NUM_THREADS='2',OMP_DYNAMIC='FALSE',OMP_STACKSIZE='64M',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import psutil,numpy as np
from lica_thermal.live_fan import LiveFan
from lica_thermal.fan_system import read_snapshot
from lica_thermal.runner import atomic_json


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--build',type=Path,required=True);p.add_argument('--reference',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--steps',type=int,default=60);a=p.parse_args()
    process=psutil.Process();cpus=process.cpu_affinity();process.cpu_affinity(cpus[4:6] if len(cpus)>5 else cpus[:2]);process.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    out=a.output.resolve();out.mkdir(parents=True,exist_ok=False);case=out/'case';case.mkdir();ref=a.reference.resolve();spec=json.loads((ref/'input.json').read_text())
    for name in ['grid.dat','lica.in','rotor.in','fan_geometry.in','run_limit.in','observer.in']:shutil.copy2(ref/'case'/name,case/name)
    atomic_json(out/'input.json',spec);owner=dict(active=True,role='callable_rotor_implementation_check',runner_pid=process.pid,runner_create_time=process.create_time(),cpu_limit=2,run=str(out))
    active=ROOT/'runs/active_physical_development.json';atomic_json(active,owner);start=time.monotonic()
    try:
        atomic_json(out/'status.json',dict(state='running',active_solvers=1));fan=LiveFan(a.build,case)
        times=[]
        for step in range(1,a.steps+1):
            now,dt=fan.advance(.0003);times.append((now,dt));snapshot=fan.fields()
            if not all(np.isfinite(f).all() for f in snapshot[:4]) or dt<=0:raise RuntimeError('Invalid callable native state/time')
            if abs(snapshot[4]-now)>1e-12:raise RuntimeError('Native observation time differs')
            atomic_json(out/'status.json',dict(state='running',active_solvers=1,step=step,time_s=now,elapsed_s=time.monotonic()-start))
        fan.close();saved=[read_snapshot(ref,f) for f in sorted((ref/'case').glob('fld[0-9]*'))]
        reference=min(saved,key=lambda s:abs(s[-1]['snapshot_time_s']-now));arrays=reference[2]+[reference[3]]
        differences=[float(np.max(abs(x-y))) for x,y in zip(snapshot[:4],arrays)]
        speed=abs(spec['rotor']['rpm'])*np.pi*spec['rotor']['reference_diameter_m']/60;scales=[speed]*3+[spec['fluid']['rho_kg_m3']*speed**2]
        error=max(d/s for d,s in zip(differences,scales));time_error=abs(now-reference[-1]['snapshot_time_s'])
        result=dict(passed=error<1e-8 and time_error<1e-12,maximum_scaled_difference=error,field_maximum_absolute_difference=differences,time_error_s=time_error,
            physical_time_s=now,steps=a.steps,elapsed_s=time.monotonic()-start,thermal_coupled=False,variable_density_coupled=False,
            scope='External one-physical-step access to unchanged full native rotating IBM. Comparison with a matching saved step from the original executable; no thermal feedback yet.')
        np.savez(out/'instantaneous_fields.npz',u=snapshot[0],v=snapshot[1],w=snapshot[2],pressure=snapshot[3],time_s=now,angle_rad=snapshot[5])
        atomic_json(out/'result.json',result);atomic_json(out/'status.json',dict(state='passed' if result['passed'] else 'failed',active_solvers=0,**result));print(json.dumps(result,indent=2))
        if not result['passed']:raise RuntimeError('Live native time stepping differs from original')
    except BaseException as exc:
        atomic_json(out/'status.json',dict(state='failed',active_solvers=0,error=str(exc)));raise
    finally:atomic_json(active,dict(owner,active=False))


if __name__=='__main__':main()
