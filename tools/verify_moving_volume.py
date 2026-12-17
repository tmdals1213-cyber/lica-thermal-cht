"""Short geometric conservation checks; not a moving-CHT solver validation."""
from pathlib import Path
import os,sys,argparse,time
os.environ.update(OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='2')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,psutil
from lica_thermal.moving_volume import oriented_box_cuts,rigid_solid_volume_flux,rigid_box_sweep
from lica_thermal.runner import atomic_json


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    proc=psutil.Process();cpus=proc.cpu_affinity();proc.cpu_affinity(cpus[6:8] if len(cpus)>7 else cpus[:2]);proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    edges=[np.linspace(-.02,.02,n+1) for n in [8,9,10]];initial_centre=np.array([.0003,.007,0.]);half=np.array([.002,.006,.001])
    def geometry(angle):
        c,s=np.cos(angle),np.sin(angle);r=np.array([[1.,0,0],[0,c,-s],[0,s,c]])
        return oriented_box_cuts(edges,r@initial_centre,r,half)
    start=time.monotonic();angles=[0.,.37,1.14];results=[geometry(angle) for angle in angles]
    omega=3.;dt=1e-5;centre=results[1];minus=geometry(.37-omega*dt);plus=geometry(.37+omega*dt)
    q=rigid_solid_volume_flux(centre,[0,0,0],[omega,0,0],[0,0,0]);derivative=(plus['solid_volume_m3']-minus['solid_volume_m3'])/(2*dt)
    divergence=sum(np.diff(v,axis=d) for d,v in enumerate(q));scale=max(np.max(abs(derivative)),np.max(abs(divergence)),1e-30)
    local_error=float(np.max(abs(derivative+divergence))/scale)
    relative_volume_errors=[abs(g['audit']['volume_error_m3'])/g['audit']['analytic_volume_m3'] for g in results]
    checks=dict(volume_preserved=max(relative_volume_errors)<1e-10,bounded_fractions=all(g['volume_fraction'].min()>=0 and g['volume_fraction'].max()<=1+1e-9 for g in results),instantaneous_GCL=local_error<2e-6)
    sweep=rigid_box_sweep(edges,initial_centre,np.eye(3),half,origin=[0,0,0],angular_velocity=[3.,0,0],dt=.15)
    checks['time_integrated_GCL']=sweep['audit']['relative_GCL_defect']<2e-9
    checks['cell_cover_uncover_events']=min(sweep['audit']['newly_covered_cells'],sweep['audit']['newly_uncovered_cells'])>0
    result=dict(passed=all(checks.values()),checks=checks,relative_volume_errors=relative_volume_errors,local_instantaneous_GCL_relative_error=local_error,sweep=sweep['audit'],elapsed_s=time.monotonic()-start,scope='Convex-box geometry, rigid face flux and adaptive swept-volume GCL including changing cell occupancy. Not a coupled thermal or momentum solver.')
    atomic_json(a.output,result);print(result)
    if not result['passed']:raise SystemExit(1)


if __name__=='__main__':main()
