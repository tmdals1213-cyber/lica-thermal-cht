"""Operational geometry checks for the actual analytic LICA fan dimensions."""
from pathlib import Path
import argparse, os, sys, time, json
os.environ.update(OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='2')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np, psutil
from lica_thermal.fan_cut_geometry import x_cylinder_cuts, native_rotor_cuts, native_blade_boxes
from lica_thermal.moving_volume import rigid_solid_volume_flux
from lica_thermal.runner import atomic_json


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--case',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    proc=psutil.Process();allowed=proc.cpu_affinity();proc.cpu_affinity(allowed[6:8] if len(allowed)>7 else allowed[:2]);proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    spec=json.loads(a.case.read_text(encoding='utf-8'));edges=[np.linspace(lo,hi,n+1)*.001 for lo,hi,n in zip(spec['mesh']['lower_mm'],spec['mesh']['upper_mm'],spec['mesh']['cells'])]
    a.output.mkdir(parents=True,exist_ok=False);start=time.monotonic();checks={};details={}
    r=spec['rotor'];radius=r['hub_radius_mm']*.001;half=r['hub_half_length_mm']*.001;origin=np.array([-.06286,0.,0.]);omega=r['rpm']*2*np.pi/60
    cylinder=x_cylinder_cuts(edges,[0.,0.],radius,origin[0]-half,origin[0]+half)
    flux=rigid_solid_volume_flux(cylinder,[0,0,0],[omega,0,0],origin);div=sum(np.diff(q,axis=d) for d,q in enumerate(flux))
    scale=max(float(np.max(sum(abs(np.diff(q,axis=d)) for d,q in enumerate(flux)))),1e-30)
    checks['circular_hub_volume']=abs(cylinder['audit']['volume_error_m3'])<1e-11*cylinder['audit']['analytic_volume_m3']
    checks['rotating_cylinder_local_GCL']=float(np.max(abs(div)))/scale<1e-11
    details['hub']=dict(cylinder['audit'],max_GCL_volume_rate_defect_m3_s=float(np.max(abs(div))),relative_GCL=float(np.max(abs(div)))/scale)
    angles=[0.,.37];geometry=[native_rotor_cuts(spec,edges,t) for t in angles]
    checks['native_rotor_volume_phase_invariant']=all(abs(g['audit']['volume_error_m3'])<1e-10*g['audit']['analytic_volume_m3'] for g in geometry)
    checks['native_rotor_bounded_union']=all(g['volume_fraction'].min()>=0 and g['volume_fraction'].max()<=1+1e-9 for g in geometry)
    details['rotor']=[g['audit'] for g in geometry]
    # Compare the independently integrated cell-volume derivative with the
    # rigid velocity integrated over the actual fan's cut Cartesian faces.
    dt=1e-8;before=native_rotor_cuts(spec,edges,.37-omega*dt);after=native_rotor_cuts(spec,edges,.37+omega*dt)
    derivative=(after['solid_volume_m3']-before['solid_volume_m3'])/(2*dt)
    flux=rigid_solid_volume_flux(geometry[1],[0,0,0],[omega,0,0],origin);div=sum(np.diff(q,axis=d) for d,q in enumerate(flux))
    scale=max(float(np.max(abs(derivative))),float(np.max(abs(div))),1e-30);error=float(np.max(abs(derivative+div)))/scale
    checks['actual_native_rotor_instantaneous_GCL']=error<3e-6;details['native_rotor_GCL_relative']=error
    # Deliberately overlapping geometry must not be presented as a union.
    bad=json.loads(json.dumps(spec));bad['rotor']['thickness_mm']=10.
    try:native_blade_boxes(bad,0.)
    except ValueError as exc:checks['overlapping_blades_rejected']='overlap' in str(exc)
    else:checks['overlapping_blades_rejected']=False
    np.savez_compressed(a.output/'fields.npz',solid_volume_m3=geometry[1]['solid_volume_m3'],fraction=geometry[1]['volume_fraction'],**{f'edge_{d}_m':e for d,e in enumerate(edges)})
    checks={name:bool(value) for name,value in checks.items()}
    result=dict(passed=all(checks.values()),checks=checks,details=details,elapsed_s=time.monotonic()-start,source_case=str(a.case.resolve()),scope='Exact same analytic native rotor blades and circular hub with disjointness guards and conservative geometric face moments. No moving thermal/native pressure coupling or SST acceptance.')
    atomic_json(a.output/'result.json',result);print(result)
    if not result['passed']:raise SystemExit(1)


if __name__=='__main__':main()
