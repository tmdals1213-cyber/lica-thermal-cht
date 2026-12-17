"""Independent manufactured tensor-divergence checks in the actual native grid."""
from pathlib import Path
import os,sys,argparse,json,shutil
os.environ.update(OMP_NUM_THREADS='2',OMP_STACKSIZE='64M',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,psutil
from scipy.ndimage import binary_erosion
from lica_thermal.live_fan import LiveFan
from lica_thermal.fan_system import load,read_snapshot
from lica_thermal.moving_checkpoint import check_components
from lica_thermal.runner import atomic_json
from lica_thermal.cht import sha


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['checkpoint','build','output']:p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();proc=psutil.Process();proc.cpu_affinity([4,5]);proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    for name in ['active_physical_development','active_physical_verification']:
        owner=load(ROOT/'runs'/f'{name}.json')
        try:alive=abs(psutil.Process(owner['runner_pid']).create_time()-owner['runner_create_time'])<.001
        except psutil.NoSuchProcess:alive=False
        if owner.get('active') and alive:raise RuntimeError('Wait for owned physical sequence')
    audit,state=check_components(a.checkpoint,a.checkpoint/'case/state.fld');_,edges,_,_,_,_=read_snapshot(a.checkpoint,a.checkpoint/'case/state.fld')
    a.output.mkdir(parents=True,exist_ok=False);case=a.output/'case';shutil.copytree(a.checkpoint/'case',case)
    shutil.copy2(case/'state.fld',case/'initial.fld');(case/'density_initialization.in').write_text('restart\n')
    lines=(case/'lica.in').read_text().splitlines();flags=lines[1].split();flags[2]='1';lines[1]=' '.join(flags);lines[14]='initial.fld';(case/'lica.in').write_text('\n'.join(lines)+'\n')
    widths=[np.diff(e) for e in edges];centres=[.5*(e[1:]+e[:-1]) for e in edges];x,y,z=np.meshgrid(*centres,indexing='ij')
    cell=widths[0][:,None,None]*widths[1][None,:,None]*widths[2][None,None,:];rho=state['density_kg_m3'];clock=audit['time_s']
    interior=binary_erosion(state['phase_volume_m3'][0]/cell>1-1e-12,structure=np.ones((3,3,3)),iterations=2)
    masks=[];face_rho=[];dual_volume=[]
    for axis in range(3):
        lo=[slice(None)]*3;hi=lo.copy();lo[axis]=slice(None,-1);hi[axis]=slice(1,None)
        masks.append(interior[tuple(lo)]&interior[tuple(hi)])
        face_rho.append(.5*(rho[tuple(lo)]+rho[tuple(hi)]))
        ws=list(widths);ws[axis]=np.diff(centres[axis]);dual_volume.append(ws[0][:,None,None]*ws[1][None,:,None]*ws[2][None,None,:])
    fan=LiveFan(a.build,case);fan.enable_moving_geometry(state['phase_volume_m3'][0]/cell);checks={};details={}
    tensor=np.zeros((*cell.shape,3,3));tensor[...,0,0]=2*x;tensor[...,1,1]=-.7*y;tensor[...,2,2]=-2*x+.7*y
    tensor[...,0,1]=tensor[...,1,0]=.3*x+.4*y;tensor[...,0,2]=tensor[...,2,0]=.5*x+.6*z;tensor[...,1,2]=tensor[...,2,1]=.8*y+.9*z
    fan.set_nonlinear_stress(tensor/rho[...,None,None],clock);force,meta=fan.nonlinear_stress();errors=[]
    for axis,expected in enumerate([3.,.5,1.3]):
        mid=[slice(None)]*3;mid[axis]=slice(1,-1);actual=force[axis][tuple(mid)]
        errors.append(float(np.max(abs(actual[masks[axis]]*face_rho[axis][masks[axis]]-expected))))
    checks['independent_affine_dynamic_stress_divergence']=max(errors)<1e-10;details['affine_force_density_errors_N_m3']=errors
    checks['all_three_native_staggered_components_exercised']=all(np.count_nonzero(m)>0 for m in masks)
    const=np.broadcast_to(np.array([[.02,.01,.007],[.01,-.03,.004],[.007,.004,.01]]),tensor.shape).copy()
    fan.set_nonlinear_stress(const/rho[...,None,None],clock);force,_=fan.nonlinear_stress();err=0.
    for axis in range(3):
        mid=[slice(None)]*3;mid[axis]=slice(1,-1);err=max(err,float(np.max(abs(force[axis][tuple(mid)][masks[axis]]))))
    checks['constant_tensor_zero_interior_divergence']=err<1e-10;details['constant_tensor_acceleration_error_m_s2']=err
    # A compact tensor has zero boundary traction; paired internal dual-face
    # fluxes must sum to zero total force, independently of local density.
    compact=np.zeros_like(tensor);index=tuple(np.argwhere(interior)[len(np.argwhere(interior))//2]);compact[index]=const[index]
    fan.set_nonlinear_stress(compact/rho[...,None,None],clock);force,meta=fan.nonlinear_stress();net=[]
    for axis in range(3):
        mid=[slice(None)]*3;mid[axis]=slice(1,-1);net.append(float(np.sum(force[axis][tuple(mid)]*face_rho[axis]*dual_volume[axis])))
    checks['paired_dual_flux_momentum_conservation']=max(abs(q) for q in net)<1e-16;details['compact_tensor_net_force_N']=net
    try:fan.set_nonlinear_stress(compact/rho[...,None,None],clock+.01)
    except ValueError:checks['wrong_clock_rejected']=True
    else:checks['wrong_clock_rejected']=False
    after,_=fan.nonlinear_stress();checks['rejected_set_is_atomic']=all(np.array_equal(q,r) for q,r in zip(force,after))
    bad=compact.copy();bad[index+(0,1)]+=1.
    try:fan.set_nonlinear_stress(bad,clock)
    except ValueError:checks['asymmetric_tensor_rejected']=True
    else:checks['asymmetric_tensor_rejected']=False
    bad=compact.copy();bad[index+(0,0)]+=1.
    try:fan.set_nonlinear_stress(bad,clock)
    except ValueError:checks['isotropic_double_count_rejected']=True
    else:checks['isotropic_double_count_rejected']=False
    fan.set_nonlinear_stress(np.zeros_like(tensor),clock);force,meta=fan.nonlinear_stress();checks['zero_tensor_exact_zero_force']=all(np.max(abs(q))==0 for q in force)
    checks['diagnostics_do_not_advance_physical_clock']=meta['time_s']==clock and meta['physical_applications']==0
    fan.close();result=dict(passed=all(checks.values()),checks={k:bool(v) for k,v in checks.items()},details=details,native_build_sha256=sha(a.build/'fan_live.dll'),source_sha256={n:sha(ROOT/n) for n in ['src/fan_tensor_api.inc','lica_thermal/live_fan.py','tools/verify_earsm_native.py']},scope='Actual native tensor divergence, SI units, face density, internal momentum flux cancellation and guards. Sharp IBM wall traction not verified.')
    atomic_json(a.output/'result.json',result);print(json.dumps(result,indent=2))
    if not result['passed']:raise SystemExit(1)


if __name__=='__main__':main()
