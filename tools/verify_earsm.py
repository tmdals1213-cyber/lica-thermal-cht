"""Constitutive, moving transport and archived SST regression implementation checks."""
from pathlib import Path
import os,sys,json,argparse,time,importlib.util
os.environ.update(OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,psutil
from lica_thermal.earsm import EARSMko2005,smooth_wall_omega,cubic_root,IMPLEMENTATION
from lica_thermal.rans import RANSClosure,validate_stress
from lica_thermal.moving_sst import MovingSST
from lica_thermal.fan_phase_geometry import FanPhaseGeometry
from lica_thermal.fan_thermal_graph import assemble_fan_thermal_graph
from lica_thermal.fan_system import read_snapshot,load
from lica_thermal.runner import atomic_json
from lica_thermal.cht import sha


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    proc=psutil.Process();proc.cpu_affinity([4,5]);proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    for name in ['active_physical_development','active_physical_verification']:
        owner=load(ROOT/'runs'/f'{name}.json')
        try:alive=abs(psutil.Process(owner['runner_pid']).create_time()-owner['runner_create_time'])<.001
        except psutil.NoSuchProcess:alive=False
        if owner.get('active') and alive:raise RuntimeError('Wait for physical owner')
    a.output.mkdir(parents=True,exist_ok=False);start=time.monotonic();checks={};details={}
    rng=np.random.default_rng(519);g=rng.normal(size=(100,3,3))*20;k=np.full(100,.01);w=np.full(100,100.);d=np.full(100,.003)
    closure=RANSClosure('EARSMko2005');state=closure.evaluate(k,w,d,g);s=state.scalars;details['stress']=validate_stress(state)
    checks['finite_symmetric_traceless_stress']=np.isfinite(state.tau).all() and np.max(abs(np.trace(state.tau,axis1=1,axis2=2)))<1e-16
    checks['anisotropic_normal_stress_present']=np.max(abs(np.diagonal(state.tau_explicit_correction,axis1=1,axis2=2)))>1e-5
    checks['full_stress_production']=np.max(abs(state.production_raw-np.einsum('nij,nij->n',state.tau-(2/3)*k[:,None,None]*np.eye(3),g)))<1e-14
    checks['covariance_trace_equals_2k']=np.max(abs(np.trace(state.reynolds_covariance,axis1=1,axis2=2)-2*k))<1e-16
    q,_=np.linalg.qr(rng.normal(size=(3,3)));rotated=closure.evaluate(k,w,d,q@g@q.T)
    checks['orthogonal_tensor_covariance']=np.max(abs(rotated.tau-q@state.tau@q.T))<1e-14
    checks['scalar_rotation_invariance']=np.max(abs(rotated.scalars['production_k']-s['production_k']))<1e-13
    # Independent polynomial roots, including both analytic discriminant paths.
    iis=10**rng.uniform(-8,7,500);iiw=-10**rng.uniform(-8,7,500);n,aa=cubic_root(iis,iiw)
    roots=np.array([max(r.real for r in np.roots([1,-a,-2.7*b-2*c,2*a*c]) if abs(r.imag)<1e-8) for a,b,c in zip(aa,iis,iiw)])
    error=float(np.max(abs(n-roots)/np.maximum(abs(roots),1.)));details['independent_cubic_root_relative_error']=error;checks['independent_polynomial_root']=error<1e-7
    pure=closure.evaluate(0.,100.,.01,g);checks['zero_k_exact_stress_and_diffusivity']=np.max(abs(pure.tau))==0 and np.max(pure.nu_implicit)==0 and np.max(abs(pure.scalars['production_k']))==0
    checks['finite_zero_k_omega_limit']=np.isfinite(pure.scalars['production_omega']).all()
    base=EARSMko2005(k_infinity=1e-4)
    near=base.evaluate(1.,100.,1e-6,np.zeros((3,3)));far=base.evaluate(1e-4,100.,1e6,np.zeros((3,3)))
    checks['Hellsten_blending_coefficients']=near['f_mix'][0]==1 and abs(near['gamma'][0]-.518)<1e-15 and abs(near['beta'][0]-.0747)<1e-15 and far['f_mix'][0]<1e-15 and abs(far['sigma_omega'][0]-1)<1e-15 and near['sigma_k'][0]==1.1
    pos=base.evaluate(.01,100.,.01,g,gradk_dot_gradw=5.);neg=base.evaluate(.01,100.,.01,g,gradk_dot_gradw=-5.)
    checks['positive_only_cross_diffusion']=np.max(abs(pos['cross_omega']-pos['sigma_d']*5/100))<1e-16 and np.max(abs(neg['cross_omega']))==0
    dd=np.array([1e-5,.01,.003]);nu=np.full(3,1.5e-5);slip=np.array([[1.,0,0],[5.,0,0],[0.,0,0]]);normal=np.tile([0.,1,0],(3,1))
    wall=smooth_wall_omega(nu,dd,slip,normal);ut=np.sqrt(nu[:2]*slip[:2,0]/dd[:2]);direct=ut**2/nu[:2]*(50/np.minimum(4.3*(ut*dd[:2]/nu[:2])**.85,8))**2
    checks['smooth_wall_formula_and_zero_shear_limit']=np.max(abs(wall[:2]/direct-1))<1e-14 and wall[2]==0
    shear=np.array([[0.,20.,0.],[0.,0.,0.],[0.,0.,0.]]);a3=base.evaluate(.01,100.,.01,shear);nn=a3['N'][0];ww=a3['II_W'][0];tt=1/9
    ss=.5*(shear+shear.T)*tt;rr=.5*(shear-shear.T)*tt;b12=-1.2*nn/(nn*nn-2*ww);b42=-1.2/(nn*nn-2*ww)
    exact=-.01*(b12*ss+b42*(ss@rr-rr@ss));actual=closure.evaluate(.01,100.,.01,shear).tau[0]
    checks['independent_2D_reduced_basis']=np.max(abs(actual-exact))<1e-16
    # Archived actual 3D fan geometry / conservative cut-mass transport.
    z=np.load(ROOT/'verification/full_fan_phase_geometry_001/geometry.npz');r=load(ROOT/'verification/full_fan_phase_geometry_001/result.json');spec=load(ROOT/'runs/moving_fan_joint_heated_reference_004/input.json')
    geometry=FanPhaseGeometry(spec,[z[f'edge_{i}_m'] for i in range(3)]);old=geometry.at_angle(r['rotor_sweep']['old_angle_rad']);new=geometry.at_angle(r['rotor_sweep']['new_angle_rad'])
    old['volume_m3']=z['volume_old_m3'];new['volume_m3']=z['volume_new_m3'];new['angle_rad']=r['rotor_sweep']['new_angle_rad']
    contacts={tuple(sorted(['base',b['name']])):0. for b in spec['geometry']['heatsink_boxes_mm'] if b['name']!='base'};graph=assemble_fan_thermal_graph(geometry,new,new['angle_rad'],contacts=contacts)
    md=np.load(ROOT/'verification/moving_mass_001/fields.npz');mass=[md[f'corrected_mass_{i}_kg'] for i in range(3)];rho=np.full(geometry.shape,spec['fluid']['rho_kg_m3']);dt=float(z['dt_s'])
    restart=ROOT/'runs/fan_workflow_002/fin_loaded_mean';_,_,faces,_,_,_=read_snapshot(restart,sorted((restart/'case').glob('fld[0-9]*'))[-1])
    opts=dict(inflow_k=np.full((3,2),1e-4),inflow_omega=np.full((3,2),100.));ko=np.where(old['volume_m3'][0]>0,1e-4,np.nan);wo=np.where(old['volume_m3'][0]>0,100.,np.nan)
    m=MovingSST(geometry,model='EARSMko2005',**opts);k,w,c,audit=m.advance(ko,wo,rho,rho,faces,mass,old,new,graph,dt)
    active=new['volume_m3'][0]>0;checks['moving_positive_scalars']=np.isfinite(k[active]).all() and np.min(k[active])>=0 and np.isfinite(w[active]).all() and np.min(w[active])>0
    checks['moving_k_omega_conservation']=max(audit[n]['relative_balance_defect'] for n in ['k','omega'])<2e-10
    checks['moving_tensor_not_zero']=np.max(abs(c['tau_explicit_correction']))>0
    details['moving_EARSM']=audit
    np.savez_compressed(a.output/'fields.npz',k_m2_s2=k,omega_s=w,nu_t_m2_s=c['nu_t'],tau_ex_m2_s2=c['tau_explicit_correction'])
    legacy_path=ROOT/'verification/full_moving_sst_implementation_001/source_snapshot/lica_thermal/moving_sst.py'
    module_spec=importlib.util.spec_from_file_location('lica_thermal._archived_moving_sst',legacy_path);legacy=importlib.util.module_from_spec(module_spec);module_spec.loader.exec_module(legacy)
    before=legacy.MovingSST(geometry,**opts).advance(ko,wo,rho,rho,faces,mass,old,new,graph,dt);after=MovingSST(geometry,**opts).advance(ko,wo,rho,rho,faces,mass,old,new,graph,dt)
    checks['SST_k_omega_bitwise_archived']=all(np.array_equal(x,y,equal_nan=True) for x,y in zip(before[:2],after[:2]))
    checks['SST_all_closure_fields_bitwise_archived']=all(np.array_equal(v,after[2][key],equal_nan=True) for key,v in before[2].items())
    result=dict(passed=all(checks.values()),checks={k:bool(v) for k,v in checks.items()},details=details,elapsed_s=time.monotonic()-start,implementation=IMPLEMENTATION,source_sha256={n:sha(ROOT/n) for n in ['lica_thermal/earsm.py','lica_thermal/rans.py','lica_thermal/moving_sst.py','tools/verify_earsm.py']},scope='Local constitutive equations and moving scalar transport; native tensor divergence and coupled flow checked separately')
    atomic_json(a.output/'result.json',result);print(json.dumps(dict(passed=result['passed'],checks=result['checks'],elapsed_s=result['elapsed_s']),indent=2))
    if not result['passed']:raise SystemExit(1)


if __name__=='__main__':main()
