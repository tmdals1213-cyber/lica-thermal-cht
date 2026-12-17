"""EARSMko2005a equation checks and ALL saved fluid-cell realizability audit."""
from pathlib import Path
import os,sys,argparse,json,importlib.util,time
os.environ.update(OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,psutil
from lica_thermal.earsm import EARSMko2005
from lica_thermal.rans import RANSClosure,validate_stress
from lica_thermal.moving_sst import MovingSST,fluid_centres,fluid_gradient,cell_velocity,wall_distance
from lica_thermal.fan_system import read_snapshot,load
from lica_thermal.fan_phase_geometry import FanPhaseGeometry
from lica_thermal.fan_thermal_graph import assemble_fan_thermal_graph
from lica_thermal.runner import atomic_json
from lica_thermal.cht import sha


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    proc=psutil.Process();proc.cpu_affinity([4,5]);proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    for op in (ROOT/'runs').glob('active*.json'):
        owner=load(op)
        if owner.get('active'):
            try:alive=abs(psutil.Process(owner['runner_pid']).create_time()-owner['runner_create_time'])<.001
            except psutil.NoSuchProcess:alive=False
            if alive:raise RuntimeError('Owned calculation active')
    a.output.mkdir(parents=True,exist_ok=False);started=time.monotonic();checks={};details={}
    sources=['lica_thermal/earsm.py','lica_thermal/rans.py','lica_thermal/moving_sst.py','lica_thermal/moving_checkpoint.py','tools/run_moving_fan_cht.py','tools/verify_earsm_3d.py'];frozen={n:sha(ROOT/n) for n in sources}
    old=RANSClosure('EARSMko2005');new=RANSClosure('EARSMko2005a');rng=np.random.default_rng(8831);g=rng.normal(size=(128,3,3))*10**rng.uniform(-3,4,(128,1,1))
    current=new.evaluate(.01,100.,.002,g);sc=current.scalars;validate_stress(current)
    # Independent literal TMR correction, using longdouble where available.
    # On Windows this can equal float64; record the actual precision. This
    # avoids the implemented axial-vector identity and scaled denominator.
    details['literal_oracle_float_bits']=int(np.finfo(np.longdouble).bits)
    gl=g.astype(np.longdouble);s=.5*(gl+gl.transpose(0,2,1));s-=np.trace(s,axis1=1,axis2=2)[:,None,None]*np.eye(3,dtype=np.longdouble)/3;s/=9
    w=.5*(gl-gl.transpose(0,2,1))/9;w2=w@w;ss=np.einsum('nij,nji->n',s,s);ww=np.trace(w2,axis1=1,axis2=2);iv=np.einsum('nij,nji->n',s,w2);v=np.einsum('nij,nji->n',s@s,w2)
    n=sc['N_2D'].astype(np.longdouble);aa=sc['A3'].astype(np.longdouble)
    expected=n+162*(iv**2+(v-.5*ss*ww)*n*n)/(20*n**4*(n-aa/2)-ww*(10*n**3+15*aa*n*n)+10*aa*ww**2)
    error=float(np.max(abs(expected-sc['N'])/expected));details['literal_TMR_root_relative_error']=error;checks['independent_published_3D_correction']=error<1e-11
    checks['3D_correction_actually_nonzero']=np.max(sc['N_3D_correction'])>1
    q,_=np.linalg.qr(rng.normal(size=(3,3)));rotated=new.evaluate(.01,100.,.002,q@g@q.T)
    checks['orthogonal_tensor_covariance']=np.max(abs(rotated.tau-q@current.tau@q.T))<1e-12
    checks['full_stress_production']=np.max(abs(current.production_raw-np.einsum('nij,nij->n',current.tau-(2/3)*.01*np.eye(3),g)))<1e-10
    checks['covariance_trace_2k']=np.max(abs(np.trace(current.reynolds_covariance,axis1=1,axis2=2)-.02))<1e-15
    planar=np.zeros((64,3,3));planar[:,0,0]=rng.normal(size=64)*100;planar[:,1,1]=-planar[:,0,0];planar[:,0,1]=rng.normal(size=64)*100;planar[:,1,0]=rng.normal(size=64)*100
    a2=old.evaluate(.01,100.,.002,planar);b2=new.evaluate(.01,100.,.002,planar)
    checks['2D_limit_exactly_preserved']=np.array_equal(a2.tau,b2.tau) and np.max(abs(b2.scalars['N_3D_correction']))==0
    zero=new.evaluate(0.,100.,.002,g);checks['zero_k_exact_zero_stress']=np.max(abs(zero.tau))==0 and np.max(abs(zero.nu_implicit))==0
    details['synthetic_3D_stress_audit']=validate_stress(current)
    # Load the immutable original kernel as a real regression oracle.
    archived=ROOT/'verification/full_moving_earsm_implementation_001/source_snapshot/lica_thermal/earsm.py'
    specmod=importlib.util.spec_from_file_location('_earsm_original',archived);module=importlib.util.module_from_spec(specmod);specmod.loader.exec_module(module)
    before=module.EARSMko2005().evaluate(.01,100.,.002,g);after=EARSMko2005().evaluate(.01,100.,.002,g)
    checks['original_2005_all_fields_bitwise_archived']=set(before)==set(after) and all(np.array_equal(before[n],after[n]) for n in before)
    details['all_fluid_snapshots']=[]
    for step in [1,2]:
        cp=ROOT/'runs/moving_earsm_reference_001/checkpoints'/f'step_{step:06d}'
        with np.load(cp/'phase_checkpoint.npz') as z:saved={n:z[n].copy() for n in z.files}
        spec,edges,faces,_,_,_=read_snapshot(cp,cp/'case/state.fld');angle=float(saved['rotor_angle_rad']);geo=FanPhaseGeometry(spec,edges);state=geo.at_angle(angle);state['angle_rad']=angle;state['volume_m3']=saved['phase_volume_m3']
        contacts={tuple(sorted(['base',b['name']])):0. for b in spec['geometry']['heatsink_boxes_mm'] if b['name']!='base'}
        graph=assemble_fan_thermal_graph(geo,state,angle,contacts=contacts);walls=graph['fluid_walls'];centres=fluid_centres(geo,state,walls)
        grad,_=fluid_gradient(cell_velocity(faces),geo,state,walls,centres,walls['velocity_m_s']);distance=wall_distance(geo,state,walls,centres);active=state['volume_m3'][0]>0
        kk=saved['k_m2_s2'];omega=saved['omega_s'];older=old.evaluate(kk[active],omega[active],distance[active],grad[active]);improved=new.evaluate(kk[active],omega[active],distance[active],grad[active]);oa=validate_stress(older);na=validate_stress(improved)
        checks[f'step_{step}_old_saved_tensor_exact']=np.array_equal(older.tau_explicit_correction,saved['tau_ex_m2_s2'][active])
        checks[f'step_{step}_all_fluid_covariance_nonnegative']=na['nonrealizable_cells']==0
        previously_good=older.minimum_covariance_eigenvalue>=0;checks[f'step_{step}_no_new_bad_cells']=np.all(improved.minimum_covariance_eigenvalue[previously_good]>=-1e-14)
        details['all_fluid_snapshots'].append(dict(step=step,time_s=float(saved['time_s']),active_cells=int(active.sum()),original=oa,improved=na,max_tensor_change_m2_s2=float(np.max(abs(improved.tau-older.tau)))))
        opts=dict(inflow_k=np.full((3,2),1e-4),inflow_omega=np.full((3,2),100.),require_realizable=True)
        strict=MovingSST(geo,model='EARSMko2005a',**opts);_,audit,_=strict.evaluate(kk,omega,saved['density_kg_m3'],faces,state,graph)
        checks[f'step_{step}_strict_moving_adapter_accepts_improved']=audit['stress']['nonrealizable_cells']==0
        try:MovingSST(geo,model='EARSMko2005',**opts).evaluate(kk,omega,saved['density_kg_m3'],faces,state,graph)
        except FloatingPointError as exc:checks[f'step_{step}_strict_guard_rejects_original']='Nonrealizable EARSM' in str(exc)
        else:checks[f'step_{step}_strict_guard_rejects_original']=False
        np.savez_compressed(a.output/f'covariance_step_{step}.npz',active_ijk=np.argwhere(active),original_eigenvalues=np.linalg.eigvalsh(older.reynolds_covariance),improved_eigenvalues=np.linalg.eigvalsh(improved.reynolds_covariance))
    checks['sources_unchanged']=all(sha(ROOT/n)==h for n,h in frozen.items())
    report=dict(passed=all(checks.values()),checks={n:bool(v) for n,v in checks.items()},details=details,source_sha256=frozen,elapsed_s=time.monotonic()-started,scope='Published 3D correction and all saved fluid cells; guarded adapter. This is not a new coupled flow solution or universal realizability proof.')
    atomic_json(a.output/'result.json',report);print(json.dumps(dict(passed=report['passed'],checks=report['checks'],details=details,elapsed_s=report['elapsed_s']),indent=2))
    if not report['passed']:raise SystemExit(1)


if __name__=='__main__':main()
