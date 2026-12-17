"""Open SST transient self-convergence and complete same-build restart checks."""
from pathlib import Path
import argparse,hashlib,json,os,subprocess,sys,time
os.environ.update(OMP_NUM_THREADS='2',OMP_DYNAMIC='FALSE',OMP_STACKSIZE='32M',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from lica_thermal.runner import atomic_json
from run_native_open_sst import build


def main():
    import psutil
    proc=psutil.Process();proc.cpu_affinity(proc.cpu_affinity()[:2])
    if os.name=='nt':proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True);p.add_argument('--compiler',required=True)
    p.add_argument('--native-run',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--half-grid',type=int,default=64);p.add_argument('--dt',type=float,default=.0002)
    p.add_argument('--end-time',type=float,default=.002);a=p.parse_args()
    if a.dt<=0 or a.end_time<=0:raise ValueError('Positive dt/end time required')
    active_file=ROOT/'runs/active_run.json'
    if active_file.exists():
        old=json.loads(active_file.read_text())
        if old.get('active') and old.get('runner_pid'):
            try:
                other=psutil.Process(old['runner_pid'])
                if abs(other.create_time()-old['runner_create_time'])<1e-3:raise RuntimeError('Another native runner is active')
            except psutil.NoSuchProcess:pass
    baseline=a.native_run.resolve()/f'half_ny{a.half_grid}_preserve'
    config=json.loads((baseline/'case.json').read_text())
    if not json.loads((baseline/'result.json').read_text()).get('passed'):raise ValueError('Accepted preservation case required')
    out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
    env=os.environ.copy();env['PATH']=str(Path(a.compiler).parent)+os.pathsep+env.get('PATH','')
    owner={'active':True,'run':str(out),'runner_pid':os.getpid(),'runner_create_time':proc.create_time()}
    atomic_json(active_file,owner);tests=[];start=time.perf_counter()
    def check(name,passed,**details):
        row={'test':name,'passed':bool(passed),**details};tests.append(row);print(json.dumps(row),flush=True)
    try:
        atomic_json(out/'status.json',{'state':'building','active_solvers':0,'cpu_limit':2})
        exe=build(a.source,a.compiler,out/'build',env,config['shape'][0],(config['checkpoint_build_layout'][1]-1)//2)
        provenance=json.loads((out/'build/provenance.json').read_text())
        if provenance['compiled_source_sha256']!=config['compiled_source_sha256']:
            raise ValueError('Replay source changed; first rerun the preservation baseline')
        def prepare(name,dt,steps,replay=False):
            folder=out/name;folder.mkdir()
            for filename in ('grid.dat','inlet.dat','turbulence_inlet.dat'):
                (folder/filename).write_bytes((baseline/filename).read_bytes())
            if (baseline/'outlet_turbulence.dat').exists():
                (folder/'outlet_turbulence.dat').write_bytes((baseline/'outlet_turbulence.dat').read_bytes())
            if replay:
                for filename in ('case.json','benchmark.in'):(folder/filename).write_bytes((baseline/filename).read_bytes())
            else:
                # Keep the initial velocity divergence-free and inlet-compatible.
                # Perturb transported turbulence only, then evolve all equations.
                factors=[1.,.85,1.1,1.]
                case={**config,'dt_s':dt,'mode':'compatible_velocity_turbulence_transient',
                      'initial_U_k_omega_pressure_factors':factors}
                signature=hashlib.sha256(json.dumps(case,sort_keys=True).encode()).hexdigest()
                line=f"{dt} {steps} {case['nu_m2_s']} {case['rho_kg_m3']} "+' '.join(map(str,factors))+f" {case['reference_pressure_acceleration_m_s2']}"
                (folder/'benchmark.in').write_text(line+'\n'+signature+'\n');atomic_json(folder/'case.json',case)
            return folder
        def execute(folder,tag,expected_failure=False):
            atomic_json(out/'status.json',{'state':'running','active_solvers':1,'cpu_limit':2,'case':folder.name,'checks':tests})
            with (folder/(tag+'.log')).open('w') as log:
                with subprocess.Popen([str(exe)],cwd=folder,env=env,stdout=log,stderr=subprocess.STDOUT) as child:
                    atomic_json(active_file,{**owner,'solver_pid':child.pid,'case_folder':str(folder)})
                    try:code=child.wait(timeout=600)
                    except subprocess.TimeoutExpired:
                        (folder/'STOP_AFTER_STEP').write_text('Verification watchdog; checkpoint only.\n')
                        try:child.wait(timeout=30)
                        except subprocess.TimeoutExpired:child.kill();child.wait()
                        raise RuntimeError('Open SST dynamics watchdog reached')
            if code and not expected_failure:raise subprocess.CalledProcessError(code,str(exe))
            return code
        replay=prepare('baseline_replay',a.dt,2000,True);execute(replay,'solver')
        same=(replay/'open_sst_checkpoint.bin').read_bytes()==(baseline/'open_sst_checkpoint.bin').read_bytes()
        check('same_source_preservation_replay',same,checkpoint_binary_identical=same)
        fields=[];records=[]
        for index,dt in enumerate((a.dt,a.dt/2,a.dt/4)):
            steps=round(a.end_time/dt)
            if steps<10 or abs(steps*dt-a.end_time)>1e-12:raise ValueError('End time must be an integer number of at least ten steps')
            folder=prepare(f'dt{index}',dt,steps);execute(folder,'solver')
            data=np.loadtxt(folder/'open_sst_fields.csv',delimiter=',',skiprows=1)
            if not np.isfinite(data).all():raise ValueError('Nonfinite transient fields')
            fields.append(data);complete=(folder/'completion.dat').read_text().split()
            # Raw checkpoint header: magic(8), signature(64), six int64 dimensions,
            # int64 completed step and float64 nondimensional time.
            raw=(folder/'open_sst_checkpoint.bin').read_bytes()
            saved_step=int(np.frombuffer(raw,dtype='<i8',count=1,offset=120)[0])
            saved_time=float(np.frombuffer(raw,dtype='<f8',count=1,offset=128)[0])*.1
            if int(complete[1])!=steps or saved_step!=steps or abs(saved_time-a.end_time)>1e-12:
                raise RuntimeError('Transient comparison times differ')
            records.append({'dt_s':dt,'steps':steps,'time_s':saved_time,'still_transient':complete[0]=='F',
                            'max_divergence_1_s':float(complete[3]),'max_relative_flux_defect':float(complete[4]),
                            'minimum_k':float(complete[6]),'minimum_omega':float(complete[7])})
        check('matched_transient_times_positive_turbulence_conservative_flow',
              all(r['still_transient'] and r['max_divergence_1_s']<1e-7 and r['max_relative_flux_defect']<1e-8 and r['minimum_k']>0 and r['minimum_omega']>0 for r in records),cases=records)
        nx,ny,nz=config['shape'];edges=np.array([float(v)*.02 for v in (baseline/'grid.dat').read_text().splitlines()[3].split()])
        weights=np.tile(np.repeat(np.diff(edges),nx),nz)
        acceleration=config['reference_pressure_acceleration_m_s2'];utau2=acceleration*(edges[-1]-edges[0])/2
        bulk=float(np.average(fields[0][:,3],weights=weights));pressure_scale=config['rho_kg_m3']*acceleration*.04
        metrics={}
        # Relative weighted field norms for nonzero scalars avoid a near-wall
        # omega maximum dominating the assessment; velocities use the bulk scale.
        for col,name,scale in ((3,'u',bulk),(4,'v',bulk),(6,'modified_pressure',pressure_scale),
                               (8,'k',utau2),(9,'omega',None),(10,'eddy_viscosity',None)):
            if scale is None:scale=float(np.sqrt(np.average(fields[-1][:,col]**2,weights=weights)))
            delta=[float(np.sqrt(np.average((fields[j][:,col]-fields[j+1][:,col])**2,weights=weights))/scale) for j in (0,1)]
            order=float(np.log2(delta[0]/delta[1])) if min(delta)>0 else None
            floor=max(delta)<1e-11;passed=(floor or (order is not None and order>.7 and delta[1]<delta[0])) and delta[1]<.01
            metrics[name]={'coarse_pair_scaled_L2':delta[0],'fine_pair_scaled_L2':delta[1],'observed_order':order,'roundoff_floor':floor,'passed':passed}
        check('coupled_native_open_sst_timestep_refinement',all(m['passed'] for m in metrics.values()),metrics=metrics)
        continuous=prepare('continuous',a.dt,36);split=prepare('split',a.dt,18)
        execute(continuous,'continuous');execute(split,'first')
        lines=(split/'benchmark.in').read_text().splitlines();params=lines[0].split();params[1]='36';lines[0]=' '.join(params)
        (split/'benchmark.in').write_text('\n'.join(lines)+'\n');execute(split,'resumed')
        same=(continuous/'open_sst_checkpoint.bin').read_bytes()==(split/'open_sst_checkpoint.bin').read_bytes()
        a1=np.loadtxt(continuous/'open_sst_fields.csv',delimiter=',',skiprows=1);b1=np.loadtxt(split/'open_sst_fields.csv',delimiter=',',skiprows=1)
        check('native_velocity_modified_pressure_k_omega_restart',same and np.array_equal(a1,b1),checkpoint_binary_identical=same,max_field_difference=float(abs(a1-b1).max()))
        mismatch=prepare('mismatch',a.dt,40);(mismatch/'open_sst_checkpoint.bin').write_bytes((split/'open_sst_checkpoint.bin').read_bytes())
        lines=(mismatch/'benchmark.in').read_text().splitlines();lines[1]='0'*64;(mismatch/'benchmark.in').write_text('\n'.join(lines)+'\n')
        code=execute(mismatch,'mismatch',True)
        check('wrong_restart_signature_rejected',code!=0 and 'Open SST restart configuration mismatch' in (mismatch/'mismatch.log').read_text())
        report={'passed':all(t['passed'] for t in tests),'tests':tests,'elapsed_s':time.perf_counter()-start,
                'executable_sha256':hashlib.sha256(exe.read_bytes()).hexdigest(),
                'scope':'Native planar open SST transient self-convergence and same-build U/V/W/modified-pressure/k/omega restart. Not an exact unsteady solution, developing entrance or arbitrary geometry validation.'}
        atomic_json(out/'status.json',{'state':'complete' if report['passed'] else 'failed','active_solvers':0,**report})
        atomic_json(ROOT/'verification/native_open_sst_dynamics.json',report)
        if not report['passed']:raise RuntimeError('Open SST dynamics acceptance failed; results retained')
    except BaseException as exc:
        current=json.loads((out/'status.json').read_text()) if (out/'status.json').exists() else {}
        if current.get('state') not in ('complete','failed'):
            atomic_json(out/'status.json',{'state':'failed','active_solvers':0,'error':str(exc),'tests':tests})
        raise
    finally:atomic_json(active_file,{**owner,'active':False,'solver_pid':None})


if __name__=='__main__':main()
