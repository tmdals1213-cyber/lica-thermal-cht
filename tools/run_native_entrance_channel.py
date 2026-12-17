"""Planar laminar entrance flow with actual original LICA momentum/pressure."""
from pathlib import Path
import argparse,hashlib,json,os,subprocess,sys,time
os.environ.update(OMP_NUM_THREADS='2',OMP_DYNAMIC='FALSE',OMP_STACKSIZE='32M',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from lica_thermal.runner import atomic_json
from run_native_open_channel import build


def audit(folder):
    cfg=json.loads((folder/'case.json').read_text());nx,ny,nz=cfg['shape'];h=cfg['height_m'];length=cfg['length_m'];bulk=cfg['bulk_velocity_m_s']
    raw=np.loadtxt(folder/'flow.csv',delimiter=',',skiprows=1)
    if raw.shape!=(nx*ny*nz,7) or not np.isfinite(raw).all():raise ValueError('Incomplete/nonfinite entrance fields')
    field=raw.reshape(nx,ny,nz,7,order='F');x=field[:,0,0,0];y=field[0,:,0,1]
    u=field[:,:,:,3].mean(axis=2);v=field[:,:,:,4].mean(axis=2);pressure=field[:,:,:,6].mean(axis=2)
    section_bulk=u.mean(axis=1);section_pressure=pressure.mean(axis=1)
    # Quadratic interpolation of four central cells avoids equating the maximum
    # sampled cell value with the actual centerline value on an even grid.
    near=np.argsort(abs(y-h/2))[:4];q=(y[near]-h/2)/h
    matrix=np.column_stack((np.ones(4),q,q*q));center=np.linalg.lstsq(matrix,u[:,near].T,rcond=None)[0][0]
    def entry_length(fraction):
        target=1.5*bulk*fraction;good=center>=target
        persistent=np.logical_and.accumulate(good[::-1])[::-1];indices=np.flatnonzero(persistent)
        if not len(indices):return None
        j=int(indices[0])
        if j==0:return float(x[0])
        return float(x[j-1]+(target-center[j-1])/(center[j]-center[j-1])*(x[j]-x[j-1]))
    lengths={f'L{round(100*f)}_m':entry_length(f) for f in (.98,.99)}
    exact=6*bulk*(y/h)*(1-y/h);downstream=(x>=.8*length)&(x<=.9*length)
    profile=u[downstream].mean(axis=0);error=float(np.sqrt(np.mean((profile-exact)**2)/np.mean(exact**2)))
    fit=(x>=.6*length)&(x<=.9*length);gradient=-float(np.polyfit(x[fit],section_pressure[fit],1)[0])
    exact_gradient=12*cfg['rho_kg_m3']*cfg['nu_m2_s']*bulk/h**2;gradient_error=abs(gradient/exact_gradient-1)
    completion=(folder/'completion.dat').read_text().split();max_v=float(abs(v).max())
    max_bulk_error=float(abs(section_bulk/bulk-1).max())
    variation=float(np.max(np.sqrt(np.mean((u-u[-1])**2,axis=1)))/bulk)
    symmetry=float(abs(u-u[:,::-1]).max()/bulk);z_spread=float(np.max(np.ptp(field[:,:,:,3:6],axis=2))/bulk)
    result={'converged':completion[0]=='T','steps':int(completion[1]),'max_step_change':float(completion[2]),
            'max_divergence_1_s':float(completion[3]),'max_relative_flux_defect':float(completion[4]),
            'bulk_relative_error_max':max_bulk_error,'farfield_velocity_relative_L2':error,
            'farfield_pressure_gradient_Pa_m':gradient,'analytic_pressure_gradient_Pa_m':exact_gradient,'pressure_gradient_relative_error':gradient_error,
            'farfield_centerline_over_bulk':float(np.mean(center[downstream])/bulk),'max_transverse_velocity_m_s':max_v,
            'streamwise_profile_variation_over_bulk':variation,'velocity_symmetry_error_over_bulk':symmetry,'spanwise_velocity_variation_over_bulk':z_spread,
            **lengths,'entry_lengths_over_H_Re':{key:None if value is None else value/(h*cfg['Re_H']) for key,value in lengths.items()},
            'shape':cfg['shape'],'Re_H':cfg['Re_H'],'Re_Dh':2*cfg['Re_H'],'native_momentum_pressure_executed':True,
            'complete_entrance_gate':False,'scope':'Single planar laminar entrance case and far-field checks. Independent x/y/time/domain refinement and literature boundary matching remain separate.'}
    conserved=max_bulk_error<1e-8 and result['max_divergence_1_s']<1e-7 and result['max_relative_flux_defect']<1e-8
    result['passed']=bool(result['converged'] and error<.01 and gradient_error<.01 and conserved and all(value is not None for value in lengths.values()) and max_v>1e-6*bulk and variation>.01 and symmetry<1e-7 and z_spread<1e-7)
    if cfg.get('analysis_mode')=='fixed_time_transient':
        saved=(folder/'open_checkpoint.bin').read_bytes()
        step=int(np.frombuffer(saved,dtype='<i8',count=1,offset=120)[0]);t=float(np.frombuffer(saved,dtype='<f8',count=1,offset=128)[0])*.1
        result.update(analysis_mode='fixed_time_transient',time_s=t,
                      scope='Fixed-time laminar entrance snapshot; conservation/symmetry and matching time only. Not steady far-field or timestep self-convergence acceptance.')
        result['passed']=bool(not result['converged'] and step==result['steps'] and abs(t-cfg['transient_end_s'])<1e-12 and conserved and symmetry<1e-7 and z_spread<1e-7)
    table=np.column_stack((x,x/h,center/bulk,section_bulk/bulk,section_pressure))
    np.savetxt(folder/'entrance_sections.csv',table,delimiter=',',header='x_m,x_over_H,centerline_U_over_Ub,section_Ub_over_inlet_Ub,section_pressure_Pa',comments='',fmt='%.15g')
    return result


def main():
    import psutil
    proc=psutil.Process();proc.cpu_affinity(proc.cpu_affinity()[:2])
    if os.name=='nt':proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,required=True);p.add_argument('--compiler',required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--grids',default='64x32',help='Comma-separated Nx x Ny meshes')
    p.add_argument('--re',type=float,default=50.,help='Reynolds number based on full gap, not hydraulic diameter')
    p.add_argument('--length-heights',type=float,default=20.);p.add_argument('--dt',type=float,default=.0002)
    p.add_argument('--transient-end',type=float,help='Fixed physical end time; record an unsteady snapshot rather than require stationary far-field agreement')
    p.add_argument('--max-steps',type=int,default=5000);p.add_argument('--wall-seconds',type=float,default=3600);a=p.parse_args()
    grids=[tuple(map(int,g.split('x'))) for g in a.grids.split(',')]
    if a.transient_end is not None:
        steps=round(a.transient_end/a.dt) if a.dt>0 else 0
        if steps<40 or abs(steps*a.dt-a.transient_end)>1e-12:raise ValueError('Transient end requires at least forty integral timesteps')
        a.max_steps=steps
    if any(len(g)!=2 or min(g)<8 or g[1]%2 for g in grids) or min(a.re,a.length_heights,a.dt,a.wall_seconds)<=0 or a.max_steps<40:
        raise ValueError('Invalid positive entrance controls or even wall-normal grids')
    active_file=ROOT/'runs/active_run.json'
    if active_file.exists():
        old=json.loads(active_file.read_text())
        if old.get('active') and old.get('runner_pid'):
            try:
                other=psutil.Process(old['runner_pid'])
                if abs(other.create_time()-old['runner_create_time'])<1e-3:raise RuntimeError('Another native runner is active')
            except psutil.NoSuchProcess:pass
    out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
    owner={'active':True,'run':str(out),'runner_pid':os.getpid(),'runner_create_time':proc.create_time()};atomic_json(active_file,owner)
    env=os.environ.copy();env['PATH']=str(Path(a.compiler).parent)+os.pathsep+env.get('PATH','');results=[];start=time.perf_counter()
    try:
        atomic_json(out/'status.json',{'state':'building','active_solvers':0,'cpu_limit':2})
        allocated=max(max(g) for g in grids);exe=build(a.source,a.compiler,out/'build',env,allocated)
        provenance=json.loads((out/'build/provenance.json').read_text());height=.002;nu=1e-5;rho=1.2
        bulk=a.re*nu/height;length=a.length_heights*height;acc=12*nu*bulk/height**2
        for nx,ny in grids:
            folder=out/f'nx{nx}_ny{ny}';folder.mkdir();edges=[np.linspace(0,length,nx+1),np.linspace(0,height,ny+1),np.linspace(0,height,5)]
            np.savetxt(folder/'inlet.dat',np.full(ny,bulk),fmt='%.17g')
            with (folder/'grid.dat').open('w') as f:
                f.write(f'{nx+1} {ny+1} 5\n{length/.02:.17g} {height/.02:.17g} {height/.02:.17g}\n')
                for edge in edges:f.write(' '.join(f'{v/.02:.17g}' for v in edge)+'\n')
            cfg={'model':'laminar','shape':[nx,ny,4],'height_m':height,'length_m':length,'span_m':height,'nu_m2_s':nu,'rho_kg_m3':rho,
                 'bulk_velocity_m_s':bulk,'Re_H':a.re,'dt_s':a.dt,'initial_velocity':'Uniform and inlet-compatible; walls enforced by solver',
                 'analysis_mode':'steady' if a.transient_end is None else 'fixed_time_transient','transient_end_s':a.transient_end,
                 'initial_pressure':'Fully-developed linear estimate only; pressure evolves without imposed body force',
                 'body_acceleration_applied':False,'reference_pressure_acceleration_m_s2':acc,
                 'boundary_scope':'Uniform prescribed U, zero transverse inlet velocity; stationary no-slip y walls; periodic z; pressure outlet',
                 'checkpoint_build_layout':[allocated+1,allocated+1,5],'compiled_source_sha256':provenance['compiled_source_sha256'],
                 'input_sha256':{name:hashlib.sha256((folder/name).read_bytes()).hexdigest() for name in ('grid.dat','inlet.dat')}}
            atomic_json(folder/'case.json',cfg);signature=hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()
            (folder/'benchmark.in').write_text(f'{a.dt} {a.max_steps} {nu} {rho} 1 1 {acc}\n{signature}\n')
            atomic_json(out/'status.json',{'state':'running','active_solvers':1,'cpu_limit':2,'case':folder.name,'completed_cases':results})
            with (folder/'solver.log').open('w') as log:
                with subprocess.Popen([str(exe)],cwd=folder,env=env,stdout=log,stderr=subprocess.STDOUT) as child:
                    atomic_json(active_file,{**owner,'solver_pid':child.pid,'case_folder':str(folder)})
                    try:code=child.wait(timeout=a.wall_seconds)
                    except subprocess.TimeoutExpired:
                        (folder/'STOP_AFTER_STEP').write_text('Entrance watchdog; checkpoint is not acceptance.\n')
                        try:child.wait(timeout=30)
                        except subprocess.TimeoutExpired:child.kill();child.wait()
                        raise RuntimeError('Entrance watchdog reached; checkpoint retained')
                    if code:raise subprocess.CalledProcessError(code,str(exe))
            result=audit(folder);atomic_json(folder/'result.json',result);results.append(result);print(json.dumps(result),flush=True)
            if not result['passed']:raise RuntimeError('Entrance case failed its single-case checks; refine/diagnose before acceptance')
        report={'passed':True,'cases':results,'elapsed_s':time.perf_counter()-start,'complete_entrance_gate':False,
                'scope':'Executed planar laminar entrance cases with explicit steady/transient audit mode; mesh/time/domain sensitivity and independent entrance reference remain separate gates.'}
        atomic_json(out/'status.json',{'state':'complete','active_solvers':0,**report});atomic_json(ROOT/'verification/native_entrance_channel.json',report)
    except BaseException as exc:
        atomic_json(out/'status.json',{'state':'failed','active_solvers':0,'error':str(exc),'cases':results});raise
    finally:atomic_json(active_file,{**owner,'active':False,'solver_pid':None})


if __name__=='__main__':main()
