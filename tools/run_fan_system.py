"""Run an isolated actual rotating-IBM fan and fixed heatsink, without imposed Q."""
from pathlib import Path
import argparse,json,os,sys,time,subprocess,shutil,hashlib,struct
os.environ.update(OMP_NUM_THREADS='2',OMP_DYNAMIC='FALSE',OMP_STACKSIZE='64M',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import psutil
from lica_thermal.runner import atomic_json
from lica_thermal.cht import load,sha
from build_fan_cht import build


def execute(spec_path,out,steps=None,end_time=None,reuse_build=None,resume=None,cpus=2,reset_average=False):
    spec=load(spec_path);envspec=load(ROOT/'private/local_environment.json');source=Path(envspec['lica_source']);compiler=envspec['compiler']
    if spec['model']!='laminar_commissioning' or spec['density_model']!='constant':
        raise ValueError('Initial actual-rotor integration is explicitly laminar and constant-density; moving SST is not connected')
    if not 1<=cpus<=16:raise ValueError('CPU count must respect the user ceiling of 16')
    if reset_average and not resume:raise ValueError('Average reset requires a completed native restart')
    proc=psutil.Process();proc.cpu_affinity(proc.cpu_affinity()[:cpus]);os.environ['OMP_NUM_THREADS']=str(cpus)
    if os.name=='nt':proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    for name in ['active_run.json','active_entrance_verification.json','active_matched_bulk.json']:
        owner=load(ROOT/'runs'/name)
        if owner.get('active'):
            try:p=psutil.Process(owner['runner_pid'])
            except psutil.NoSuchProcess:continue
            if abs(p.create_time()-owner['runner_create_time'])<.001:raise RuntimeError('Another owned calculation is active')
    out=out.resolve();out.mkdir(parents=True,exist_ok=False);case=out/'case';case.mkdir()
    owner=dict(active=True,role='moving_fan_system',run=str(out),runner_pid=proc.pid,runner_create_time=proc.create_time(),solver_pid=None)
    active=ROOT/'runs/active_run.json';atomic_json(active,owner);started=time.monotonic()
    try:
        atomic_json(out/'input.json',spec);atomic_json(out/'status.json',dict(state='building',active_solvers=0))
        shape=spec['mesh']['cells'];axes=[np.linspace(a,b,n+1) for a,b,n in zip(spec['mesh']['lower_mm'],spec['mesh']['upper_mm'],shape)]
        if any(n%4 for n in (shape[0],shape[2])) or min(shape)<8:raise ValueError('Commissioning grid requires nx,nz multiples of four and >=8 cells/axis')
        if np.prod(shape)>300000:raise ValueError('Initial rotor integration preflight limit: 300000 cells')
        if reuse_build:
            archive=load(reuse_build/'provenance.json')
            if archive.get('grid_cells')!=list(shape):raise ValueError('Archived executable grid differs or lacks verified shape; rebuild')
            for path,digest in archive['extension_source_sha256'].items():
                if sha(ROOT/path)!=digest:raise ValueError('Fan source changed; build a fresh executable')
            for name,digest in archive['compiled_source_sha256'].items():
                if sha(reuse_build/(name+'.f90'))!=digest:raise ValueError('Archived native source changed')
            shutil.copytree(reuse_build,out/'build');exe=out/'build/lica_fan_cht.exe'
        else:exe=build(source,compiler,out/'build',shape)
        rotor=spec['rotor'];fluid=spec['fluid'];D=rotor['reference_diameter_m'];rpm=rotor['rpm'];tref=60/(abs(rpm)*np.pi)
        normalized=[(axes[0]+62.86)/(D*1000),axes[1]/(D*1000),axes[2]/(D*1000)]
        with (case/'grid.dat').open('w') as f:
            f.write(' '.join(str(n+1) for n in shape)+'\n');f.write(' '.join(f'{e[-1]-e[0]:.17g}' for e in normalized)+'\n')
            for e in normalized:f.write(' '.join(f'{x:.17g}' for x in e)+'\n')
        (case/'rotor.in').write_text(f"{D:.17g} {rpm:.17g} {fluid['nu_m2_s']:.17g} 0 {rotor['ramp_s']:.17g}\n.15\n",encoding='ascii')
        g=spec['geometry'];boxes=g['heatsink_boxes_mm']
        with (case/'fan_geometry.in').open('w') as f:
            f.write(' '.join(str(x) for x in [g['casing_radius_mm'],rotor['hub_radius_mm'],rotor['tip_radius_mm'],rotor['chord_mm'],rotor['thickness_mm'],rotor['pitch_deg'],rotor['blades'],rotor['hub_half_length_mm']])+'\n')
            f.write(str(len(boxes))+'\n')
            for b in boxes:f.write(' '.join(str(x) for x in b['lower_mm']+b['upper_mm'])+'\n')
        solve=spec['solve'];max_steps=steps or solve['max_steps'];end=end_time or solve['end_time_s']
        lines=(source/'setup/lica.in').read_text().splitlines();lines[1]='1000 0 '+str(int(resume is not None))+' 0 0 0'
        lines[3]=f"{max_steps} {solve['output_every_steps']} 100 {solve['output_every_steps']}"
        lines[5]=f"2 {solve['dt_cap_s']/tref:.17g} {solve['CFL']:.17g}"
        lines[7]='1e-7 2 0 8 300 0 170 1.8';lines[9]='0 3 0 .035 .035 1'
        lines[14]='initial.fld' if resume else 'none';(case/'lica.in').write_text('\n'.join(lines)+'\n',encoding='ascii')
        (case/'run_limit.in').write_text(f'{end/tref:.17g}\n',encoding='ascii')
        (case/'observer.in').write_text(f"{solve['sample_start_s']:.17g} {fluid['rho_kg_m3']:.17g} {solve['output_every_steps']}\n",encoding='ascii')
        physical={k:v for k,v in spec.items() if k not in ('name','solve')};physical['sample_start_s']=solve['sample_start_s']
        identity=hashlib.sha256(json.dumps(dict(physical=physical,compiled=load(out/'build/provenance.json')['compiled_source_sha256']),sort_keys=True).encode()).hexdigest()
        if resume:
            previous_status=load(resume/'status.json')
            if previous_status.get('active_solvers'):raise ValueError('Cannot resume a still-active native run')
            old=load(resume/'run_identity.json')
            if old['identity']!=identity:raise ValueError('Fan restart geometry/material/source identity mismatch')
            fields=sorted((resume/'case').glob('fld[0-9]*'))
            if not fields:raise ValueError('No native restart field')
            # Check BEFORE native launch; a hard-crash may leave a field and
            # accumulated average from different checkpoint generations.
            from lica_thermal.fan_system import read_snapshot
            snapshot=read_snapshot(resume,fields[-1])[-1]
            raw=(resume/'case/fan_average_restart.bin').read_bytes()
            if raw[:8]!=b'FANSUM01' or abs(struct.unpack_from('<d',raw,32)[0]-snapshot['snapshot_time_s'])>1e-10:
                raise ValueError('Native field and average checkpoint times differ; do not silently combine them')
            shutil.copy2(fields[-1],case/'initial.fld');shutil.copy2(resume/'case/fan_average_restart.bin',case/'fan_average_restart.bin')
            if reset_average:
                # Retain magic, dimensions and physical checkpoint time; reset
                # weight and accumulated sums explicitly for a fresh statistics
                # window AFTER the operating flow has passed the cycle gate.
                state=bytearray(raw);state[40:]=bytes(len(state)-40)
                (case/'fan_average_restart.bin').write_bytes(state)
        atomic_json(out/'run_identity.json',dict(identity=identity,source=str(source),resume=str(resume) if resume else None,average_reset=reset_average))
        atomic_json(out/'resources.json',dict(cpu_limit=cpus,priority='below_normal',available_GiB=psutil.virtual_memory().available/2**30))
        atomic_json(out/'status.json',dict(state='running',active_solvers=1));env=os.environ.copy();env['PATH']=str(Path(compiler).parent)+os.pathsep+env.get('PATH','')
        with (case/'solver.log').open('w') as log,subprocess.Popen([str(exe)],cwd=case,env=env,stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW) as child:
            atomic_json(active,dict(owner,solver_pid=child.pid,solver_create_time=psutil.Process(child.pid).create_time()))
            while True:
                try:code=child.wait(timeout=20);break
                except subprocess.TimeoutExpired:
                    if time.monotonic()-started>solve['wall_seconds']:
                        (case/'STOP_AFTER_STEP').write_text('Owned runner watchdog: checkpoint after the current step.\n',encoding='utf-8')
        if code:raise RuntimeError(f'Fan solver exited {code}; retain and inspect case/solver.log')
        progress=np.loadtxt(case/'run_progress.dat',skiprows=1);history=np.atleast_1d(np.genfromtxt(case/'fan_history.csv',delimiter=',',names=True))
        if not all(np.isfinite(history[n]).all() for n in history.dtype.names):raise ValueError('Nonfinite fan observations')
        result=dict(state='time_reached' if progress[1]>=end-1e-9 else 'segment_complete',active_solvers=0,steps=int(progress[0]),time_s=float(progress[1]),rpm=float(progress[2]),
            elapsed_s=time.monotonic()-started,final_Q_inlet_m3_s=float(history['Q_inlet_m3_s'][-1]),final_Q_outlet_m3_s=float(history['Q_outlet_m3_s'][-1]),
            time_averaged_convergence_verified=False,thermal_solved=False,moving_SST_connected=False,scope='Actual original moving-IBM rotor, fixed duct/heatsink and corrected equal-ambient pressure openings. Laminar constant-density commissioning; saved time/finite fields do not establish periodic or statistical convergence.')
        atomic_json(out/'result.json',result);atomic_json(out/'status.json',result);return result
    except BaseException as exc:
        atomic_json(out/'status.json',dict(state='failed',active_solvers=0,error=str(exc)));raise
    finally:atomic_json(active,dict(owner,active=False,solver_pid=None))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--case',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--steps',type=int);p.add_argument('--end-time',type=float);p.add_argument('--reuse-build',type=Path);p.add_argument('--resume-run',type=Path);p.add_argument('--cpus',type=int,default=2)
    p.add_argument('--reset-average',action='store_true',help='Start a fresh mean window from the resumed physical time')
    a=p.parse_args();print(json.dumps(execute(a.case,a.output,a.steps,a.end_time,a.reuse_build,a.resume_run,a.cpus,a.reset_average),indent=2))


if __name__=='__main__':main()
