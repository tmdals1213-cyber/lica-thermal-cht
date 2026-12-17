"""Find a native periodic SST pressure gradient for a specified bulk velocity.

Each trial re-solves native momentum/k/omega, checks stationary balance and the
independent FV reference. Only the imposed pressure gradient changes. This is
an operating-point solve, not turbulence-model calibration or profile scaling.
"""
from pathlib import Path
import argparse, hashlib, json, math, os, struct, subprocess, sys, time
os.environ.update(OMP_NUM_THREADS='2',OMP_DYNAMIC='FALSE',OMP_STACKSIZE='32M',
                  OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import psutil
from lica_thermal.runner import atomic_json
from lica_thermal.native_channel_audit import audit_channel


def load(p): return json.loads(p.read_text(encoding='utf-8'))
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()


def next_acceleration(points,target):
    """Safeguarded secant in G, with a positive bounded first extrapolation."""
    g,u=points[-1]
    if len(points)>1 and abs(u-points[-2][1])>1e-12*target:
        pg,pu=points[-2]; proposal=g+(target-u)*(g-pg)/(u-pu)
    else: proposal=g*(target/u)**2
    below=[(gg,uu) for gg,uu in points if uu<target]
    above=[(gg,uu) for gg,uu in points if uu>target]
    if below and above:
        lo=max(below,key=lambda x:x[0])[0];hi=min(above,key=lambda x:x[0])[0]
        if not lo<hi:raise ValueError('Nonmonotone native bulk response')
        if not lo<proposal<hi:proposal=.5*(lo+hi)
    if not math.isfinite(proposal) or not .5*g<=proposal<=2*g:
        raise ValueError('Pressure-gradient extrapolation outside allowed range')
    return float(proposal)


def archive_checkpoint(case):
    """Keep validated complete generations without editing the live checkpoint."""
    checkpoint=case/'rans_checkpoint.bin'
    if not checkpoint.exists():return
    before=checkpoint.stat();data=checkpoint.read_bytes();after=checkpoint.stat()
    if (before.st_size,before.st_mtime_ns)!=(after.st_size,after.st_mtime_ns) or len(data)<112:return
    cfg=load(case/'case.json');dims=struct.unpack_from('<3q',data,72)
    if data[:8]!=b'LICARAN1' or list(dims)!=[cfg['nx'],cfg['ny'],cfg['nz']]:return
    signature=(case/'benchmark.in').read_text().splitlines()[1].strip()
    if data[8:72].decode('ascii').strip()!=signature:return
    nc=math.prod(dims);nv=math.prod(m+1 for m in cfg['checkpoint_build_layout'])
    if len(data)!=112+8*(3*nv+2*nc):return
    values=np.frombuffer(data,dtype='<f8',offset=112)
    if not np.isfinite(values).all() or values[-2*nc:].min()<=0:return
    step,native_time=struct.unpack_from('<qd',data,96)
    if step<1 or abs(native_time*.1-step*cfg['dt_s'])>1e-8:return
    archive=case/'checkpoint_archive';archive.mkdir(exist_ok=True)
    target=archive/f'step{step:06}.bin'
    if target.exists():return
    temp=target.with_suffix('.tmp');temp.write_bytes(data);temp.replace(target)
    atomic_json(target.with_suffix('.json'),dict(step=step,time_s=native_time*.1,
        sha256=hashlib.sha256(data).hexdigest(),signature=signature,dimensions=list(dims),
        scope='Validated stable native checkpoint generation; restoration not exercised by this monitor.'))


def main():
    proc=psutil.Process();proc.cpu_affinity(proc.cpu_affinity()[:2])
    if os.name=='nt':proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True);p.add_argument('--compiler',required=True)
    p.add_argument('--seed-run',type=Path,required=True);p.add_argument('--half-grid',type=int,required=True)
    p.add_argument('--target-bulk',type=float,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--relative-tolerance',type=float,default=1e-6)
    p.add_argument('--max-trials',type=int,default=6);p.add_argument('--max-steps',type=int,default=30000)
    p.add_argument('--dt',type=float,default=.0005);p.add_argument('--wall-seconds',type=float,default=172800)
    a=p.parse_args()
    if (a.half_grid<8 or a.max_trials<1 or a.max_steps<1 or not all(math.isfinite(v) and v>0
            for v in [a.target_bulk,a.relative_tolerance,a.dt,a.wall_seconds]) or a.relative_tolerance>1e-5):
        p.error('Invalid controls or overly loose bulk tolerance')
    for name in ['active_run.json','active_entrance_verification.json','active_matched_bulk.json']:
        path=ROOT/'runs'/name
        if path.exists():
            owner=load(path)
            if owner.get('active'):
                try:q=psutil.Process(owner['runner_pid'])
                except psutil.NoSuchProcess:continue
                if abs(q.create_time()-owner['runner_create_time'])<.001:raise RuntimeError('Another native runner/controller is active')
    seed=a.seed_run.resolve()/f'half_ny{a.half_grid}';cfg=load(seed/'case.json');old=load(seed/'result.json')
    spec=load(ROOT/'cases/rans_channel.json');h=spec['half_height_m']
    if not old['passed'] or not old['converged']:raise ValueError('Seed reference must be accepted')
    if cfg['nu_m2_s']!=spec['nu_m2_s'] or cfg['rho_kg_m3']!=spec['rho_kg_m3']:raise ValueError('Seed fluid differs')
    if sha(seed/'grid.dat')!=cfg['grid_sha256']:raise ValueError('Seed grid changed')
    provenance=load(a.seed_run/'build/provenance.json')
    for name,digest in provenance['compiled_source_sha256'].items():
        if sha(a.seed_run/'build'/f'{name}.f90')!=digest:raise ValueError('Seed archived source changed')
    edges=np.fromstring((seed/'grid.dat').read_text().splitlines()[3],sep=' ')*.02
    profile=np.loadtxt(seed/'rans_profile.csv',delimiter=',',skiprows=1)
    audit=audit_channel(edges,profile,np.loadtxt(seed/'rans_closure.csv',delimiter=','),
                        cfg['nu_m2_s'],cfg['acceleration_m_s2'],np.loadtxt(seed/'profile_symmetry.dat'))
    if not audit['passed'] or abs(edges[-1]-2*h)>1e-12:raise ValueError('Seed stationary audit/height failed')
    bulk=float(np.average(profile[:,1],weights=np.diff(edges)))
    if abs(bulk/old['bulk_velocity_m_s']-1)>1e-12:raise ValueError('Seed bulk receipt differs')
    out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
    frozen={str(q.relative_to(ROOT)):sha(q) for pattern in ['src/**/*.f90','lica_thermal/*.py','tools/*.py'] for q in ROOT.glob(pattern)}
    closure_build=load(ROOT/'build/sst2003m_build.json')
    if closure_build['source_sha256']!=sha(ROOT/'src/sst2003m_core.f90'):
        raise ValueError('Independent reference closure library is stale')
    for q in [ROOT/'build/sst2003m_build.json',ROOT/'build'/('sst2003m_core.dll' if os.name=='nt' else 'libsst2003m_core.so')]:
        frozen[str(q.relative_to(ROOT))]=sha(q)
    manifest=dict(target_bulk_m_s=a.target_bulk,target_Re_H=a.target_bulk*2*h/spec['nu_m2_s'],
        relative_bulk_tolerance=a.relative_tolerance,half_grid=a.half_grid,
        seed=str(seed),seed_evidence={n:sha(seed/n) for n in ['case.json','result.json','grid.dat','rans_profile.csv','rans_closure.csv']},
        frozen_source_sha256=frozen,cpu_limit=2,priority='below_normal',max_trials=a.max_trials,
        arguments=vars(a)|{'source':str(a.source),'seed_run':str(a.seed_run),'output':str(out)},
        scope='Matched-bulk native periodic reference preparation. No entrance, EARSM, or heat-transfer gate is accepted.')
    atomic_json(out/'manifest.json',manifest)
    owner=dict(active=True,run=str(out),runner_pid=proc.pid,runner_create_time=proc.create_time())
    active=ROOT/'runs/active_matched_bulk.json';atomic_json(active,owner)
    points=[(cfg['acceleration_m_s2'],bulk)];trials=[];started=time.perf_counter()
    try:
        for index in range(1,a.max_trials+1):
            for name,digest in frozen.items():
                if sha(ROOT/name)!=digest:raise RuntimeError(f'Frozen source changed: {name}')
            g=next_acceleration(points,a.target_bulk)
            trial=out/f'trial_{index:02}';trial_spec=dict(spec)
            trial_spec['friction_reynolds_number']=math.sqrt(g*h)*h/spec['nu_m2_s']
            trial_spec['grids']=[a.half_grid]
            spec_path=out/f'trial_{index:02}_spec.json';atomic_json(spec_path,trial_spec)
            command=[sys.executable,str(ROOT/'tools/run_native_rans_channel.py'),'--source',str(a.source),
                '--compiler',a.compiler,'--output',str(trial),'--grids',str(a.half_grid),'--case',str(spec_path),
                '--dt',str(a.dt),'--max-steps',str(a.max_steps),'--wall-seconds',str(a.wall_seconds),'--no-canonical-receipt']
            atomic_json(out/f'trial_{index:02}_command.json',command)
            atomic_json(out/'status.json',dict(state='running',trial=index,acceleration_m_s2=g,
                        cpu_limit=2,completed_trials=trials,target_bulk_m_s=a.target_bulk))
            with (out/f'trial_{index:02}.log').open('w') as log:
                with subprocess.Popen(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT) as child:
                    atomic_json(active,dict(owner,child_runner_pid=child.pid,child_runner_create_time=psutil.Process(child.pid).create_time()))
                    while True:
                        try:code=child.wait(timeout=30);break
                        except subprocess.TimeoutExpired:archive_checkpoint(trial/f'half_ny{a.half_grid}')
                    archive_checkpoint(trial/f'half_ny{a.half_grid}')
            if code:raise RuntimeError(f'Native trial {index} failed; saved fields are not an accepted reference')
            case=trial/f'half_ny{a.half_grid}';result=load(case/'result.json');config=load(case/'case.json')
            if not result['passed'] or not result['stationary_balance_audit']['passed']:raise RuntimeError('Trial native acceptance failed')
            actual_g=config['acceleration_m_s2'];actual_bulk=result['bulk_velocity_m_s']
            error=abs(actual_bulk/a.target_bulk-1)
            record=dict(trial=index,run=str(trial),acceleration_m_s2=actual_g,bulk_velocity_m_s=actual_bulk,
                        relative_bulk_error=error,passed_native_checks=True,result_sha256=sha(case/'result.json'))
            trials.append(record);points.append((actual_g,actual_bulk));print(json.dumps(record),flush=True)
            if error<a.relative_tolerance:
                report=dict(state='complete',passed=True,active_solvers=0,target_bulk_m_s=a.target_bulk,
                    relative_bulk_tolerance=a.relative_tolerance,accepted_reference_run=str(trial),
                    trials=trials,elapsed_s=time.perf_counter()-started,complete_entrance_gate=False,
                    scope=manifest['scope'])
                atomic_json(out/'status.json',report);atomic_json(out/'result.json',report);return
        raise RuntimeError('Bulk matching exhausted its trial budget; do not accept unmatched references')
    except BaseException as exc:
        atomic_json(out/'status.json',dict(state='failed',passed=False,active_solvers=0,error=str(exc),trials=trials,complete_entrance_gate=False));raise
    finally:atomic_json(active,dict(owner,active=False))


if __name__=='__main__':main()
