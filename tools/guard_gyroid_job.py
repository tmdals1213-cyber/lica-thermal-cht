"""Finite PBS worker: prerequisite, deadline, memory guard and restart receipt."""
from pathlib import Path
import os,sys,json,time,subprocess,signal,hashlib,shutil
import psutil
ROOT=Path(__file__).resolve().parents[1]


def atomic(path,data):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(data,indent=2));tmp.replace(path)


def main():
    os.chdir(str(ROOT));case=json.loads((ROOT/'campaign_case.json').read_text())
    deadline=case['deadline_epoch'];start=time.time();mono_start=time.monotonic();p=None;reason=None;requested=None;peak=0;disk_check=0;case_bytes=0
    # Compute nodes are not clock-synchronized. Calibrate the campaign window
    # to the head node once, then use a monotonic elapsed clock.
    if case.get('clock_host'):
        response=subprocess.check_output(['ssh','-n','-o','BatchMode=yes','-o','ConnectTimeout=5',case['clock_host'],
            'python3','-c','"import time; print(time.time())"'],timeout=10)
        campaign_start=float(response)
    else:campaign_start=start
    resultpath=ROOT/'runs/result/result.json'
    def terminal(state,accepted=False,**kw):
        atomic(ROOT/'terminal.json',dict(state=state,accepted=accepted,active_solvers=0,elapsed_s=time.time()-start,
            completed_epoch=time.time(),job_id=os.environ.get('PBS_JOBID'),peak_rss_GiB=peak/2**30,**kw))
    if campaign_start>=deadline:terminal('campaign_window_expired');return 2
    if case.get('predecessor') and case.get('require_predecessor_success',True):
        try:ok=json.loads((Path(case['predecessor'])/'terminal.json').read_text()).get('accepted')
        except (OSError,ValueError):ok=False
        if not ok:terminal('blocked_by_predecessor');return 3
    if resultpath.exists() and json.loads(resultpath.read_text()).get('passed'):
        terminal('already_complete',True);return 0
    if case.get('mode')=='selected_design':
        selection_path=Path(case['selection_path']);raw=selection_path.read_bytes();selection=json.loads(raw)
        case.update(selection['design'])
        atomic(ROOT/'resolved_design.json',dict(selected_id=selection['selected_id'],design=selection['design'],
            selection_sha256=hashlib.sha256(raw).hexdigest(),selection_path=str(selection_path),n=case['n']))
    argv=[sys.executable,'-u','tools/run_gyroid_surface.py','--n',str(case['n']),'--core-periods',str(case['core_periods']),
        '--mass-flow',str(case['mass_flow_kg_h']/3600),'--method','steady_krylov','--steps','100','--output','runs/result']
    argv.extend(['--thermal-solver',case.get('thermal_solver','direct')])
    argv.extend(['--pressure-solver',case.get('pressure_solver','direct')])
    if case.get('reuse_flow_run'):argv.extend(['--reuse-flow-run',case['reuse_flow_run']])
    if case.get('pyamg_path'):os.environ['GYROID_PYAMG_PATH']=case['pyamg_path']
    for option in ('harmonic','width_mod','axial_ratio','transverse_ratio','grade'):
        if option in case:argv.extend(['--'+option.replace('_','-'),str(case[option])])
    if case.get('mode')=='thermal_recovery':
        argv=[sys.executable,'-u','tools/recover_gyroid_thermal.py','--flow-run',case['flow_source'],'--output','runs/result']
    if case.get('mode')=='cpu_loop_component':
        argv=[sys.executable,'-u','tools/run_cpu_loop_component.py','--component',case['component'],
              '--h-mm',str(case['h_mm']),'--flow-L-min',str(case['flow_L_min']),
              '--heater-W',str(case.get('heater_W',50.)),'--output','runs/result']
        if case.get('layered_package'):argv.append('--layered-package')
        for key in ('pitch_mm','sheet_family','sheet_level','hot_start','axial_cycles','grade','bend','taper'):
            if case.get(key) is not None:argv.extend(['--'+key.replace('_','-'),str(case[key])])
        if case.get('check_ports'):argv.append('--check-ports')
        if case.get('flow_seed_run'):argv.extend(['--flow-seed-run',case['flow_seed_run']])
        if 'krylov_inner_m' in case:argv.extend(['--krylov-inner-m',str(case['krylov_inner_m'])])
        if 'krylov_rdiff' in case:argv.extend(['--krylov-rdiff',str(case['krylov_rdiff'])])
        if 'inlet_profile' in case:argv.extend(['--inlet-profile',case['inlet_profile']])
        if 'advection' in case:argv.extend(['--advection',case['advection']])
        if 'cold_plate_layout' in case:argv.extend(['--cold-plate-layout',case['cold_plate_layout']])
        if 'projection_metric' in case:argv.extend(['--projection-metric',case['projection_metric']])
        if case.get('physical_refinement'):argv.append('--physical-refinement')
        if case.get('local_mass_basis'):argv.append('--local-mass-basis')
        if 'steady_method' in case:argv.extend(['--steady-method',case['steady_method']])
    if case.get('resume'):argv.append('--resume')
    def stopping(signum,frame):
        nonlocal reason,requested
        reason='scheduler_stop';requested=requested or time.time()
    signal.signal(signal.SIGTERM,stopping);signal.signal(signal.SIGINT,stopping)
    try:
        with (ROOT/'run.log').open('a' if case.get('resume') else 'w',buffering=1) as log:
            p=subprocess.Popen(argv,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            proc=psutil.Process(p.pid);proc.cpu_percent()
            while p.poll() is None:
                now=time.time();rss=0
                try:
                    rss=sum(q.memory_info().rss for q in [proc]+proc.children(recursive=True) if q.is_running())
                    cpu=proc.cpu_percent();peak=max(peak,rss)
                except psutil.Error:cpu=None
                mem=psutil.virtual_memory()
                disk_free=shutil.disk_usage(ROOT).free
                if now-disk_check>30:
                    case_bytes=0
                    for f in ROOT.rglob('*'):
                        try:
                            if f.is_file():case_bytes+=f.stat().st_size
                        except FileNotFoundError:pass # Atomic checkpoint rename during observation.
                    disk_check=now
                atomic(ROOT/'runtime.json',dict(pid=p.pid,create_time=proc.create_time(),rss_GiB=rss/2**30,
                    peak_rss_GiB=peak/2**30,cpu_percent_of_one_core=cpu,cpu_equivalent=cpu/100 if cpu is not None else None,
                    elapsed_s=now-start,observed_epoch=now,stop_reason=reason,disk_free_GiB=disk_free/2**30,case_storage_GiB=case_bytes/2**30))
                if not reason:
                    if rss>case['rss_limit_GiB']*2**30:reason='memory_limit'
                    elif mem.available<4*2**30:reason='node_memory_reserve'
                    elif disk_free<case.get('disk_reserve_GiB',120)*2**30:reason='shared_disk_reserve'
                    elif case_bytes>case.get('case_storage_limit_GiB',12)*2**30:reason='case_storage_limit'
                    elif campaign_start+time.monotonic()-mono_start>=deadline:reason='campaign_window_expired'
                    elif time.monotonic()-mono_start>=case['walltime_s']-300:reason='case_walltime'
                    if not reason and case.get('require_pressure_factor',False):
                        for name in ('hot','cold','water'):
                            operator=ROOT/'runs/result'/(name+'_operator.json')
                            if operator.exists() and json.loads(operator.read_text()).get('pressure_solver','Sparse direct LU')=='Sparse direct LU' and json.loads(operator.read_text()).get('factor_nnz')==0:
                                reason='pressure_factorization_failed';break
                    if reason:requested=now
                if reason:
                    out=ROOT/'runs/result'
                    if out.is_dir():(out/'STOP_AFTER_STEP').touch()
                    # Krylov callback checkpoints are graceful; factorization has no mid-stage restart.
                    grace=0 if reason in ('memory_limit','node_memory_reserve','pressure_factorization_failed') else 90
                    if now-requested>=grace:
                        os.killpg(p.pid,signal.SIGTERM)
                        try:p.wait(timeout=10)
                        except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait()
                time.sleep(3)
        code=p.returncode
        try:result=json.loads(resultpath.read_text())
        except (OSError,ValueError):result={}
        accepted=code==0 and result.get('passed') is True
        terminal('complete' if accepted else (reason or 'failed'),accepted,returncode=code,
            checkpoint_available=any((ROOT/'runs/result').glob('*_newton.npz')))
        if case.get('cpu_system_root'):
            # Independent completed CFD components can update the system report.
            # Analysis must never convert a failed component to an accepted run.
            try:
                post=subprocess.run([sys.executable,'tools/assemble_cpu_loop.py','--root',case['cpu_system_root']],
                    stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=180,universal_newlines=True)
                (ROOT/'system_postprocess.log').write_text(post.stdout)
            except Exception as e:(ROOT/'system_postprocess.log').write_text(type(e).__name__+': '+str(e))
        if case.get('postprocess_root'):
            # Optional saved-field reporting cannot change solver acceptance.
            # The analysis wrapper takes a nonblocking inter-job lock.
            try:
                report=subprocess.run([sys.executable,case['postprocess_root']+'/tools/refresh_gyroid_analysis.py',
                    '--registry',case['registry_path'],'--output',case['postprocess_root']+'/analysis'],
                    stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=600,universal_newlines=True)
                (ROOT/'postprocess.log').write_text(report.stdout)
            except Exception as e:(ROOT/'postprocess.log').write_text(type(e).__name__+': '+str(e))
        return 0 if accepted else 4
    except Exception as e:
        if p and p.poll() is None:
            os.killpg(p.pid,signal.SIGTERM)
            try:p.wait(timeout=10)
            except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait()
        terminal('guard_failed',error=type(e).__name__+': '+str(e)[:200]);return 5


if __name__=='__main__':sys.exit(main())
