"""Finish this one owned application after its serial solver exits; no new solves."""
from pathlib import Path
import argparse, json, os, subprocess, sys, time
from datetime import datetime
from zoneinfo import ZoneInfo
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import psutil
from lica_thermal.runner import atomic_json
from lica_thermal.cht import sha
STUDY=ROOT/'runs/heatsink_application_001'


def alive(pid,created):
    try:return abs(psutil.Process(pid).create_time()-created)<.001
    except psutil.NoSuchProcess:return False


def main():
    global STUDY
    parser=argparse.ArgumentParser();parser.add_argument('--study',type=Path,default=STUDY)
    parser.add_argument('--report',type=Path,default=ROOT/'reports/heatsink_application_001')
    parser.add_argument('--verify-segregated',action='store_true');args=parser.parse_args()
    STUDY=args.study.resolve();report=args.report.resolve()
    if not STUDY.is_relative_to(ROOT/'runs') or not report.is_relative_to(ROOT/'reports'):raise ValueError('Project-local study and report required')
    proc=psutil.Process();cpus=proc.cpu_affinity();proc.cpu_affinity(cpus[4:6] if len(cpus)>5 else cpus[:2])
    proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    path=STUDY/'postprocess_owner.json'
    if path.exists():raise FileExistsError('Do not create a duplicate finisher')
    controller=json.loads((ROOT/'runs/active_thermal_application.json').read_text())
    if Path(controller['run']).resolve()!=STUDY:raise ValueError('Controller does not own the selected study')
    script=ROOT/'tools/report_heatsink_application.py';script_hash=sha(script)
    verifier=ROOT/'tools/check_segregated_coupling.py';verifier_hash=sha(verifier) if args.verify_segregated else None
    own=dict(active=True,runner_pid=proc.pid,runner_create_time=proc.create_time(),
             role='wait_for_this_case_then_postprocess',controller=controller,report_script_sha256=script_hash,verifier_sha256=verifier_hash)
    atomic_json(path,own)
    try:
        while alive(controller['runner_pid'],controller['runner_create_time']):time.sleep(5)
        status=json.loads((STUDY/'status.json').read_text())
        if status['state']!='calculations_complete':raise RuntimeError('Solver did not complete both conditions: '+str(status))
        for file in STUDY.glob('*_process.json'):
            d=json.loads(file.read_text())
            if d.get('active') or alive(d['pid'],d['create_time']):raise RuntimeError('An owned child has not exited')
        if sha(script)!=script_hash:raise RuntimeError('Postprocessing script changed while waiting')
        if args.verify_segregated:
            if STUDY!=ROOT/'runs/heatsink_segregated_001' or sha(verifier)!=verifier_hash:raise RuntimeError('Segregated verification identity differs')
            with (STUDY/'verification.log').open('x',encoding='utf-8') as log:
                subprocess.run([sys.executable,str(verifier),'--final'],cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,check=True)
        atomic_json(STUDY/'status.json',dict(status,state='postprocessing',postprocessing='running'))
        with (STUDY/'postprocess.log').open('x',encoding='utf-8') as log:
            subprocess.run([sys.executable,str(script),'--study',str(STUDY),'--report',str(report)],cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,check=True)
        receipt=json.loads((report/'comparison.json').read_text())
        if not receipt['passed']:raise RuntimeError('Comparison checks failed')
        stamp=datetime.now(ZoneInfo('Asia/Seoul')).isoformat()
        result=dict(state='complete',active_solvers=0,completed=status['completed'],
                    calculation_elapsed_s=status['elapsed_s'],postprocessing='complete',updated_KST=stamp,
                    report=(report/'comparison.json').relative_to(ROOT).as_posix(),accuracy_validated=False)
        atomic_json(STUDY/'status.json',result)
        project=json.loads((ROOT/'status.json').read_text())
        if project.get('current_application',{}).get('run')==STUDY.relative_to(ROOT).as_posix():
            project.update(state='heatsink_application_complete',active_solvers=0,updated_KST=stamp)
            project['current_application'].update(state='complete',report=result['report'])
            atomic_json(ROOT/'status.json',project)
        print(json.dumps(result,indent=2),flush=True)
    except BaseException as exc:
        atomic_json(STUDY/'postprocess_status.json',dict(state='failed',error=str(exc)))
        project=json.loads((ROOT/'status.json').read_text())
        if project.get('current_application',{}).get('run')==STUDY.relative_to(ROOT).as_posix():
            live=[]
            for f in STUDY.glob('*_process.json'):
                d=json.loads(f.read_text())
                if alive(d['pid'],d['create_time']):live.append(d['pid'])
            project.update(state='application_needs_attention',active_solvers=len(live))
            project['current_application'].update(state='needs_attention',error=str(exc))
            atomic_json(ROOT/'status.json',project)
        raise
    finally:atomic_json(path,dict(own,active=False))


if __name__=='__main__':main()
