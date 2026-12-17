"""POSIX watchdog integration: finite completion, prerequisite, expiry, memory stop."""
from pathlib import Path
import argparse,json,time,sys,subprocess,shutil
import psutil


def main():
    p=argparse.ArgumentParser();p.add_argument('--guard',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    a.output.mkdir(exist_ok=False);checks={};sentinel=subprocess.Popen([sys.executable,'-c','import time;time.sleep(120)'])
    try:
        for name,expected in [('complete','complete'),('failed','failed'),('blocked','blocked_by_predecessor'),('expired','campaign_window_expired'),('memory','memory_limit')]:
            root=a.output/name;(root/'tools').mkdir(parents=True);shutil.copy2(a.guard,root/'tools/guard_gyroid_job.py')
            cfg=dict(n=12,core_periods=2,mass_flow_kg_h=.09,deadline_epoch=time.time()+120,walltime_s=600,rss_limit_GiB=1)
            if name=='blocked':cfg['predecessor']=str(a.output/'missing')
            if name=='expired':cfg['deadline_epoch']=time.time()-1
            if name=='memory':cfg['rss_limit_GiB']=1e-9
            (root/'campaign_case.json').write_text(json.dumps(cfg))
            fake="from pathlib import Path\nimport json,sys,time,subprocess\np=Path('runs/result');p.mkdir(parents=True,exist_ok=True)\n"
            if name=='complete':fake+="(p/'result.json').write_text(json.dumps({'passed':True}))\n"
            elif name=='memory':fake+="child=subprocess.Popen([sys.executable,'-c','import time;time.sleep(120)']);Path('child_pid').write_text(str(child.pid));time.sleep(120)\n"
            else:fake+='sys.exit(2)\n'
            (root/'tools/run_gyroid_surface.py').write_text(fake)
            r=subprocess.run([sys.executable,str(root/'tools/guard_gyroid_job.py')],timeout=30,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
            receipt=json.loads((root/'terminal.json').read_text());assert receipt['state']==expected,(name,receipt)
            assert sentinel.poll() is None,'Unrelated process affected'
            if name=='memory':
                child=int((root/'child_pid').read_text())
                try:assert psutil.Process(child).status()==psutil.STATUS_ZOMBIE
                except psutil.NoSuchProcess:pass
            checks[name]=dict(state=receipt['state'],returncode=r.returncode,accepted=receipt['accepted'])
        result=dict(passed=True,checks=checks,unrelated_process_preserved=True,scope='Resource supervisor integration with lightweight stand-in child; not a physics test')
        (a.output/'result.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
    finally:sentinel.terminate();sentinel.wait(timeout=10)


if __name__=='__main__':main()
