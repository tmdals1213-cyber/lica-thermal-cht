"""Bound one already-launched local diagnostic by verified process identity."""
from pathlib import Path
import json,time,psutil
ROOT=Path(__file__).resolve().parents[1]


def main():
    owner=json.loads((ROOT/'private/pressure_duct48_owner.json').read_text())
    targets=[]
    for entry in owner['processes']:
        try:p=psutil.Process(entry['pid'])
        except psutil.NoSuchProcess:continue
        if abs(p.create_time()-entry['create_time'])>.001:continue
        if not any('verify_gyroid_pressure_duct.py' in x for x in p.cmdline()):raise RuntimeError('Diagnostic identity mismatch')
        targets.append(p)
    start=min((p.create_time() for p in targets),default=time.time());peak=0;reason=None
    status=ROOT/'verification/gyroid_pressure_duct_002/guard_status.json'
    while targets:
        live=[]
        for p in targets:
            try:
                if p.is_running():live.append(p)
            except psutil.Error:pass
        targets=live
        rss=sum(p.memory_info().rss for p in targets);peak=max(peak,rss)
        if time.time()-start>7200:reason='two_hour_diagnostic_limit'
        elif rss>48*2**30:reason='diagnostic_rss_limit'
        elif psutil.virtual_memory().available<24*2**30:reason='local_memory_reserve'
        if targets and reason:
            for p in reversed(targets):
                try:p.terminate()
                except psutil.Error:pass
            psutil.wait_procs(targets,timeout=10);targets=[]
        data=dict(active=bool(targets),reason=reason,elapsed_s=time.time()-start,peak_rss_GiB=peak/2**30,
            result_exists=(ROOT/owner['result']).exists(),scope='Identity-checked local pressure diagnostic only; max2h,48GiB RSS,24GiB available reserve')
        temp=status.with_suffix('.tmp');temp.write_text(json.dumps(data,indent=2));temp.replace(status)
        if targets:time.sleep(5)


if __name__=='__main__':main()
