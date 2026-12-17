"""Small actual-native checkpoint/restart and extended-core integration check."""
from pathlib import Path
import os,sys,json,subprocess,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
os.environ.update(OMP_NUM_THREADS='8',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
import numpy as np,psutil
from lica_thermal.gyroid_cut import GyroidCut


def main():
    psutil.Process().cpu_affinity(list(range(16,24)));psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    out=ROOT/'verification/gyroid_campaign_003';out.mkdir(exist_ok=False)
    old=np.load(ROOT/'runs/gyroid_deterministic_001/geometry.npz');g=GyroidCut(24).build()
    default_equal=all(np.array_equal(getattr(g,k),old[k]) for k in ('volume','node_field'))
    assert default_equal,'Default geometry changed'
    config=json.loads((ROOT/'private/local_environment.json').read_text());env=dict(os.environ,
        GYROID_COMPILER=config['compiler'],GYROID_LICA_SOURCE=config['lica_source'])
    paths=[out/'split',out/'uninterrupted'];times={}
    def start(path,resume=False):
        args=[sys.executable,'-u',str(ROOT/'tools/run_gyroid_surface.py'),'--n','12','--core-periods','4',
            '--mass-flow','0.000005','--method','steady_krylov','--steps','100','--output',str(path)]
        if resume:args.append('--resume')
        log=(out/(path.name+('_resume' if resume else '')+'.log')).open('w')
        p=subprocess.Popen(args,cwd=str(ROOT),env=env,stdout=log,stderr=subprocess.STDOUT);return p,log
    p,f=start(paths[0]);limit=time.time()+180
    while not (paths[0]/'case_config.json').exists() and p.poll() is None and time.time()<limit:time.sleep(.1)
    (paths[0]/'STOP_AFTER_STEP').touch();code=p.wait(timeout=180);f.close()
    assert code!=0 and (paths[0]/'hot_newton.npz').exists()
    assert json.loads((paths[0]/'status.json').read_text())['state']=='checkpoint_stopped'
    assert not json.loads((ROOT/'runs/active_run.json').read_text())['active']
    (paths[0]/'STOP_AFTER_STEP').unlink()
    # Frozen-source mismatch must fail BEFORE acquiring a live run owner.
    frozen=paths[0]/'frozen_sources.json';saved=frozen.read_text();bad=json.loads(saved);bad['tools/run_gyroid_surface.py']='deliberate-invalid-test'
    frozen.write_text(json.dumps(bad));p,f=start(paths[0],True);badcode=p.wait(timeout=30);f.close();frozen.write_text(saved)
    assert badcode!=0 and not json.loads((ROOT/'runs/active_run.json').read_text())['active']
    for path in paths:
        p,f=start(path,path==paths[0]);code=p.wait(timeout=600);f.close();assert code==0,(path,code)
    a=np.load(paths[0]/'temperature.npz')['temperature_K'];b=np.load(paths[1]/'temperature.npz')['temperature_K']
    assert np.array_equal(np.isfinite(a),np.isfinite(b))
    diff=float(np.max(abs(a[np.isfinite(a)]-b[np.isfinite(b)])));assert diff<.001,diff
    results=[json.loads((path/'result.json').read_text()) for path in paths];assert all(r['passed'] for r in results)
    receipt=dict(passed=True,default_geometry_bitwise_equal=default_equal,extended_core_periods=4,
        checkpoint_stop_and_resume=True,source_mismatch_rejected_without_live_owner=True,max_temperature_difference_K=diff,
        scope='Actual small native integration and restart check, not a mesh-accuracy validation',results=results)
    (out/'result.json').write_text(json.dumps(receipt,indent=2));print(json.dumps({k:v for k,v in receipt.items() if k!='results'}))


if __name__=='__main__':main()
