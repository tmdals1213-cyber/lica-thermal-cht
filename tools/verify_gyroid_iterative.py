"""Compare new iterative thermal solution against archived direct results."""
from pathlib import Path
import os,sys,json,time,threading
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,psutil
from lica_thermal.gyroid_cut import GyroidCut
from lica_thermal.gyroid_cut_cht import solve


def main():
    proc=psutil.Process();proc.cpu_affinity(list(range(16,24)));proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    source=ROOT/'runs/gyroid_deterministic_001';g=GyroidCut(24).build();flows=[]
    for phase in ('hot','cold'):
        with np.load(source/(phase+'_checkpoint.npz')) as f:flows.append([f['volume_flux_'+str(d)].copy() for d in range(3)])
    peak=[proc.memory_info().rss];stop=threading.Event()
    def sample():
        while not stop.wait(.05):peak[0]=max(peak[0],proc.memory_info().rss)
    worker=threading.Thread(target=sample,daemon=True);worker.start();start=time.monotonic()
    def notify(r):print(json.dumps(r),flush=True)
    try:T,result=solve(g,*flows,solver='ilu_lgmres',callback=notify)
    finally:stop.set();worker.join()
    with np.load(source/'temperature.npz') as f:old=f['temperature_K']
    ref=json.loads((source/'result.json').read_text());diff=float(np.nanmax(abs(T-old)))
    qerr=abs(result['heat_transfer_W']/ref['heat_transfer_W']-1)
    assert diff<1e-4 and qerr<1e-7,(diff,qerr)
    receipt=dict(passed=True,max_temperature_difference_K=diff,relative_heat_difference=qerr,peak_rss_GiB=peak[0]/2**30,
        elapsed_s=time.monotonic()-start,result=result)
    (ROOT/'verification/gyroid_iterative_001.json').write_text(json.dumps(receipt,indent=2));print(json.dumps({k:v for k,v in receipt.items() if k!='result'}))


if __name__=='__main__':main()
