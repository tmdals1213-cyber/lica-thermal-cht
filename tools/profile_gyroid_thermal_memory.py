"""Bounded n24 thermal-only diagnostic on saved converged fluxes; no flow rerun."""
from pathlib import Path
import os,sys,json,time,threading
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,psutil,scipy
from scipy.sparse.linalg import splu
from lica_thermal.gyroid_cut import GyroidCut
from lica_thermal import gyroid_cut_cht as thermal


def main():
    proc=psutil.Process();proc.cpu_affinity(list(range(16,24)));proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    run=ROOT/'runs/gyroid_deterministic_001';g=GyroidCut(24).build();flows=[]
    for phase in ('hot','cold'):
        with np.load(run/(phase+'_checkpoint.npz')) as f:flows.append([f['volume_flux_'+str(d)].copy() for d in range(3)])
    info={};peak=[proc.memory_info().rss];done=threading.Event()
    def sample():
        while not done.wait(.02):peak[0]=max(peak[0],proc.memory_info().rss)
    worker=threading.Thread(target=sample,daemon=True);worker.start()
    def measured(A,b):
        assert A.shape[0]<100000,'Bounded diagnostic only'
        info.update(unknowns=A.shape[0],matrix_nnz=A.nnz,matrix_storage_bytes=A.data.nbytes+A.indices.nbytes+A.indptr.nbytes,
            rss_before_factorization=proc.memory_info().rss)
        start=time.monotonic();lu=splu(A.tocsc(),permc_spec='COLAMD');info.update(factorization_seconds=time.monotonic()-start,
            factor_nnz_including_allocated_zeros=lu.nnz,rss_with_factor=proc.memory_info().rss)
        answer=lu.solve(b);info['fill_ratio']=lu.nnz/A.nnz;return answer
    original=thermal.spsolve;thermal.spsolve=measured
    try:T,result=thermal.solve(g,*flows)
    finally:thermal.spsolve=original;done.set();worker.join()
    with np.load(run/'temperature.npz') as f:old=f['temperature_K']
    assert np.array_equal(np.isfinite(T),np.isfinite(old))
    info.update(peak_sampled_rss_bytes=peak[0],scipy=scipy.__version__,temperature_difference_K=float(np.nanmax(abs(T-old))),
        heat_W=result['heat_transfer_W'],scope='Local n24 saved-flow thermal diagnostic, explicit SuperLU COLAMD. Not a measurement of the larger remote factor sizes.')
    assert info['temperature_difference_K']<.001
    out=ROOT/'verification/gyroid_lu_memory_001.json';out.write_text(json.dumps(info,indent=2));print(json.dumps(info))


if __name__=='__main__':main()
