"""Inspect actual M4 redundant constraints without changing saved physics."""
from pathlib import Path
import os,sys,json,time
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,psutil
from scipy.sparse.linalg import splu
from lica_thermal.gyroid_cut import GyroidCut
from lica_thermal.gyroid_ibm import StreamGeometry,SurfaceProjection


def main():
    p=psutil.Process();p.cpu_affinity([23]);p.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    base=ROOT/'verification/gyroid_microstructure_001/M4';g=GyroidCut.load(base/'geometry.npz',json.loads((base/'geometry_audit.json').read_text()))
    op=SurfaceProjection(StreamGeometry(g,1),995.7,.09/3600);print(json.dumps(op.audit),flush=True)
    A=op.A.tocsr();A.sort_indices();groups={};duplicate=[];matches=[]
    volume=g.volume[1].ravel(order='F')[op.pressure_active]
    order=np.argsort(-np.r_[volume,np.inf],kind='stable')
    for row in order:
        lo,hi=A.indptr[row:row+2];indices=A.indices[lo:hi];values=A.data[lo:hi]
        if len(indices)>48:continue
        sign=np.sign(values[0]);key=tuple(indices.tolist());canonical=values*sign
        for other,other_values,other_sign in groups.get(key,[]):
            defect=np.max(abs(canonical-other_values))
            if defect<=1e-13:
                assert abs(op.scale[row]*op.target[row]*sign-op.scale[other]*op.target[other]*other_sign)<1e-20
                duplicate.append(row);matches.append(dict(row=int(row),other=int(other),cols=len(indices),defect=float(defect),volume_fraction=float(volume[row]/g.volume[1].sum())))
                break
        else:groups.setdefault(key,[]).append((row,canonical.copy(),sign))
    print(json.dumps(dict(duplicates=matches)),flush=True)
    keep=np.ones(A.shape[0],dtype=bool);keep[duplicate]=False;start=time.monotonic()
    try:
        op.factor=splu((A[keep]@A[keep].T).tocsc());factor=dict(passed=True,nnz=op.factor.L.nnz+op.factor.U.nnz,seconds=time.monotonic()-start)
        cell_ids=np.flatnonzero(op.pressure_active);op.pressure_active[cell_ids[duplicate]]=False;op.pressure_defined=op.pressure_active.reshape(g.shape,order='F')
        op.A=A[keep];op.B=op.B[keep];op.scale=op.scale[keep];op.target=op.target[keep]
        rng=np.random.default_rng(325);_,_,_,audit=op.project([rng.normal(0,.001,a.shape) for a in op.g.areas],.0005)
        factor.update(audit)
    except Exception as e:factor=dict(passed=False,error=type(e).__name__+': '+str(e),seconds=time.monotonic()-start)
    report=dict(matches=matches,factor=factor);(ROOT/'verification/gyroid_pressure_rank_001.json').write_text(json.dumps(report,indent=2));print(json.dumps(factor),flush=True)


if __name__=='__main__':main()
