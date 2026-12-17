"""Inspect a saved-flow thermal assembly without changing or solving it."""
from pathlib import Path
import os,sys,json,argparse
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from lica_thermal.gyroid_cut import GyroidCut
from lica_thermal.gyroid_cut_cht import solve


def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);a=p.parse_args()
    g=GyroidCut.load(a.source/'geometry.npz',json.loads((a.source/'geometry_audit.json').read_text()))
    flows=[]
    for name in ('hot','cold'):
        with np.load(a.source/(name+'_checkpoint.npz')) as f:flows.append([f['volume_flux_'+str(i)].copy() for i in range(3)])
    def inspect(matrix,rhs,active):
        matrix.eliminate_zeros();bad=np.flatnonzero(matrix.diagonal()<=0);colcounts=np.bincount(matrix.indices,minlength=matrix.shape[1]);rows=[]
        for i in bad:
            index=int(active[i]);phase,ix,iy,iz=np.unravel_index(index,(3,*g.shape));v=float(g.volume.ravel()[index])
            rows.append(dict(global_index=index,phase=int(phase),cell=[int(ix),int(iy),int(iz)],volume_m3=v,
                phase_volume_fraction=v/g.volume[phase].sum(),row_nnz=int(matrix.indptr[i+1]-matrix.indptr[i]),
                col_nnz=int(colcounts[i]),diagonal=float(matrix[i,i]),rhs=float(rhs[i])))
        out=dict(matrix_shape=matrix.shape,nnz=matrix.nnz,bad_rows=rows,phase_volumes=g.volume.reshape(3,-1).sum(axis=1).tolist())
        (ROOT/'diagnosis.json').write_text(json.dumps(out,indent=2));print(json.dumps(out));raise SystemExit(0)
    solve(g,*flows,solver='ilu_lgmres',assembly_hook=inspect)


if __name__=='__main__':main()
