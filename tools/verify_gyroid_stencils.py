"""Regression for cross-platform neighbour ties and refined mass constraints."""
from pathlib import Path
import os,sys,json
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,psutil
import lica_thermal.gyroid_ibm as ibm
from lica_thermal.gyroid_cut import GyroidCut


def main():
    p=psutil.Process();p.cpu_affinity(list(range(16,24)));p.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    original=ibm.cKDTree
    class ReversedTree:
        def __init__(self,*args,**kwargs):self.tree=original(*args,**kwargs)
        def query(self,*args,**kwargs):return self.tree.query(*args,**kwargs)
        def query_ball_point(self,*args,**kwargs):
            return [list(reversed(v)) for v in self.tree.query_ball_point(*args,**kwargs)]
    g=GyroidCut(12).build();stream=ibm.StreamGeometry(g,1);a=ibm.SurfaceProjection(stream,995.7,.000025)
    try:
        ibm.cKDTree=ReversedTree;b=ibm.SurfaceProjection(stream,995.7,.000025)
    finally:ibm.cKDTree=original
    if a.audit['ghost_topology_sha256']!=b.audit['ghost_topology_sha256'] or (a.E!=b.E).nnz:
        raise RuntimeError('Reversing KD candidates changes the ghost operator')
    records=[]
    for n in (24,36):
        g=GyroidCut(n).build();s=ibm.StreamGeometry(g,1);op=ibm.SurfaceProjection(s,995.7,.000025)
        first,_,_,audit=op.project([np.zeros_like(q) for q in s.areas],.0005)
        second,_,_,_=op.project(first,.0005)
        error=float(np.max(abs(op.pack(first)-op.pack(second)))/op.inlet_speed)
        if error>1e-7:raise RuntimeError('Refined projection is not idempotent')
        records.append(dict(n=n,relative_idempotence=error,**audit))
    result=dict(passed=True,reversed_candidate_order_same_operator=True,projection=records)
    (ROOT/'verification/gyroid_deterministic_stencils_001.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))


if __name__=='__main__':main()
