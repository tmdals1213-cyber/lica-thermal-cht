"""Fit four bounded geometry candidates to baseline fluid/material volumes."""
from pathlib import Path
import os,sys,json
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,psutil
from scipy.optimize import brentq
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from lica_thermal.gyroid_cut import GyroidCut


def audit_geometry(g):
    count=int(np.prod(g.shape));ids=np.arange(count).reshape(g.shape);components=[];closure=[]
    for phase in (1,2):
        rows=[];cols=[]
        for axis in range(3):
            lo=[slice(None)]*3;hi=lo.copy();face=lo.copy();lo[axis]=slice(None,-1);hi[axis]=slice(1,None);face[axis]=slice(1,-1)
            good=g.faces[axis][phase][tuple(face)]>0;rows.append(ids[tuple(lo)][good]);cols.append(ids[tuple(hi)][good])
            patch=g.patches;mask=patch['phase']==phase
            normal=np.bincount(patch['fluid'][mask],weights=patch['area'][mask]*patch['normal'][mask,axis],minlength=count)
            closure.append(float(np.max(abs(np.diff(g.faces[axis][phase],axis=axis).ravel()-normal))/g.h**2))
        active=g.volume[phase].ravel()>0;r=np.concatenate(rows);c=np.concatenate(cols)
        graph=coo_matrix((np.ones(len(r)),(r,c)),shape=(count,count)).tocsr()[active][:,active]
        components.append(int(connected_components(graph,directed=False,return_labels=False)))
    if components!=[1,1] or max(closure)>1e-10:raise ValueError('Passage connectivity or surface closure failed')
    if g.audit['separator_lower_bound_cells']<2:raise ValueError('Separator underresolved at screening grid')
    return dict(connected_passages=components,max_face_normal_closure=max(closure),**g.audit)


def main():
    p=psutil.Process();p.cpu_affinity(list(range(16,24)));p.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    baseline=GyroidCut(24).build();target=baseline.volume[1:].sum();records=[]
    with np.load(ROOT/'runs/gyroid_deterministic_001/geometry.npz') as old:
        assert np.array_equal(baseline.volume,old['volume']) and all(np.array_equal(baseline.faces[d],old['area_'+str(d)]) for d in range(3))
    for name,harmonic,ratio in [('G1',.15,1.),('G2',-.15,1.),('G3',0.,1.5),('G4',.1,1.5)]:
        def error(w):return (GyroidCut(24,2,harmonic,w,ratio).build().volume[1:].sum()/target-1)
        width=brentq(error,-.35,.35,xtol=1e-8);g=GyroidCut(24,2,harmonic,width,ratio).build();audit=audit_geometry(g)
        volume_error=float(g.volume[1:].sum()/target-1);port_error=max(float(np.max(abs(g.faces[0][1:][...,i,:,:]-baseline.faces[0][1:][...,i,:,:]))) for i in (0,-1))
        assert abs(volume_error)<1e-7 and port_error<1e-18
        record=dict(id=name,name='형상 탐색 '+name,n=24,core_periods=2,mass_flow_kg_h=.09,harmonic=harmonic,width_mod=width,axial_ratio=ratio,
            relative_fluid_volume_error=volume_error,max_port_area_error_m2=port_error,geometry=audit)
        records.append(record);print(json.dumps(dict(id=name,width_mod=width,separator_cells=audit['separator_lower_bound_cells'],area=audit['interface_area_m2'])),flush=True)
    out=ROOT/'verification/gyroid_designs_001.json';out.write_text(json.dumps(dict(passed=True,baseline=audit_geometry(baseline),candidates=records),indent=2))


if __name__=='__main__':main()
