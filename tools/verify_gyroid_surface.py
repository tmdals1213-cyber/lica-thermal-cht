"""Independent geometry, constraint, threading and CHT implementation checks."""
from pathlib import Path
import argparse,os,sys,json
os.environ.update(OMP_NUM_THREADS='8',OMP_STACKSIZE='32M',OPENBLAS_NUM_THREADS='1')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,psutil
from scipy.spatial import ConvexHull
from lica_thermal.gyroid_cut import GyroidCut,positive_simplex
from lica_thermal.gyroid_ibm import StreamGeometry,SurfaceProjection
from lica_thermal.gyroid_native import NativeGyroid
from lica_thermal.gyroid_cut_cht import solve
from lica_thermal.runner import atomic_json


def main():
    p=argparse.ArgumentParser();p.add_argument('--build',type=Path,required=True);p.add_argument('--case',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    process=psutil.Process();process.cpu_affinity(list(range(16,24)));process.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    rng=np.random.default_rng(5291);points=np.broadcast_to(np.array([[0.,0,0],[1,0,0],[0,1,0],[0,0,1]]),(100,4,3)).copy()
    values=rng.normal(size=(100,4));measure,_,_=positive_simplex(points,values)
    reference=[]
    for v in values:
        poly=list(points[0][v>0])
        for i in range(4):
            for j in range(i+1,4):
                if v[i]*v[j]<0:poly.append(points[0,i]+v[i]/(v[i]-v[j])*(points[0,j]-points[0,i]))
        reference.append(ConvexHull(poly).volume if len(poly)>=4 else 0.)
    error=float(np.max(abs(measure-reference)))
    if error>1e-13:raise RuntimeError('Tetrahedral clip differs from independent convex hull')
    checks={'tetrahedral_volume_convex_hull_error':error};audits=[]
    for n in (12,24):
        g=GyroidCut(n).build();patch=g.patches;nc=np.prod(g.shape);closure=[];surface=[]
        for phase in (1,2):
            keep=patch['phase']==phase;surface.append(float(np.max(abs(g.field(patch['point'][keep],phase)))))
            for axis in range(3):
                normal=np.bincount(patch['fluid'][keep],weights=patch['area'][keep]*patch['normal'][keep,axis],minlength=nc)
                closure.append(float(np.max(abs(np.diff(g.faces[axis][phase],axis=axis).ravel()-normal))/g.h**2))
        if max(closure)>1e-10 or max(surface)>1e-12:raise RuntimeError('Geometric divergence theorem or shared surface failed')
        audits.append(dict(n=n,max_relative_face_normal_closure=max(closure),max_implicit_surface_error_m=max(surface),**g.audit))
    g=GyroidCut(12).build();s=StreamGeometry(g,1);op=SurfaceProjection(s,995.7,.0005)
    zero=[np.zeros_like(v) for v in s.areas];base,flux,_,mass=op.project(zero,.0005)
    repeated,_,_,_=op.project(base,.0005)
    idempotence=float(np.max(abs(op.pack(base)-op.pack(repeated))))
    candidate=op.unpack(op.pack(base)+rng.normal(0,.001,op.ndof));projected,_,_,_=op.project(candidate,.0005)
    contraction=float(np.linalg.norm(op.pack(projected)-op.pack(base))/np.linalg.norm(op.pack(candidate)-op.pack(base)))
    if idempotence>1e-10 or contraction>1+1e-10:raise RuntimeError('Joint projection is not idempotent/nonexpansive')
    checks.update(projector_idempotence_m_s=idempotence,full_face_kinetic_metric_contraction=contraction,**mass)
    metadata=json.loads((a.build/'provenance.json').read_text())
    if not metadata.get('thread_local_scratch'):raise ValueError('Require the corrected thread-local native build')
    native=NativeGyroid(a.build,a.case,.0007972/995.7);outputs=[]
    try:
        for repeat in range(4):
            native.call('reset');outputs.append(native.call('stage',.0005,1,base)[0])
    finally:native.call('close')
    repeat_error=max(np.max(abs(x-y)) for q in outputs[1:] for x,y in zip(outputs[0],q))
    if repeat_error!=0:raise RuntimeError('Identical eight-thread native input is not reproducible')
    checks['eight_thread_native_repeat_max_error']=float(repeat_error)
    # Use two actual mass-conserving initial fields, not a prescribed analytic h.
    cs=StreamGeometry(g,2);cp=SurfaceProjection(cs,995.7,.0005);_,cold,_,_=cp.project([np.zeros_like(q) for q in cs.areas],.0005)
    temperature,heat=solve(g,flux,cold)
    shifted,_=solve(g,flux,cold,332.65,291.95)
    shift_error=float(np.nanmax(abs(shifted-temperature-10)))
    if shift_error>1e-8:raise RuntimeError('Thermal boundary temperature shift is inconsistent')
    checks.update(thermal_temperature_shift_error_K=shift_error,relative_heat_balance=heat['relative_heat_balance'],relative_interface_balance=heat['relative_interface_balance'])
    atomic_json(a.output,dict(passed=True,checks=checks,geometry=audits,scope='Implementation/conservation/threading checks; not a mesh-independent flow/heat validation'))
    print(json.dumps(checks,indent=2))


if __name__=='__main__':main()
