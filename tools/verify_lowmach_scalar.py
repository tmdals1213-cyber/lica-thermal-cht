"""Small density-scalar API invariants, separate from physical transient CFD."""
from pathlib import Path
import ctypes as ct,json,os,sys
os.environ.update(OMP_NUM_THREADS='2',OMP_DYNAMIC='FALSE',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import psutil
from lica_thermal.transport import ScalarTransport
from lica_thermal.cht import load,sha
from lica_thermal.runner import atomic_json


def main():
    p=psutil.Process();p.cpu_affinity(p.cpu_affinity()[:2])
    if os.name=='nt':p.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    if load(ROOT/'build/transport_build.json')['source_sha256']!=sha(ROOT/'src/scalar_transport.f90'):raise RuntimeError('Rebuild transport DLL first')
    solver=ScalarTransport();fn=solver.lib.fv_density_scalar_step
    fp=np.ctypeslib.ndpointer(dtype=np.float64,ndim=1,flags='C_CONTIGUOUS');ip=np.ctypeslib.ndpointer(dtype=np.int32,ndim=1,flags='C_CONTIGUOUS')
    fn.argtypes=solver.lib.fv_scalar_step_profiles.argtypes+[ip,fp,fp,fp,fp];fn.restype=None
    shape=(4,3,2);n=np.prod(shape);edges=[np.linspace(0,1,s+1) for s in shape];nb=2*(shape[0]*shape[1]+shape[0]*shape[2]+shape[1]*shape[2])
    def flat(v):return np.ascontiguousarray(np.asarray(v,dtype=float).ravel(order='F'))
    def arr(v):return flat(np.broadcast_to(v,shape))
    def velocity(x=.2,y=0.,z=0.):
        result=[]
        for axis,value in enumerate([x,y,z]):
            dims=list(shape);dims[axis]+=1;result.append(np.full(dims,value))
        return result
    def call(rho,old,mass,field,*,periodic=(0,1,1),value=.7,diff=.01,source=0.,loss=0.,dt=.01):
        output=arr(field);dlimit,defect,residual=ct.c_double(),ct.c_double(),ct.c_double();iterations,info=ct.c_int(),ct.c_int()
        bvals=np.full(nb,value);bdiff=np.zeros(nb);kind=np.array([1,0,0,0,0,0],np.int32)
        fn(*shape,*edges,np.array(periodic,np.int32),kind,bvals,bdiff,*[flat(v) for v in mass],arr(diff),arr(source),arr(loss),
            dt,output,1e-12,10000,ct.byref(dlimit),ct.byref(defect),ct.byref(residual),ct.byref(iterations),ct.byref(info),
            np.ones(n,np.int32),np.zeros(6*n),arr(diff),arr(rho),arr(old))
        return output.reshape(shape,order='F'),info.value,defect.value
    tests=[]
    x=.5*(edges[0][:-1]+edges[0][1:]);rho=np.broadcast_to(1+.2*x[:,None,None],shape)
    out,info,defect=call(rho,rho,velocity(),.7)
    error=float(abs(out-.7).max());tests.append(dict(test='uniform_scalar_with_spatial_density_and_conserved_mass',passed=bool(info==0 and error<1e-11),max_error=error,mass_defect=defect))
    dt=.01;rate=.1;mass=velocity();mass[0]=np.broadcast_to((.2+rate*edges[0])[:,None,None],mass[0].shape).copy()
    out,info,defect=call(1-dt*rate,1.,mass,.7,dt=dt)
    error=float(abs(out-.7).max());tests.append(dict(test='density_storage_and_mass_flux_preserve_uniform_scalar',passed=bool(info==0 and error<1e-11),max_error=error,mass_defect=defect))
    _,info,_=call(1-dt*rate,1.,velocity(),.7,dt=dt)
    tests.append(dict(test='inconsistent_density_storage_and_mass_flux_rejected',passed=info==-8,rejection_code=info))
    xyz=np.meshgrid(*[.5*(e[:-1]+e[1:]) for e in edges],indexing='ij');field=1+.1*np.sin(2*np.pi*xyz[0]);v=velocity(.2,.1,0)
    ordinary,_=solver.step(edges,field,v,.005,.03,.02,dt,periodic=(1,1,1),tolerance=1e-12)
    scaled,info,_=call(1.7,1.7,[1.7*a for a in v],field,periodic=(1,1,1),diff=1.7*.005,source=1.7*.03,loss=.02,dt=dt)
    error=float(abs(scaled-ordinary).max());tests.append(dict(test='constant_density_reduces_to_original_scalar',passed=bool(info==0 and error<1e-11),max_error=error))
    report=dict(passed=all(a['passed'] for a in tests),tests=tests,source_sha256=sha(ROOT/'src/scalar_transport.f90'),scope='Density-weighted scalar API only; storage test does not implement a physical-time low-Mach momentum/energy driver')
    atomic_json(ROOT/'verification/lowmach_scalar.json',report);print(json.dumps(report,indent=2))
    if not report['passed']:raise SystemExit(1)


if __name__=='__main__':main()
