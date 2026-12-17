"""ctypes adapter for the isolated original-LICA physical momentum predictor."""
from pathlib import Path
import ctypes as C,json,os
import numpy as np


def face_density(rho,reservoir_density):
    """Match the native uniform-grid face interpolation (x inlet, periodic z)."""
    rho=np.asarray(rho);out=[]
    for axis in range(3):
        shape=list(rho.shape);shape[axis]+=1;f=np.empty(shape);inner=[slice(None)]*3;inner[axis]=slice(1,-1)
        lo=[slice(None)]*3;hi=lo.copy();lo[axis]=slice(None,-1);hi[axis]=slice(1,None)
        f[tuple(inner)]=.5*(rho[tuple(lo)]+rho[tuple(hi)])
        low=[slice(None)]*3;high=low.copy();low[axis]=0;high[axis]=-1
        if axis==2:f[tuple(low)]=f[tuple(high)]=.5*(rho[tuple(low)]+rho[tuple(high)])
        else:f[tuple(low)]=rho[tuple(low)];f[tuple(high)]=rho[tuple(high)]
        if axis==0:f[tuple(low)]=reservoir_density
        out.append(f)
    return out


class PhysicalMomentum:
    def __init__(self,build,case_dir,model,nu,rho,inlet_u):
        self.build=Path(build).resolve();self.case=Path(case_dir).resolve();self.shape=model.shape;self.nu=nu;self.rho=rho
        meta=json.loads((self.build/'provenance.json').read_text())
        if list(self.shape)!=meta['grid_cells']:raise ValueError('Native momentum grid mismatch')
        for e in model.edges:
            if not np.allclose(np.diff(e),np.diff(e)[0],rtol=1e-12,atol=0):raise ValueError('Conservative dual-cell implementation currently requires uniform spacing')
        self.case.mkdir(parents=True,exist_ok=True)
        with (self.case/'grid.dat').open('w') as f:
            f.write(' '.join(str(n+1) for n in self.shape)+'\n');f.write(' '.join(str((e[-1]-e[0])/.02) for e in model.edges)+'\n')
            for e in model.edges:f.write(' '.join(f'{x/.02:.17g}' for x in e)+'\n')
        np.savetxt(self.case/'density.dat',np.full(model.n,rho));np.savetxt(self.case/'inlet.dat',inlet_u)
        with (self.case/'native_geometry.dat').open('w') as f:
            f.write(' '.join(str(n) for n in self.shape)+'\n')
            np.savetxt(f,np.c_[model.fluid.astype(int),np.full(model.n,min(np.diff(e).min() for e in model.edges)/2)],fmt=['%d','%.17g'])
        cfg=json.loads((Path(__file__).resolve().parents[1]/'private/local_environment.json').read_text())
        self.runtime=os.add_dll_directory(str(Path(cfg['compiler']).parent)) if os.name=='nt' else None
        self.dll=C.CDLL(str(self.build/'physical_momentum.dll'));p=C.POINTER(C.c_double)
        self.dll.native_physical_initialize.argtypes=[C.c_double,C.c_double];self.dll.native_physical_initialize.restype=None
        self.dll.native_physical_predict.argtypes=[C.c_double]+[p]*7;self.dll.native_physical_predict.restype=None
        cwd=Path.cwd()
        try:os.chdir(self.case);self.dll.native_physical_initialize(nu,rho)
        finally:os.chdir(cwd)

    def predict(self,dt,rho,faces):
        rho=np.asfortranarray(rho,dtype=np.float64)
        if rho.shape!=self.shape or not np.isfinite(rho).all() or np.any(rho<=0):raise ValueError('Invalid physical density')
        values=[]
        for axis,f in enumerate(faces):
            expected=list(self.shape);expected[axis]+=1
            f=np.asfortranarray(f,dtype=np.float64)
            if f.shape!=tuple(expected) or not np.isfinite(f).all():raise ValueError('Invalid native physical face velocity')
            values.append(f)
        out=[np.zeros_like(f,order='F') for f in values];ptr=lambda a:a.ctypes.data_as(C.POINTER(C.c_double))
        self.dll.native_physical_predict(dt,ptr(rho),*[ptr(f) for f in values+out])
        if not all(np.isfinite(f).all() for f in out):raise RuntimeError('Nonfinite native momentum')
        return out
