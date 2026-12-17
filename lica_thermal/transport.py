"""Native conservative 3-D scalar transport; does not imply a coupled RANS solve."""
from pathlib import Path
import ctypes as ct
import json,os
import numpy as np

ROOT=Path(__file__).resolve().parents[1]


class ScalarTransport:
    def __init__(self):
        receipt=json.loads((ROOT/'build/transport_build.json').read_text())
        if os.name=='nt':self.runtime=os.add_dll_directory(receipt['runtime_dir'])
        self.lib=ct.CDLL(str(ROOT/'build'/('transport_core.dll' if os.name=='nt' else 'libtransport_core.so')))
        fp=np.ctypeslib.ndpointer(dtype=np.float64,ndim=1,flags='C_CONTIGUOUS')
        ip=np.ctypeslib.ndpointer(dtype=np.int32,ndim=1,flags='C_CONTIGUOUS')
        for name in ('fv_scalar_step','fv_scalar_step_profiles'):
            function=getattr(self.lib,name)
            function.argtypes=[ct.c_int]*3+[fp]*3+[ip]*2+[fp]*8+[ct.c_double,fp,ct.c_double,ct.c_int]+[ct.POINTER(ct.c_double)]*3+[ct.POINTER(ct.c_int)]*2
            function.restype=None

    def step(self,edges,field,velocities,diffusivity,source,loss,dt,*,periodic=(0,0,0),bc_kind=(0,)*6,
             bc_value=(0.,)*6,bc_diff=(0.,)*6,tolerance=1e-10,maxiter=10000):
        """Boundary sides may be scalars or 2-D arrays in their tangential axes.

        Order: xmin/xmax (ny,nz), ymin/ymax (nx,nz), zmin/zmax (nx,ny).
        Values are boundary-face values, including inflow/backflow values, not
        adjacent-cell values. bc_diff=0 leaves a pure advective opening.
        """
        shape=tuple(len(a)-1 for a in edges);n=int(np.prod(shape))
        if len(shape)!=3 or min(shape)<1:raise ValueError('Three nonempty rectilinear axes required')
        def flat(a):return np.ascontiguousarray(np.asarray(a,dtype=np.float64).ravel(order='F'))
        def cells(a):
            a=np.asarray(a,dtype=np.float64)
            if a.size==1:return np.full(n,float(a.ravel()[0]))
            if a.shape!=shape and a.shape!=(n,):raise ValueError('Scalar field shape mismatch')
            return flat(a)
        for axis,v in enumerate(velocities):
            expected=list(shape);expected[axis]+=1
            if np.shape(v)!=tuple(expected):raise ValueError('Staggered velocity shape mismatch')
        if len(velocities)!=3:raise ValueError('Three velocity arrays required')
        if any(len(a)!=b for a,b in ((periodic,3),(bc_kind,6),(bc_value,6),(bc_diff,6))):raise ValueError('Boundary array shape mismatch')
        profiled=any(np.ndim(v)>0 for sides in (bc_value,bc_diff) for v in sides)
        def boundary(values):
            planes=[]
            for side,value in enumerate(values):
                plane_shape=tuple(s for axis,s in enumerate(shape) if axis!=side//2)
                plane=np.asarray(value,dtype=np.float64)
                if plane.ndim==0:plane=np.full(plane_shape,float(plane))
                if plane.shape!=plane_shape:raise ValueError(f'Boundary side {side} requires shape {plane_shape} or a scalar')
                planes.append(flat(plane))
            return np.concatenate(planes)
        values=boundary(bc_value) if profiled else flat(bc_value)
        diffs=boundary(bc_diff) if profiled else flat(bc_diff)
        function=self.lib.fv_scalar_step_profiles if profiled else self.lib.fv_scalar_step
        output=cells(field).copy();limit,flux,linear=ct.c_double(),ct.c_double(),ct.c_double();iterations,info=ct.c_int(),ct.c_int()
        function(*shape,*[flat(a) for a in edges],np.array(periodic,dtype=np.int32),np.array(bc_kind,dtype=np.int32),
            values,diffs,*[flat(a) for a in velocities],cells(diffusivity),cells(source),cells(loss),
            float(dt),output,float(tolerance),maxiter,ct.byref(limit),ct.byref(flux),ct.byref(linear),ct.byref(iterations),ct.byref(info))
        if info.value:raise RuntimeError(f'Scalar transport rejected: code={info.value}, flux={flux.value:g}, CFL_limit={limit.value:g}, linear={linear.value:g}')
        return output.reshape(shape,order='F'),{'dt_limit_s':limit.value,'flux_defect':flux.value,'linear_residual':linear.value,'iterations':iterations.value}
