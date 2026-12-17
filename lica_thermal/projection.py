"""SI pressure-correction kernel with prescribed normal-velocity boundaries."""
from pathlib import Path
import ctypes as ct
import json,os
import numpy as np

ROOT=Path(__file__).resolve().parents[1]


class PressureProjection:
    def __init__(self):
        receipt=json.loads((ROOT/'build/projection_build.json').read_text())
        if os.name=='nt':self.runtime=os.add_dll_directory(receipt['runtime_dir'])
        self.lib=ct.CDLL(str(ROOT/'build'/('projection_core.dll' if os.name=='nt' else 'libprojection_core.so')))
        fp=np.ctypeslib.ndpointer(dtype=np.float64,ndim=1,flags='C_CONTIGUOUS')
        ip=np.ctypeslib.ndpointer(dtype=np.int32,ndim=1,flags='C_CONTIGUOUS')
        self.fn=self.lib.project_velocity
        self.fn.argtypes=[ct.c_int]*3+[fp]*3+[ip]*2+[fp]+[ct.c_double]*2+[fp]*4+[ct.c_double,ct.c_int]+[ct.POINTER(ct.c_double)]*5+[ct.POINTER(ct.c_int)]*2
        self.fn.restype=None
        self.masked_fn=getattr(self.lib,'project_masked_velocity',None)
        if self.masked_fn is not None:
            self.masked_fn.argtypes=self.fn.argtypes+[ip]
            self.masked_fn.restype=None

    def project(self,edges,velocities,dt,rho=1.,*,periodic=(0,0,0),bc_kind=(0,)*6,bc_value=(0.,)*6,tolerance=1e-11,maxiter=20000,fluid=None):
        """kind 0 fixes normal velocity (zero dp/dn); kind 1 fixes correction p.

        Pressure is in Pa and returned separately from any accumulated pressure
        field. All velocities are copied so rejection preserves caller data.
        Boundary plane ordering matches ScalarTransport.step.
        Optional fluid mask (1 fluid, 0 solid) excludes solid pressure cells and
        blocks all faces touching solids before the conservative projection.
        This enforces impermeability, not tangential no-slip momentum treatment.
        """
        if len(edges)!=3 or len(velocities)!=3:raise ValueError('Three axes and staggered velocities required')
        shape=tuple(len(e)-1 for e in edges)
        if min(shape)<1:raise ValueError('Empty pressure mesh')
        if len(periodic)!=3 or len(bc_kind)!=6 or len(bc_value)!=6:raise ValueError('Invalid boundary array lengths')
        flat=lambda a:np.ascontiguousarray(np.asarray(a,dtype=np.float64).ravel(order='F'))
        v=[];vshapes=[]
        for axis,field in enumerate(velocities):
            dims=list(shape);dims[axis]+=1;dims=tuple(dims)
            if np.shape(field)!=dims:raise ValueError('Staggered velocity shape mismatch')
            v.append(flat(field).copy());vshapes.append(dims)
        planes=[]
        for side,value in enumerate(bc_value):
            dims=tuple(s for axis,s in enumerate(shape) if axis!=side//2)
            field=np.asarray(value,dtype=np.float64)
            if field.ndim==0:field=np.full(dims,float(field))
            if field.shape!=dims:raise ValueError('Pressure boundary profile shape mismatch')
            planes.append(flat(field))
        pressure=np.empty(int(np.prod(shape)),dtype=np.float64)
        diagnostics=[ct.c_double() for _ in range(5)];iterations,info=ct.c_int(),ct.c_int()
        args=[*shape,*[flat(e) for e in edges],np.array(periodic,dtype=np.int32),np.array(bc_kind,dtype=np.int32),np.concatenate(planes),
            dt,rho,*v,pressure,tolerance,maxiter,*[ct.byref(d) for d in diagnostics],ct.byref(iterations),ct.byref(info)]
        if fluid is None:self.fn(*args)
        else:
            mask=np.asarray(fluid)
            if mask.shape!=shape or not np.isin(mask,[0,1]).all():raise ValueError('Fluid mask must have grid shape and only 0/1 values')
            if self.masked_fn is None:raise RuntimeError('Rebuild the projection library for masked support')
            self.masked_fn(*args,np.ascontiguousarray(mask.astype(np.int32).ravel(order='F')))
        if info.value:raise RuntimeError(f'Pressure projection rejected: code={info.value}, linear={diagnostics[0].value:g}')
        meta=dict(zip(('linear_residual','max_divergence_before_1_s','max_divergence_after_1_s','net_volume_flux_before_m3_s','net_volume_flux_after_m3_s'),[d.value for d in diagnostics]))
        meta['iterations']=iterations.value
        if fluid is not None:
            meta.update(fluid_cells=int(np.count_nonzero(fluid)),solid_cells=int(pressure.size-np.count_nonzero(fluid)),
                        geometry_scope='Whole-cell mask; normal impermeability, not tangential no-slip or momentum solve')
        return [f.reshape(dims,order='F') for f,dims in zip(v,vshapes)],pressure.reshape(shape,order='F'),meta
