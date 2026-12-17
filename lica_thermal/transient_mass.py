"""Native physical-time mass continuity, separate from steady projection ABI."""
from pathlib import Path
import ctypes as ct,json,os
import numpy as np


class TransientMassProjection:
    def __init__(self,build):
        self.build=Path(build);receipt=json.loads((self.build/'provenance.json').read_text(encoding='utf-8'))
        if os.name=='nt':self.runtime=os.add_dll_directory(receipt['runtime_dir'])
        self.lib=ct.CDLL(str(self.build/'transient_mass.dll'));self.fn=self.lib.project_transient_mass
        fp=np.ctypeslib.ndpointer(dtype=np.float64,ndim=1,flags='C_CONTIGUOUS');ip=np.ctypeslib.ndpointer(dtype=np.int32,ndim=1,flags='C_CONTIGUOUS')
        self.fn.argtypes=[ct.c_int]*3+[fp]*3+[ip]*2+[fp,ct.c_double]+[fp]*4+[ct.c_double,ct.c_int]+[ct.POINTER(ct.c_double)]*5+[ct.POINTER(ct.c_int)]*2+[ip,fp]
        self.fn.restype=None

    def project(self,edges,mass_faces,dt,density_old,density_new,*,fluid,bc_kind=(0,1,0,0,0,0),bc_value=(0.,)*6,periodic=(0,0,0),tolerance=1e-11):
        shape=tuple(len(e)-1 for e in edges);flat=lambda x:np.ascontiguousarray(np.asarray(x,dtype=np.float64).ravel(order='F'))
        mask=np.asarray(fluid,dtype=bool);old=np.asarray(density_old).reshape(shape,order='F');new=np.asarray(density_new).reshape(shape,order='F')
        if mask.shape!=shape or dt<=0 or not np.isfinite(dt):raise ValueError('Invalid transient projection grid/time')
        if not np.isfinite([old,new]).all() or np.any(old<=0) or np.any(new<=0):raise ValueError('Positive finite densities required')
        if len(mass_faces)!=3 or len(periodic)!=3 or len(bc_kind)!=6 or len(bc_value)!=6:raise ValueError('Invalid mass/side layout')
        faces=[];shapes=[]
        for axis,f in enumerate(mass_faces):
            dims=list(shape);dims[axis]+=1;dims=tuple(dims)
            if np.shape(f)!=dims:raise ValueError('Staggered mass-flux shape mismatch')
            faces.append(flat(f).copy());shapes.append(dims)
        planes=[]
        for side,b in enumerate(bc_value):
            dims=tuple(n for a,n in enumerate(shape) if a!=side//2);value=np.asarray(b,dtype=float)
            if value.ndim==0:value=np.full(dims,float(value))
            if value.shape!=dims:raise ValueError('Boundary profile shape mismatch')
            planes.append(flat(value))
        pressure=np.empty(np.prod(shape));diagnostics=[ct.c_double() for _ in range(5)];iterations=ct.c_int();info=ct.c_int()
        rate=np.where(mask,(new-old)/dt,0.)
        self.fn(*shape,*[flat(e) for e in edges],np.asarray(periodic,dtype=np.int32),np.asarray(bc_kind,dtype=np.int32),np.concatenate(planes),dt,*faces,pressure,tolerance,20000,
            *[ct.byref(d) for d in diagnostics],ct.byref(iterations),ct.byref(info),np.ascontiguousarray(mask.astype(np.int32).ravel(order='F')),flat(rate))
        if info.value:raise RuntimeError(f'Transient mass projection rejected: {info.value}; linear residual {diagnostics[0].value:g}')
        report=dict(zip(['linear_residual','max_mass_residual_before_kg_m3_s','max_mass_residual_after_kg_m3_s','net_mass_residual_before_kg_s','net_mass_residual_after_kg_s'],[d.value for d in diagnostics]))
        report.update(iterations=iterations.value,scope='Physical density storage plus face-mass divergence; fixed-mask pressure component, not a complete momentum solver')
        return [f.reshape(s,order='F') for f,s in zip(faces,shapes)],pressure.reshape(shape,order='F'),report
