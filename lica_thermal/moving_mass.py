"""Native pressure correction for moving fluid-volume mass storage/apertures.

Mass arguments are kg per cell and time-integrated kg per shared face. The
same accepted interval apertures appear in pressure and corrected mass flux.
No independent reset or interpolation of density in covered cells is allowed.
"""
from pathlib import Path
import ctypes as ct,json,os
import numpy as np


class MovingMassProjection:
    def __init__(self,build):
        self.build=Path(build).resolve();receipt=json.loads((self.build/'provenance.json').read_text(encoding='utf-8'))
        if os.name=='nt':self.runtime=os.add_dll_directory(receipt['runtime_dir'])
        self.lib=ct.CDLL(str(self.build/'moving_mass.dll'));self.fn=self.lib.project_moving_mass
        fp=np.ctypeslib.ndpointer(dtype=np.float64,ndim=1,flags='C_CONTIGUOUS');ip=np.ctypeslib.ndpointer(dtype=np.int32,ndim=1,flags='C_CONTIGUOUS')
        self.fn.argtypes=[ct.c_int]*3+[fp]*3+[ip]*2+[fp,ct.c_double]+[fp]*4+[ct.c_double,ct.c_int]+[ct.POINTER(ct.c_double)]*5+[ct.POINTER(ct.c_int)]*2+[ip]+[fp]*4
        self.fn.restype=None

    def project(self,edges,integrated_mass_faces,dt,old_mass_kg,new_mass_kg,open_face_area_m2,*,pressure_kind=(1,1,0,0,0,0),pressure_value=(0.,)*6,tolerance=1e-11):
        edges=[np.asarray(e,dtype=float) for e in edges];shape=tuple(len(e)-1 for e in edges)
        if len(edges)!=3 or dt<=0 or not np.isfinite(dt) or any(e.ndim!=1 or len(e)<2 or not np.isfinite(e).all() or np.any(np.diff(e)<=0) for e in edges):raise ValueError('Invalid physical grid/time')
        old,new=np.asarray(old_mass_kg),np.asarray(new_mass_kg)
        if old.shape!=shape or new.shape!=shape or not np.isfinite([old,new]).all() or min(old.min(),new.min())<0:raise ValueError('Finite nonnegative OLD/NEW fluid masses required')
        if len(integrated_mass_faces)!=3 or len(open_face_area_m2)!=3 or len(pressure_kind)!=6 or len(pressure_value)!=6:raise ValueError('Three face arrays and six pressure boundaries required')
        flat=lambda q:np.ascontiguousarray(np.asarray(q,dtype=float).ravel(order='F'))
        widths=[np.diff(e) for e in edges];volume=widths[0][:,None,None]*(widths[1][None,:,None]*widths[2][None,None,:]);active=(old+new)>0
        nominal=[];fraction=[];flux=[]
        for d,(mass,area) in enumerate(zip(integrated_mass_faces,open_face_area_m2)):
            dims=list(shape);dims[d]+=1;mass=np.asarray(mass);area=np.asarray(area)
            if mass.shape!=tuple(dims) or area.shape!=tuple(dims) or not np.isfinite(mass).all() or not np.isfinite(area).all() or area.min()<0:raise ValueError('Invalid moving face mass/aperture')
            spans=widths.copy();spans[d]=np.ones(shape[d]+1);full=spans[0][:,None,None]*spans[1][None,:,None]*spans[2][None,None,:]
            if np.max(area/full)>1+1e-12:raise ValueError('Fluid aperture exceeds full face area')
            if np.any(mass[area==0]!=0):raise ValueError('Mass transport through a zero-area face')
            lo=[slice(None)]*3;hi=lo.copy();lo[d]=slice(None,-1);hi[d]=slice(1,None)
            active|=(area[tuple(lo)]+area[tuple(hi)])>0
            nominal.append(full);fraction.append(flat(area/full));flux.append(flat(mass/(dt*full)))
        if not active.any():raise ValueError('No fluid control volumes')
        planes=[]
        for side,b in enumerate(pressure_value):
            dims=tuple(n for d,n in enumerate(shape) if d!=side//2);value=np.asarray(b,dtype=float)
            if value.ndim==0:value=np.full(dims,float(value))
            if value.shape!=dims or not np.isfinite(value).all():raise ValueError('Invalid pressure correction boundary')
            planes.append(flat(value))
        pressure=np.empty(np.prod(shape));diagnostics=[ct.c_double() for _ in range(5)];iterations=ct.c_int();info=ct.c_int()
        rate=(new-old)/(dt*volume)
        self.fn(*shape,*[flat(e) for e in edges],np.zeros(3,dtype=np.int32),np.asarray(pressure_kind,dtype=np.int32),np.concatenate(planes),dt,*flux,pressure,tolerance,20000,
                *[ct.byref(q) for q in diagnostics],ct.byref(iterations),ct.byref(info),np.ascontiguousarray(active.astype(np.int32).ravel(order='F')),flat(rate),*fraction)
        if info.value:raise RuntimeError(f'Moving native pressure component rejected: {info.value}; residual={diagnostics[0].value:g}')
        integrated=[q.reshape(a.shape,order='F')*a*dt for q,a in zip(flux,nominal)]
        residual=new-old+sum(np.diff(q,axis=d) for d,q in enumerate(integrated))
        scale=max(float(np.max(abs(new-old))),max(float(np.max(abs(q))) for q in integrated),1e-300)
        report=dict(linear_residual=diagnostics[0].value,max_mass_residual_before_kg_m3_s=diagnostics[1].value,max_mass_residual_after_kg_m3_s=diagnostics[2].value,net_mass_residual_after_kg_s=diagnostics[4].value,
                    iterations=iterations.value,max_local_integrated_mass_defect_kg=float(np.max(abs(residual))),relative_integrated_mass_defect=float(np.max(abs(residual)))/scale,active_control_volumes=int(active.sum()),
                    scope='Native shared-aperture moving-fluid mass projection. Velocity predictor supplied externally; corrected mass not yet fed into native IBM constraints or momentum.')
        return integrated,pressure.reshape(shape,order='F'),report
