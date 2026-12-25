"""Geometric VOF on a static rectilinear LICA block (SI).

Input velocities enter ONLY through shared, divergence-free volume fluxes
in m^3/s. Face aperture is already included. No mass/velocity averaging
across phases. Cartesian step size can differ by axis, not within an axis.
"""
from pathlib import Path
import hashlib
import ctypes as C
import json
import os

import numpy as np
from scipy.ndimage import correlate1d


class PLIC:
    """Batch reconstruction in [0,1]^3. Liquid = n.x <= d, fluid = level > 0."""
    def __init__(self, build, workers=1):
        if type(workers) is not int or workers not in range(1,5):
            raise ValueError("Select 1..4 PLIC workers")
        root=Path(build).resolve()
        meta=json.loads((root/'provenance.json').read_text())
        sha=lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
        lib=root/meta['library_file']
        if (sha(lib)!=meta['library_sha256'] or
                sha(Path(__file__).resolve().parents[1]/'src/plic3d.f90')!=meta['source_sha256']):
            raise ValueError('Build identity mismatch, rebuild PLIC')
        if os.name=='nt':
            self.rt=os.add_dll_directory(str(Path(meta['compiler']).parent))
        self.lib=C.CDLL(str(lib))
        self.fn=self.lib.plic_sweeps
        fp=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
        self.fn.argtypes=[C.c_int]*3+[fp]*5
        self.fn.restype=None
        self.relative_fn=self.lib.plic_relative
        self.relative_fn.argtypes=self.fn.argtypes
        self.relative_fn.restype=None
        self.workers=workers
        self.meta=meta

    def sweep(self,normal,levels,alpha,slabs,axis,*,relative_slabs=False):
        n,g,a,b=[np.ascontiguousarray(x,dtype=float) for x in (normal,levels,alpha,slabs)]
        m=a.size
        if (n.shape!=(m,3) or g.shape!=(m,8) or a.shape!=(m,) or b.shape!=(m,2)
                or axis not in (0,1,2) or m>=2**31 or any(not np.isfinite(x).all() for x in (n,g,a,b))
                or np.any((a<0)|(a>1)) or np.any(b<0) or np.any(b.sum(axis=1)>1+1e-14)):
            raise ValueError("Invalid PLIC batch")
        scale=np.abs(n).sum(1)
        if np.any(scale<=0) or np.any(np.max(g,axis=1)<=0):
            raise ValueError("Missing normal or no open cell")
        out=np.empty((m,5))
        if m:
            fn=self.relative_fn if relative_slabs else self.fn
            fn(m,axis+1,self.workers,np.ascontiguousarray(n/scale[:,None]),g,a,b,out)
            if relative_slabs and (np.any(out[:,:2]<0.) or np.any(out[:,:2]-b>2.e-10*b)):
                raise RuntimeError("Relative swept-volume check failed")
            if (not np.isfinite(out).all() or np.min(out[:,2])<=0 or
                    np.max(np.abs(out[:,4]-a))>2.e-9 or np.any(out[:,:2]<-2.e-12)
                    or np.any(out[:,:2]-b>2.e-10)):
                raise RuntimeError("PLIC geometric inversion, occupancy or slab bound failed")
        return out


def axis_slice(d,part):
    return (slice(None),)*d+(part,)


def div(face):
    return sum(np.diff(v,axis=d) for d,v in enumerate(face))


def youngs(alpha,epsilon):
    """Outward normal in normalized cell coordinates. The transverse 1:2:1
    stencil uses fluid supports. Missing sides use one-sided differences.
    """
    def smooth(v,axis):
        for side in range(3):
            if side!=axis:
                v=correlate1d(v,[1.,2.,1.],axis=side,mode='nearest')
        return v
    normals=[]
    full=bool((epsilon==1.).all())
    for d in range(3):
        if full:
            u=smooth(alpha,d)
        else:
            den=smooth(epsilon,d)
            u=np.divide(smooth(alpha*epsilon,d),den,out=np.zeros_like(alpha),where=den>0)
        up=np.roll(u,-1,axis=d)
        low=np.roll(u,1,axis=d)
        if not full:
            up=np.where(np.roll(den,-1,axis=d)>0,up,u)
            low=np.where(np.roll(den,1,axis=d)>0,low,u)
        low[axis_slice(d,0)]=u[axis_slice(d,0)]
        up[axis_slice(d,-1)]=u[axis_slice(d,-1)]
        normals.append(low-up)
    return np.stack(normals,axis=-1)


def mixture_mass_flux(liquid_m3, total_m3, rho_l, rho_g):
    """Integrated kg on the same staggered faces used to move liquid."""
    if (not np.isfinite([rho_l,rho_g]).all() or min(rho_l,rho_g)<=0 or
        len(liquid_m3)!=3 or len(total_m3)!=3):
        raise ValueError('Invalid phase properties or face count')
    return [rho_l*l+rho_g*(v-l) for l,v in zip(liquid_m3,total_m3)]


class GeometricVOF:
    """Direction-split compression with the dilatation switch frozen once
    per physical interval. Static cut support. No flow through closed faces.
    Optional wall angle supplies the PLIC normal at a contact line.
    Scalar caller must supply any inflow.
    """
    def __init__(self, kernel, shape, spacing, *, volume=None, areas=None, levels=None):
        self.kernel=kernel
        self.shape=tuple(shape)
        self.dx=np.broadcast_to(spacing,(3,)).astype(float)
        if len(shape)!=3 or min(shape)<=0 or not np.isfinite(self.dx).all() or np.any(self.dx<=0):
            raise ValueError("Invalid Cartesian shape or spacing")
        self.box=float(self.dx.prod())
        self.vol=np.full(shape,self.box) if volume is None else np.array(volume,dtype=float,copy=True)
        eps=self.vol/self.box
        if (eps.shape!=self.shape or not np.isfinite(eps).all() or eps.min()<0
                or eps.max()>1+2e-12 or eps.max()==0):
            raise ValueError("Invalid fluid volumes")
        self.active=self.vol>0
        self.inv=np.divide(1.,self.vol,out=np.zeros_like(self.vol),where=self.active)
        self.eps=np.where(eps>=1-2e-13,1.,eps)
        partial=self.active & (self.eps<1.)
        self.partial=partial
        self.levels=None
        if partial.any():
            if levels is None or areas is None:
                raise ValueError('Both cut areas and signed nodal geometry required')
            level=np.asarray(levels,dtype=float)
            if level.shape!=tuple(k+1 for k in shape) or not np.isfinite(level).all():
                raise ValueError('Expected one signed value per grid vertex')
            self.levels=np.lib.stride_tricks.sliding_window_view(level,(2,2,2))
            g=self.levels[partial].reshape(-1,8)
            # Check every partial volume once, even cells that stay pure.
            n=len(g)
            data=kernel.sweep(np.tile([1.,0.,0.],(n,1)),g,np.full(n,.5),np.zeros((n,2)),0)
            error=abs(data[:,2]-eps[partial])
            if np.any(error>5e-12+eps[partial]*1e-9):
                raise ValueError('Nodal cut disagrees with fluid volume')
        self.areas=[]
        if areas is not None and len(areas)!=3:
            raise ValueError('Expected three staggered apertures')
        for d in range(3):
            sh=list(self.shape);sh[d]+=1
            nominal=self.box/self.dx[d]
            ar=np.full(sh,nominal) if areas is None else np.array(areas[d],dtype=float,copy=True)
            if (ar.shape!=tuple(sh) or not np.isfinite(ar).all() or ar.min()<0 or ar.max()>nominal*(1.+1e-10)):
                raise ValueError('Invalid open area')
            for s in (slice(None,-1),slice(1,None)):
                if np.any(ar[axis_slice(d,s)][~self.active]>0):
                    raise ValueError('Open aperture on inactive cell')
            self.areas.append(ar)

    @classmethod
    def gyroid(cls,kernel,geometry,phase):
        """Use global orientation. Reflect the cold local flux before calling."""
        from .gyroid_cut import WIDTH
        if phase not in (1,2):
            raise ValueError("Choose one of the two isolated fluid passages")
        return cls(kernel,geometry.shape,geometry.h,volume=geometry.volume[phase],
                   areas=[area[phase] for area in geometry.faces],
                   levels=(1 if phase==1 else -1)*geometry.node_field-WIDTH)

    def flow(self,rate):
        if len(rate)!=3:
            raise ValueError('Expected three face fluxes')
        out=np.zeros(self.shape)
        for d,(f,area) in enumerate(zip(rate,self.areas)):
            if (f.shape!=area.shape or not np.isfinite(f).all() or np.any(f[area==0]!=0)):
                raise ValueError('Invalid flux or transport through closed aperture')
            out+=np.maximum(f[axis_slice(d,slice(1,None))],0)-np.minimum(f[axis_slice(d,slice(None,-1))],0)
        defect=np.abs(div(rate))
        if defect.max()>1e-10*max(out.max(),1.e-300):
            raise ValueError("Incompressible volume projection required before VOF")
        return float((out*self.inv).max())

    def _direction(self,a,F,d,bc,wetting=None):
        lo=axis_slice(d,slice(None,-1));hi=axis_slice(d,slice(1,None))
        low,high=np.minimum(F[lo],0.),np.maximum(F[hi],0.)
        mixed=(a>1e-13)&(a<1-1.e-13)&((low<0)|(high>0))
        fl,fh=low*a,high*a
        fallback=0
        if mixed.any():
            directions=youngs(a,self.eps)
            if wetting is not None:
                wetting.orient(a,directions,mixed)
            n=directions[mixed]
            flat=np.sum(abs(n),axis=1)<1e-12
            fallback=int(flat.sum())
            # Degenerate gradient: retain the monotone donor flux for that cell.
            if np.any(flat):
                mixed[mixed]=~flat
                n=n[~flat]
            if len(n):
                v=self.vol[mixed]
                slabs=np.column_stack([-low[mixed],high[mixed]])/v[:,None]
                levels=np.ones((len(n),8))
                cut=mixed & self.partial
                if cut.any():
                    levels[self.partial[mixed]]=self.levels[cut].reshape(-1,8)
                result=self.kernel.sweep(n,levels,a[mixed],slabs,d)
                fl[mixed]=-v*result[:,0]
                fh[mixed]= v*result[:,1]
        liquid=np.zeros_like(F)
        liquid[lo]+=fl
        liquid[hi]+=fh
        for side,i in enumerate((0,-1)):
            face=axis_slice(d,i)
            incoming=(F[face]>0) if side==0 else (F[face]<0)
            if incoming.any():
                val=bc[d,side]
                if not np.isfinite(val) or val<0 or val>1:
                    raise ValueError('Every inward face needs a liquid fraction')
                liquid[face]+=np.where(incoming,F[face]*val,0.)
        return liquid,int(mixed.sum()),int((mixed&self.partial).sum()),fallback

    def advance(self,alpha,rate,dt,*,inflow=None,step=0,wetting=None):
        """One accepted interval. Returns new alpha and per-face liquid m³.
        No clipping of physical overshoots. Roundoff repair is measured.
        """
        a=np.array(alpha,dtype=float,copy=True)
        if (a.shape!=self.shape or not np.isfinite(a).all() or a.min()<0 or a.max()>1
                or np.any(a[~self.active]!=0) or not np.isfinite(dt) or dt<=0):
            raise ValueError('Invalid alpha, occupancy or dt')
        bc=np.full((3,2),np.nan) if inflow is None else np.asarray(inflow,dtype=float)
        if bc.shape!=(3,2):
            raise ValueError("Expected inflow shape (3,2)")
        if wetting is not None and wetting.grid is not self:
            raise ValueError("Wetting geometry differs from VOF")
        cfl=self.flow(rate)*dt
        if cfl>.5+1e-12:
            raise ValueError(f'Cut-cell outward Courant number {cfl:.6g} exceeds 0.5')
        # Freeze the dilatation weight for the whole step. The sharp
        # Heaviside switch can manufacture a normal from directional
        # divergence in a locally uniform partial fill. Treat unresolved
        # plateaus as a mixture throughout all three sweeps instead.
        cf=(a>=.5).astype(float)
        if np.any((a>1e-13)&(a<1-1e-13)):
            from scipy.ndimage import minimum_filter, maximum_filter
            lo=minimum_filter(np.where(self.active,a,1.),3,mode='nearest')
            hi=maximum_filter(a,3,mode='nearest')
            flat=(hi-lo<1.e-13)&self.active
            cf[flat]=a[flat]
        before=float(np.sum(a*self.vol))
        integrated=[np.asarray(q,dtype=float)*dt for q in rate]
        if np.max(abs(div(integrated))*self.inv)>1.e-10:
            raise ValueError('Small-cell continuity error')
        liquid=[None]*3
        counts=np.zeros(3,dtype=int)
        repair=0.
        order=((0,1,2),(2,1,0),(1,2,0),(0,2,1),(2,0,1),(1,0,2))[step%6]
        for d in order:
            if not np.any(integrated[d]):
                liquid[d]=np.zeros_like(integrated[d])
                continue
            f,*audit=self._direction(a,integrated[d],d,bc,wetting)
            counts+=audit
            liquid[d]=f
            change=cf*np.diff(integrated[d],axis=d)-np.diff(f,axis=d)
            a+=change*self.inv
            if a.min() < -2e-10 or a.max()>1+2e-10 or not np.isfinite(a).all():
                raise RuntimeError(f'Directional bounds violated axis {d}: {a.min()}, {a.max()}')
            bad=(a<0)|(a>1)
            if bad.any():
                fixed=np.clip(a[bad],0.,1.)
                repair+=float(np.sum(np.abs(fixed-a[bad])*self.vol[bad]))
                a[bad]=fixed
        net=sum(float((f.take(-1,axis=d)-f.take(0,axis=d)).sum()) for d,f in enumerate(liquid))
        after=float(np.sum(a*self.vol))
        return a,liquid,dict(courant=cfl,liquid_m3=after,net_out_m3=net,
                             defect_m3=after-before+net,roundoff_m3=repair,
                             plic=int(counts[0]),cut_plic=int(counts[1]),flat_donors=int(counts[2]))
