"""Contact-angle geometry for resolved interfaces at a fixed immersed wall.

Positive nodal level means open fluid. The angle is measured in liquid.
Coordinates in local PLIC cells are dimensionless. All fitted normals and
curvatures are in physical coordinates. WallAngle prescribes a constant angle.
"""
import numpy as np
from scipy.spatial import cKDTree
from .gyroid_cut import CORNERS, TETS, positive_simplex
from .vof import GeometricVOF, youngs, axis_slice


def embedded_grid(kernel,level,spacing,*,vertex_mode='strict'):
    """Build shared open volumes and areas using the GyroidCut triangulation.

    Opt in to 'local' for isolated vertices or 'roundoff' to additionally
    canonicalize isolated, transverse zeros within floating-point noise.
    """
    level=np.asarray(level,dtype=float)
    h=np.broadcast_to(spacing,(3,)).astype(float)
    if (level.ndim!=3 or min(level.shape)<3 or not np.isfinite(level).all()
            or not np.isfinite(h).all() or h.min()<=0):
        raise ValueError('Finite nodal field and positive spacing required')
    if vertex_mode=='strict':
        def measure(pts,values):
            return positive_simplex(pts,values)[0]
    else:
        from . import vof_vertex
        level,audit=vof_vertex.prepare(level,vertex_mode)
        kernel=vof_vertex.VertexPLIC(kernel)
        measure=vof_vertex.measure
    shape=tuple(n-1 for n in level.shape)
    values=np.lib.stride_tricks.sliding_window_view(level,(2,2,2)).reshape(-1,8)
    vol=(values.min(axis=1)>=0).astype(float)
    cut=(values.min(axis=1)<0)&(values.max(axis=1)>0)
    if vertex_mode=='strict' and np.any(values.max(axis=1)==0):
        raise ValueError('Use a genuinely cut surface away from grid-aligned degeneracies')
    for tet in TETS:
        pts=np.broadcast_to(CORNERS[tet].astype(float),(cut.sum(),4,3))
        vol[cut]+=measure(pts,values[cut][:,tet])
    areas=[]
    for d in range(3):
        axes=tuple(k for k in range(3) if k!=d)
        window=np.lib.stride_tricks.sliding_window_view(level,(2,2),axis=axes)
        q=window.reshape(-1,4)
        a=(q.min(axis=1)>=0).astype(float)
        keep=(q.min(axis=1)<0)&(q.max(axis=1)>0)
        for t in ([0,1,3],[0,3,2]):
            tri=np.broadcast_to(CORNERS[t].astype(float),(keep.sum(),3,3))
            a[keep]+=measure(tri,q[keep][:,t])
        areas.append(a.reshape(window.shape[:3])*h.prod()/h[d])
    grid=GeometricVOF(kernel,shape,h,volume=vol.reshape(shape)*h.prod(),
                      areas=areas,levels=level)
    if vertex_mode!='strict':
        grid.vertex_report=audit
    return grid


def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1.e-30)


def plane(grid,a,mask,n):
    """Physical unit normals to unit-cell PLIC coefficients and offsets."""
    vec=n*grid.dx
    vec/=np.abs(vec).sum(axis=1,keepdims=True)
    levels=np.ones((len(vec),8))
    if grid.levels is not None:
        levels[grid.partial[mask]]=grid.levels[grid.partial&mask].reshape(-1,8)
    result=grid.kernel.sweep(vec,levels,a[mask],np.zeros((len(vec),2)),0)
    return vec,result[:,3],levels


class WallAngle:
    """Single resolved solid surface per occupied cut cell, static theta."""
    def __init__(self,grid,theta_deg):
        if not np.isfinite(theta_deg) or not 0.<theta_deg<180.:
            raise ValueError('Contact angle must be between 0 and 180 degrees')
        if grid.levels is None or not grid.partial.any():
            raise ValueError('Need signed nodal geometry at an immersed wall')
        self.grid=grid
        self.theta_deg=float(theta_deg)
        self.cos=np.cos(np.deg2rad(theta_deg))
        self.sin=np.sin(np.deg2rad(theta_deg))
        av=np.stack([np.diff(area,axis=d) for d,area in enumerate(grid.areas)],axis=-1)
        # Integral of the outward normals on the Cartesian apertures
        # equals the solid-to-fluid area vector on the embedded wall.
        if hasattr(grid,'vertex_report'):
            # A small physical area need not be a small *direction*.
            scale=np.max(abs(av),axis=-1,keepdims=True)
            av=np.divide(av,scale,out=np.zeros_like(av),where=scale>0.)
        self.wall=unit(av)
        self.cut_index=np.full(grid.shape,-1,dtype=int)
        self.cut_index[grid.partial]=np.arange(grid.partial.sum())
        g=grid.levels[grid.partial].reshape(-1,8)
        self.tri=np.zeros((len(g),12,3,3))
        self.valid=np.zeros((len(g),12),bool)
        for j,t in enumerate(TETS):
            xyz=np.broadcast_to(CORNERS[t].astype(float),(len(g),4,3))
            _,_,patch=positive_simplex(xyz,g[:,t],True)
            # Disjoint counts of positive vertices. At most two triangles
            # per tetrahedron in the two-versus-two case.
            for cells,_,_,triangle in patch:
                col=2*j+self.valid[cells,2*j].astype(int)
                self.tri[cells,col]=triangle
                self.valid[cells,col]=True
        if not np.all(self.valid.any(axis=1)):
            raise ValueError('No solid patch in a partial cell')
        self.last={}

    def intersection(self,ids,vec,offset):
        points=self.tri[ids]
        dist=np.einsum('ni,ntji->ntj',vec,points)-offset[:,None,None]
        meet=(dist.min(axis=2)<=1.e-12)&(dist.max(axis=2)>=-1.e-12)&self.valid[ids]
        return meet.any(axis=1)

    def _prescribed(self,near,wall,tangent):
        return self.cos*wall+self.sin*tangent

    def _angle_stats(self,cells,measured):
        return dict(max_angle_constraint_deg=float(np.max(abs(measured-self.theta_deg),initial=0.)))

    def orient(self,a,directions,mixed):
        """Classify line cells on the original and rotated volume planes.

        Rotation at constant volume can move the line off a small triangle
        into a neighbour. Using the rotated plane alone erases the angle
        forcing in that case. Retain the pre-rotation geometric contact too.
        """
        g=self.grid
        near=mixed&g.partial
        contact=np.zeros(g.shape,dtype=bool)
        if not near.any():
            return contact
        wall=self.wall[near]
        n=unit(directions[near]/g.dx)
        tangent=n-wall*(n*wall).sum(axis=1,keepdims=True)
        good=(np.linalg.norm(tangent,axis=1)>1.e-7)&(np.linalg.norm(wall,axis=1)>.99)
        if not good.any():
            return contact
        near[near]=good
        prescribed=self._prescribed(near,wall[good],unit(tangent[good]))
        vec,d,_=plane(g,a,near,prescribed)
        hit=self.intersection(self.cut_index[near],vec,d)
        if not hit.all():
            raw=near.copy()
            raw[near]=~hit
            v0,d0,_=plane(g,a,raw,n[good][~hit])
            hit[~hit]=self.intersection(self.cut_index[raw],v0,d0)
        contact[near]=hit
        directions[contact]=prescribed[hit]*g.dx
        return contact

    def samples(self,a):
        """Points on reconstructed liquid surfaces, including cut triangles."""
        g=self.grid
        mixed=(a>1.e-7)&(a<1-1.e-7)&g.active
        directions=youngs(a,g.eps)
        mixed&=np.linalg.norm(directions,axis=-1)>1.e-8
        contact=self.orient(a,directions,mixed)
        ids=np.argwhere(mixed)
        if len(ids)<8:
            raise ValueError('Insufficient mixed cells for a resolved wetting surface')
        n=unit(directions[mixed]/g.dx)
        vec,d,levels=plane(g,a,mixed,n)
        c=CORNERS.astype(float)
        left,right=np.where(np.triu(np.abs(c[:,None]-c[None,:]).sum(axis=-1)==1))
        dist=vec@c.T-d[:,None]
        def crossings(f0,f1,p0,p1):
            t=np.divide(f0,f0-f1,out=np.full_like(f0,-1.),where=abs(f0-f1)>1.e-14)
            return t,p0+t[...,None]*(p1-p0)
        t,point=crossings(dist[:,left],dist[:,right],c[left],c[right])
        ok=(t>=0)&(t<=1)&((1-t)*levels[:,left]+t*levels[:,right]>=0)
        num=ok.sum(axis=1)
        total=(point*ok[...,None]).sum(axis=1)
        cl=contact[mixed]
        self.pre_only=0
        self.anchor=np.zeros_like(n)
        if cl.any():
            cut=self.cut_index[contact]
            p=self.tri[cut]
            f=np.einsum('ni,ntji->ntj',vec[cl],p)-d[cl,None,None]
            t,q=crossings(f,np.roll(f,-1,axis=2),p,np.roll(p,-1,axis=2))
            ok=(t>=0)&(t<=1)&self.valid[cut,:,None]
            # When the new volume plane no longer meets this patch, put
            # the slope condition on the old geometric contact. Keep the
            # new PLIC samples separate from that boundary datum.
            missed=~ok.any(axis=(1,2))
            self.pre_only=int(missed.sum())
            if missed.any():
                raw=contact.copy()
                raw[contact]=missed
                nv=unit(youngs(a,g.eps)[raw]/g.dx)
                v0,d0,_=plane(g,a,raw,nv)
                old=p[missed]
                signed=np.einsum('ni,ntji->ntj',v0,old)-d0[:,None,None]
                tb,pb=crossings(signed,np.roll(signed,-1,axis=2),old,np.roll(old,-1,axis=2))
                take=(tb>=-1.e-10)&(tb<=1+1.e-10)&self.valid[cut[missed],:,None]
                count=take.sum(axis=(1,2))
                loc=(pb*take[...,None]).sum(axis=(1,2))/np.maximum(count[:,None],1)
                rr=np.flatnonzero(cl)[missed]
                self.anchor[rr[count>0]]=(ids[rr]+loc)[count>0]*g.dx
            num[cl]+=ok.sum(axis=(1,2))
            total[cl]+=(q*ok[...,None]).sum(axis=(1,2))
        # Edge vertices are on the plane. Retain the projected centre only
        # for a degenerate zero-measure vertex crossing.
        center=.5+(d-.5*vec.sum(axis=1))[:,None]*vec/(vec*vec).sum(axis=1)[:,None]
        pos=np.divide(total,num[:,None],out=center,where=num[:,None]>0)
        return (ids+pos)*g.dx,n,cl,ids

    def fit(self,x,n,cl):
        """Local quadratic graph with a prescribed slope on the contact line."""
        h=float(self.grid.dx.max())
        tree=cKDTree(x)
        dist,idx=tree.query(x,k=min(32,len(x)))
        y=(x[idx]-x[:,None,:])/h
        # Avoid fitting points on the rear side of an interface.
        dot=(n[:,None,:]*n[idx]).sum(axis=-1)
        w=np.exp(-.5*(dist/(1.42*h))**2)*((dist<=3.6*h)&(dot>.30))
        if (w>0).sum(axis=1).min()<6:
            raise ValueError('Interface too sparse for contact curvature')
        normal=unit((n[idx]*w[:,:,None]).sum(axis=1))
        ex=unit(np.cross(normal,np.eye(3)[np.argmin(abs(normal),axis=1)]))
        ey=np.cross(normal,ex)
        project=lambda data,base:np.einsum('ijk,ik->ij',data,base)
        u,v,z=(project(y,b) for b in (ex,ey,normal))
        one=np.ones_like(u)
        zero=np.zeros_like(u)
        def eq(coef,target,weight):
            mat=np.stack(coef,axis=2)
            wt=mat.transpose(0,2,1)*weight[:,None,:]
            return wt@mat,(wt@target[:,:,None])[:,:,0]
        A,rhs=eq([one,u,v,.5*u*u,u*v,.5*v*v],z,w)
        # Hermite data are imposed only at actual wall crossings. The
        # remaining stencil uses the reconstructed interface positions.
        denom=project(n[idx],normal)
        wc=1.25*w*cl[idx]*(denom>.45)
        offset=np.where((self.anchor!=0).any(axis=1)[:,None],self.anchor-x,0.)
        ub=u+project(offset[idx]/h,ex)
        vb=v+project(offset[idx]/h,ey)
        for axis,row in ((ex,[zero,one,zero,ub,vb,zero]),(ey,[zero,zero,one,zero,ub,vb])):
            B,r=eq(row,-project(n[idx],axis)/np.maximum(denom,.45),wc)
            A+=B
            rhs+=r
        if np.any(np.linalg.cond(A)>1.e8):
            raise ValueError('Degenerate wetting fit')
        _,p,q,r,s,t=np.linalg.solve(A,rhs[...,None])[:,:,0].T
        k=-((1+q*q)*r-2*p*q*s+(1+p*p)*t)/((1+p*p+q*q)**1.5*h)
        if not np.isfinite(k).all() or np.max(abs(k))*h>2.:
            raise ValueError('Unresolved contact curvature')
        return tree,k

    def curvature(self,a):
        g=self.grid
        # A uniform phase has no interfacial force.
        faces=[np.zeros_like(np.diff(a,axis=d)) for d in range(3)]
        jumps=[(np.abs(np.diff(a,axis=d))>1.e-11)&
               (g.areas[d][axis_slice(d,slice(1,-1))]>0) for d in range(3)]
        if not any(mask.any() for mask in jumps):
            self.last=dict(contact_count=0)
            return faces
        for d in range(3):
            boundary=a.take((0,-1),axis=d)
            if np.any((boundary>1.e-7)&(boundary<1.-1.e-7)):
                raise ValueError('Contact with the external box is unsupported')
        x,n,cl,ids=self.samples(a)
        tree,k=self.fit(x,n,cl)
        for d,mask in enumerate(jumps):
            if not mask.any():
                continue
            centers=(np.argwhere(mask)+.5+.5*np.eye(3)[d])*g.dx
            distance,ids2=tree.query(centers,k=6)
            if distance[:,0].max()>2.5*g.dx.max():
                raise ValueError('Missing resolved interface near an open face')
            weights=np.exp(-.5*(distance/(.84*g.dx.max()))**2)
            weights*=((n[ids2]*n[ids2[:,0],None,:]).sum(axis=2)>.3)
            faces[d][mask]=(weights*k[ids2]).sum(axis=1)/weights.sum(axis=1)
        dot=(n[cl]*self.wall[tuple(ids[cl].T)]).sum(axis=1)
        self.last=dict(contact_count=int(cl.sum()),pre_rotation_only=self.pre_only,sample_count=len(k),
                       mean_kappa_m=float(k.mean()),
                       **self._angle_stats(ids[cl],np.rad2deg(np.arccos(np.clip(dot,-1.,1.)))))
        return faces
