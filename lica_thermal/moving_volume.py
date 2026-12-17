"""Geometric foundation for moving thermal storage: exact convex-box cuts.

This module computes geometry and time-integrated swept-volume flux only. It
does not enable moving thermal transport or replace LICA's IBM.
An oriented box represents one analytic fan blade; overlapping bodies require
an explicit union operation and must not simply have their volumes added.
"""
from itertools import combinations,product
import numpy as np
from scipy.spatial import ConvexHull


class HalfspaceCut:
    def __init__(self,normals,tolerance):
        self.a=np.asarray(normals,dtype=float);self.dimension=self.a.shape[1];self.tol=float(tolerance)
        indices=np.array(list(combinations(range(len(self.a)),self.dimension)),dtype=int)
        matrices=self.a[indices];valid=abs(np.linalg.det(matrices))>1e-10
        self.indices=indices[valid];self.inverse=np.linalg.inv(matrices[valid])

    def measure(self,bounds):
        b=np.asarray(bounds,dtype=float)
        points=np.einsum('nij,nj->ni',self.inverse,b[self.indices])
        points=points[np.all(points@self.a.T<=b+self.tol,axis=1)]
        if len(points)<self.dimension+1:return 0.,np.zeros(self.dimension)
        _,unique=np.unique(np.rint(points/self.tol),axis=0,return_index=True);points=points[unique]
        if len(points)<self.dimension+1 or np.linalg.matrix_rank(points-points[0],tol=self.tol)<self.dimension:
            return 0.,np.zeros(self.dimension)
        hull=ConvexHull(points)
        if self.dimension==3:return float(hull.volume),points.mean(axis=0)
        vertices=points[hull.vertices];following=np.roll(vertices,-1,axis=0)
        cross=vertices[:,0]*following[:,1]-following[:,0]*vertices[:,1];signed_area=.5*cross.sum()
        centroid=np.sum((vertices+following)*cross[:,None],axis=0)/(6*signed_area)
        return abs(float(signed_area)),centroid


def oriented_box_cuts(edges,centre,axes,half_widths):
    """Return SI solid volumes, face areas and exact planar-face centroids.

    ``axes`` contains orthonormal body axes in its columns. The entire box must
    be inside the domain. Roundoff-sized geometric discrepancy is audited; no
    clipping of fractions or global volume rescaling is used to hide errors.
    """
    edges=[np.asarray(e,dtype=float) for e in edges];c=np.asarray(centre,dtype=float);r=np.asarray(axes,dtype=float);h=np.asarray(half_widths,dtype=float)
    if len(edges)!=3 or c.shape!=(3,) or r.shape!=(3,3) or h.shape!=(3,) or np.any(h<=0):raise ValueError('Invalid box geometry')
    if not np.isfinite(np.r_[c,h,r.ravel()]).all() or not np.allclose(r.T@r,np.eye(3),rtol=0,atol=1e-12):raise ValueError('Finite orthonormal body axes required')
    if any(e.ndim!=1 or len(e)<2 or not np.isfinite(e).all() or np.any(np.diff(e)<=0) for e in edges):raise ValueError('Strictly increasing finite grid edges required')
    vertices=c+np.array(list(product([-1.,1.],repeat=3)))*h@r.T
    lower,upper=vertices.min(axis=0),vertices.max(axis=0);scale=max(np.ptp(vertices,axis=0).max(),max(np.ptp(e) for e in edges));tol=2e-12*scale
    if any(lo<e[0]-tol or hi>e[-1]+tol for lo,hi,e in zip(lower,upper,edges)):raise ValueError('Moving box must remain inside the thermal domain')
    shape=tuple(len(e)-1 for e in edges);volume=np.zeros(shape);areas=[];centroids=[]
    # Intersections use coordinates relative to the body centre. Subtracting
    # large world positions (the native fan sits at x=-62.86 mm) from nearly
    # coincident planes otherwise corrupts tiny cut-cell storage changes.
    relative_edges=[e-c[d] for d,e in enumerate(edges)]
    a=np.r_[r.T,-r.T];b=np.r_[h,h]
    cuts=HalfspaceCut(np.r_[a,np.eye(3),-np.eye(3)],tol)
    starts=[max(0,np.searchsorted(e,lo)-1) for e,lo in zip(edges,lower)]
    stops=[min(len(e)-1,np.searchsorted(e,hi)+1) for e,hi in zip(edges,upper)]
    ranges=[range(lo,hi) for lo,hi in zip(starts,stops)]
    for idx in product(*ranges):
        lo=np.array([relative_edges[d][idx[d]] for d in range(3)]);hi=np.array([relative_edges[d][idx[d]+1] for d in range(3)])
        volume[idx]=cuts.measure(np.r_[b,hi,-lo])[0]
    for axis in range(3):
        dims=list(shape);dims[axis]+=1;area=np.zeros(dims);centroid=np.zeros((*dims,3));other=[d for d in range(3) if d!=axis]
        a2=a[:,other];active=np.linalg.norm(a2,axis=1)>1e-12
        face_cut=HalfspaceCut(np.r_[a2[active],np.eye(2),-np.eye(2)],tol)
        franges=ranges.copy();franges[axis]=range(starts[axis],stops[axis]+1)
        for idx in product(*franges):
            coordinate=relative_edges[axis][idx[axis]];bb=b-a[:,axis]*coordinate
            if np.any(bb[~active]<-tol):continue
            lo=np.array([relative_edges[d][idx[d]] for d in other]);hi=np.array([relative_edges[d][idx[d]+1] for d in other])
            corners=np.array(list(product(*zip(lo,hi))))
            if np.all(corners@a2.T<=bb+16*np.finfo(float).eps*scale):
                # An analytically complete Cartesian rectangle has its exact
                # grid area; do not turn a closed face into a 1-ulp aperture.
                measure=float(np.prod(hi-lo));mid=.5*(lo+hi)
            else:measure,mid=face_cut.measure(np.r_[bb[active],hi,-lo])
            area[idx]=measure
            if measure:
                centroid[idx+(axis,)]=coordinate+c[axis]
                for d,value in zip(other,mid):centroid[idx+(d,)]=value+c[d]
        areas.append(area);centroids.append(centroid)
    cell_volume=np.diff(edges[0])[:,None,None]*np.diff(edges[1])[None,:,None]*np.diff(edges[2])[None,None,:]
    analytic=float(np.prod(2*h));error=float(volume.sum()-analytic);fraction=volume/cell_volume
    if abs(error)>max(1e-10*analytic,1e-20) or fraction.max()>1+1e-9:raise RuntimeError('Moving geometry volume conservation/boundedness failed')
    return dict(solid_volume_m3=volume,solid_face_area_m2=areas,face_centroid_m=centroids,volume_fraction=fraction,
                audit=dict(analytic_volume_m3=analytic,represented_volume_m3=float(volume.sum()),volume_error_m3=error,max_solid_fraction=float(fraction.max()),scope='Single convex-box geometry; no time-integrated GCL or thermal/flow coupling'))


def rigid_solid_volume_flux(cuts,translation,angular_velocity,origin):
    """Instantaneous solid-volume flux in m3/s, integrating linear rigid velocity."""
    translation=np.asarray(translation,dtype=float);omega=np.asarray(angular_velocity,dtype=float);origin=np.asarray(origin,dtype=float)
    if any(v.shape!=(3,) or not np.isfinite(v).all() for v in [translation,omega,origin]):raise ValueError('Finite rigid motion vectors required')
    return [(translation+np.cross(omega,centroid-origin))[...,d]*area for d,(area,centroid) in enumerate(zip(cuts['solid_face_area_m2'],cuts['face_centroid_m']))]


def rigid_box_sweep(edges,centre,axes,half_widths,*,origin,angular_velocity,dt,translation=(0.,0.,0.),relative_tolerance=1e-9,max_depth=24):
    """Integrate swept solid volume through shared faces on one physical interval.

    Adaptive Gauss quadrature is accepted against the independent endpoint
    volume change, including covered/uncovered-cell events. Every shared face
    has one signed flux. No residual redistribution or volume renormalization
    is used. This is a geometry/GCL operator, not a complete heat solver.
    """
    c=np.asarray(centre,dtype=float);r=np.asarray(axes,dtype=float);o=np.asarray(origin,dtype=float)
    omega=np.asarray(angular_velocity,dtype=float);v=np.asarray(translation,dtype=float)
    if dt<=0 or not np.isfinite(dt) or relative_tolerance<=0 or max_depth<0 or any(q.shape!=(3,) or not np.isfinite(q).all() for q in [o,omega,v]):
        raise ValueError('Invalid rigid motion interval')
    speed=float(np.linalg.norm(omega));axis=omega/speed if speed else np.array([1.,0.,0.]);cache={};nodes,weights=np.polynomial.legendre.leggauss(3)
    def geometry(t):
        if t not in cache:
            theta=speed*t;cross=np.array([[0.,-axis[2],axis[1]],[axis[2],0.,-axis[0]],[-axis[1],axis[0],0.]])
            rotation=np.eye(3)+np.sin(theta)*cross+(1-np.cos(theta))*(cross@cross)
            cuts=oriented_box_cuts(edges,o+v*t+rotation@(c-o),rotation@r,half_widths)
            flux=rigid_solid_volume_flux(cuts,v,omega,o+v*t);cache[t]=(cuts,flux)
        return cache[t]
    start,_=geometry(0.);end,_=geometry(float(dt));subdivisions=0;deepest=0
    def quadrature(left,right):
        times=.5*(left+right)+.5*(right-left)*nodes
        sampled=[geometry(float(t)) for t in times]
        # The same accepted quadrature supplies time-averaged apertures. An
        # end-time aperture alone cannot empty a cell that becomes fully solid.
        values=[[ *flux, *cuts['solid_face_area_m2']] for cuts,flux in sampled]
        return [.5*(right-left)*sum(w*q[d] for w,q in zip(weights,values)) for d in range(6)]
    initial=quadrature(0.,dt)
    delta=end['solid_volume_m3']-start['solid_volume_m3']
    through=sum(np.abs(np.diff(q,axis=d)) for d,q in enumerate(initial[:3]))
    scale=max(float(np.max(abs(delta))),float(np.max(through)),1e-30)
    cell_roundoff_scale=min(start['audit']['analytic_volume_m3'],float(np.prod([np.max(np.diff(e)) for e in edges])))
    absolute_tolerance=relative_tolerance*scale+256*np.finfo(float).eps*cell_roundoff_scale
    def integrate(left,right,depth,known=None):
        nonlocal subdivisions,deepest
        deepest=max(deepest,depth);swept=known if known is not None else quadrature(left,right)
        change=geometry(right)[0]['solid_volume_m3']-geometry(left)[0]['solid_volume_m3']
        defect=change+sum(np.diff(q,axis=d) for d,q in enumerate(swept[:3]))
        # Endpoint volume subtraction reaches a roundoff floor as intervals
        # shrink. The final whole-interval check below retains the original
        # global tolerance; a local floor cannot silently accept global error.
        budget=max(absolute_tolerance*(right-left)/dt,128*np.finfo(float).eps*cell_roundoff_scale)
        if np.max(abs(defect))<=budget:return swept
        if depth>=max_depth:raise RuntimeError(f'Swept-volume GCL quadrature did not converge: interval=({left},{right}), defect={np.max(abs(defect))}, budget={budget}; no fallback or clipping')
        subdivisions+=1;mid=.5*(left+right);a=integrate(left,mid,depth+1);b=integrate(mid,right,depth+1)
        return [x+y for x,y in zip(a,b)]
    swept=integrate(0.,float(dt),0,initial);defect=delta+sum(np.diff(q,axis=d) for d,q in enumerate(swept[:3]));error=float(np.max(abs(defect)))
    if error>absolute_tolerance*1.01:raise RuntimeError('Combined swept-volume GCL budget failed')
    tiny=1e-12*start['audit']['analytic_volume_m3'];v0=start['solid_volume_m3'];v1=end['solid_volume_m3']
    mean_area=[]
    for d in range(3):
        reference=start['solid_face_area_m2'][d];constant=np.ones(reference.shape,dtype=bool)
        for cuts,_ in cache.values():constant&=cuts['solid_face_area_m2'][d]==reference
        mean=swept[d+3]/dt;mean[constant]=reference[constant]
        swept[d+3][constant]=reference[constant]*dt
        mean_area.append(mean)
    return dict(old=start,new=end,swept_solid_volume_m3=swept[:3],integrated_solid_face_area_m2_s=swept[3:],mean_solid_face_area_m2=mean_area,audit=dict(physical_dt_s=dt,max_local_GCL_defect_m3=error,relative_GCL_defect=error/scale,absolute_GCL_tolerance_m3=absolute_tolerance,global_volume_change_m3=float(v1.sum()-v0.sum()),geometry_evaluations=len(cache),subdivisions=subdivisions,max_depth=deepest,newly_covered_cells=int(np.count_nonzero((v0<=tiny)&(v1>tiny))),newly_uncovered_cells=int(np.count_nonzero((v0>tiny)&(v1<=tiny))),scope='One rigid convex box, adaptive time-integrated geometric conservation and shared face apertures. Analytically constant face areas integrated exactly. Not native IBM mass coupling.'))
