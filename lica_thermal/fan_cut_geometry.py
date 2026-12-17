"""SI cut volumes for the same analytic blade/hub geometry as native LICA.

This is geometric data, not a second fan-flow model. Blades are exactly the
native oriented boxes; the hub is its finite circular cylinder. Intersecting
blades are rejected instead of adding overlapping solid volumes. The casing
and stationary heatsink remain the native definitions and are not included in
the rotor-only output of this module.
"""
from itertools import combinations, product
import numpy as np
from .moving_volume import oriented_box_cuts, rigid_solid_volume_flux, rigid_box_sweep


def _disk_rectangle(radius, ylo, yhi, zlo, zhi):
    """Exact area and first moments of a disk intersected by a rectangle."""
    r=float(radius)
    if yhi<=-r or ylo>=r or zhi<=-r or zlo>=r:return 0.,0.,0.
    if max(abs(ylo),abs(yhi))**2+max(abs(zlo),abs(zhi))**2<=r*r:
        area=(yhi-ylo)*(zhi-zlo);return area,area*.5*(yhi+ylo),area*.5*(zhi+zlo)
    a=max(ylo,-r);b=min(yhi,r);points=[a,b]
    for z in [zlo,zhi]:
        if abs(z)<r:
            root=np.sqrt(r*r-z*z)
            points.extend(x for x in [-root,root] if a<x<b)
    points=sorted(set(points));area=my=mz=0.
    def integral_sqrt(y):
        q=np.sqrt(max(0.,r*r-y*y));return .5*(y*q+r*r*np.arcsin(np.clip(y/r,-1.,1.)))
    for a,b in zip(points[:-1],points[1:]):
        mid=.5*(a+b);height=np.sqrt(max(0.,r*r-mid*mid))
        upper=min(zhi,height);lower=max(zlo,-height)
        if upper<=lower:continue
        # Each limit on this interval is a constant or +/-sqrt(r^2-y^2).
        uc,us=(zhi,0.) if zhi<height else (0.,1.)
        lc,ls=(zlo,0.) if zlo>-height else (0.,-1.)
        length=b-a;isqrt=integral_sqrt(b)-integral_sqrt(a)
        iysqrt=((max(0.,r*r-a*a))**1.5-(max(0.,r*r-b*b))**1.5)/3
        area+=(uc-lc)*length+(us-ls)*isqrt
        my+=(uc-lc)*.5*(b*b-a*a)+(us-ls)*iysqrt
        mz+=.5*((uc*uc-lc*lc)*length+(us*us-ls*ls)*(r*r*length-(b**3-a**3)/3))
    return area,my,mz


def x_cylinder_cuts(edges, centre_yz, radius, lower_x, upper_x):
    """Exact clipped cylindrical volumes and planar-face moments, axis x.

    The circular cross-section and axial extent must lie within the domain.
    No polygonal approximation, subcell sampling or volume rescaling is used.
    """
    edges=[np.asarray(e,dtype=float) for e in edges];cy,cz=np.asarray(centre_yz,dtype=float)
    if len(edges)!=3 or any(e.ndim!=1 or len(e)<2 or not np.isfinite(e).all() or np.any(np.diff(e)<=0) for e in edges):raise ValueError('Finite increasing grid edges required')
    if not np.isfinite([cy,cz,radius,lower_x,upper_x]).all() or radius<=0 or lower_x>=upper_x:raise ValueError('Invalid finite cylinder')
    if lower_x<edges[0][0] or upper_x>edges[0][-1] or cy-radius<edges[1][0] or cy+radius>edges[1][-1] or cz-radius<edges[2][0] or cz+radius>edges[2][-1]:raise ValueError('Cylinder must be inside the geometric domain')
    nx,ny,nz=[len(e)-1 for e in edges];xlo=np.maximum(edges[0][:-1],lower_x);xhi=np.minimum(edges[0][1:],upper_x)
    length=np.maximum(xhi-xlo,0.);xmid=.5*(xlo+xhi)
    cross=np.zeros((ny,nz));my=np.zeros_like(cross);mz=np.zeros_like(cross)
    for j,k in product(range(ny),range(nz)):
        a,y,z=_disk_rectangle(radius,edges[1][j]-cy,edges[1][j+1]-cy,edges[2][k]-cz,edges[2][k+1]-cz)
        cross[j,k]=a;my[j,k]=y+cy*a;mz[j,k]=z+cz*a
    volume=length[:,None,None]*cross[None,:,:]
    areas=[np.zeros((nx+1,ny,nz)),np.zeros((nx,ny+1,nz)),np.zeros((nx,ny,nz+1))]
    centroids=[np.zeros((*q.shape,3)) for q in areas]
    yc=np.divide(my,cross,out=np.zeros_like(my),where=cross>0);zc=np.divide(mz,cross,out=np.zeros_like(mz),where=cross>0)
    for i,x in enumerate(edges[0]):
        if lower_x<=x<=upper_x:
            areas[0][i]=cross;centroids[0][i,:,:,0]=x;centroids[0][i,:,:,1]=yc;centroids[0][i,:,:,2]=zc
    for d,centre in [(1,cy),(2,cz)]:
        other=3-d;other_centre=cz if d==1 else cy
        for j,coordinate in enumerate(edges[d]):
            remaining=radius**2-(coordinate-centre)**2
            if remaining<=0:continue
            half=np.sqrt(remaining);lo=np.maximum(edges[other][:-1],other_centre-half);hi=np.minimum(edges[other][1:],other_centre+half)
            width=np.maximum(hi-lo,0.);other_mid=.5*(lo+hi)
            selection=(slice(None),j,slice(None)) if d==1 else (slice(None),slice(None),j)
            areas[d][selection]=length[:,None]*width[None,:]
            centroids[d][selection+(0,)]=xmid[:,None]
            centroids[d][selection+(d,)]=coordinate
            centroids[d][selection+(other,)]=other_mid[None,:]
    cell_volume=np.diff(edges[0])[:,None,None]*np.diff(edges[1])[None,:,None]*np.diff(edges[2])[None,None,:]
    analytic=np.pi*radius**2*(upper_x-lower_x);error=float(volume.sum()-analytic);fraction=volume/cell_volume
    if np.any(volume<0) or fraction.max()>1+1e-11 or abs(error)>1e-11*analytic:raise RuntimeError('Cylinder geometric conservation/boundedness failed')
    return dict(solid_volume_m3=volume,solid_face_area_m2=areas,face_centroid_m=centroids,volume_fraction=fraction,
                audit=dict(analytic_volume_m3=analytic,represented_volume_m3=float(volume.sum()),volume_error_m3=error,max_solid_fraction=float(fraction.max()),scope='Exact axis-x finite circular cylinder, including planar-face first moments'))


def native_blade_boxes(spec, angle_rad):
    """Actual original analytic rotor, world coordinates in metres.

    Native axes are [radial, pitched chord, pitched normal], matching
    src/fan_rotor_motion.f90 rather than an illustrative blade approximation.
    """
    r=spec['rotor'];count=int(r['blades']);beta=np.deg2rad(r['pitch_deg']);origin=np.array([-.06286,0.,0.])
    if count<1 or r['tip_radius_mm']<=r['hub_radius_mm'] or min(r['chord_mm'],r['thickness_mm'])<=0:raise ValueError('Invalid rotor dimensions')
    mid=.5*(r['hub_radius_mm']+r['tip_radius_mm'])*.001
    half=np.array([.5*(r['tip_radius_mm']-r['hub_radius_mm']),.5*r['chord_mm'],.5*r['thickness_mm']])*.001
    boxes=[]
    for number in range(count):
        theta=angle_rad+2*np.pi*number/count;rad=np.array([0.,np.cos(theta),np.sin(theta)]);tan=np.array([0.,-np.sin(theta),np.cos(theta)]);axial=np.array([1.,0.,0.])
        axes=np.column_stack([rad,np.cos(beta)*tan+np.sin(beta)*axial,np.cos(beta)*axial-np.sin(beta)*tan])
        boxes.append(dict(centre=origin+mid*rad,axes=axes,half_widths=half.copy()))
    # Separating-axis theorem proves that addition of these convex volumes is
    # a union, rather than merely assuming a pointwise mask looks disjoint.
    for i,j in combinations(range(count),2):
        a,b=boxes[i],boxes[j];directions=[*a['axes'].T,*b['axes'].T]
        directions.extend(np.cross(u,v) for u in a['axes'].T for v in b['axes'].T)
        separated=False
        for direction in directions:
            norm=np.linalg.norm(direction)
            if norm<1e-12:continue
            direction=direction/norm;distance=abs(direction@(a['centre']-b['centre']))
            radii=np.abs(direction@a['axes'])@a['half_widths']+np.abs(direction@b['axes'])@b['half_widths']
            if distance>=radii-1e-13:separated=True;break
        if not separated:raise ValueError(f'Native blades {i} and {j} overlap: an explicit geometric union is required')
    return boxes


def native_rotor_cuts(spec, edges, angle_rad):
    """Native disjoint blades plus hub, with one geometric transport per face."""
    boxes=native_blade_boxes(spec,angle_rad);r=spec['rotor'];hub_radius=r['hub_radius_mm']*.001;half_length=r['hub_half_length_mm']*.001
    origin=np.array([-.06286,0.,0.]);blade_cuts=[oriented_box_cuts(edges,**b) for b in boxes]
    hub=x_cylinder_cuts(edges,[0.,0.],hub_radius,origin[0]-half_length,origin[0]+half_length)
    # Every blade has radial coordinate >= hub radius. Thus the cylinder and
    # blade interiors do not overlap, even at nonzero pitch/rotor phase.
    parts=[*blade_cuts,hub];volume=sum(g['solid_volume_m3'] for g in parts)
    areas=[sum(g['solid_face_area_m2'][d] for g in parts) for d in range(3)]
    centroids=[]
    for d,area in enumerate(areas):
        moment=sum(g['face_centroid_m'][d]*g['solid_face_area_m2'][d][...,None] for g in parts)
        centroids.append(np.divide(moment,area[...,None],out=np.zeros_like(moment),where=area[...,None]>0))
    cell_volume=np.diff(edges[0])[:,None,None]*np.diff(edges[1])[None,:,None]*np.diff(edges[2])[None,None,:]
    if np.max(volume/cell_volume)>1+1e-9:raise RuntimeError('Native rotor union overfills a cell')
    analytic=sum(g['audit']['analytic_volume_m3'] for g in parts)
    return dict(solid_volume_m3=volume,solid_face_area_m2=areas,face_centroid_m=centroids,volume_fraction=volume/cell_volume,
                audit=dict(analytic_volume_m3=analytic,represented_volume_m3=float(volume.sum()),volume_error_m3=float(volume.sum()-analytic),max_solid_fraction=float(np.max(volume/cell_volume)),blade_count=len(boxes),scope='Same native analytic disjoint blades and hub. Exact convex-box/circular cuts; no full thermal or native mass coupling.'))


def native_rotor_sweep(spec, edges, physical_time_s, dt_s):
    """Conservative actual-rotor geometric transport after the native RPM ramp.

    The ramp is explicitly rejected until variable-angular-speed quadrature is
    implemented. This does not prescribe fluid motion or modify native IBM.
    """
    rotor=spec['rotor'];ramp=float(rotor['ramp_s'])
    if not np.isfinite([physical_time_s,dt_s]).all() or dt_s<=0:raise ValueError('Finite physical time and positive interval required')
    if physical_time_s<ramp:raise ValueError('Geometric sweep during the native RPM ramp is not implemented')
    omega=rotor['rpm']*2*np.pi/60;angle=omega*(physical_time_s-.5*ramp);origin=np.array([-.06286,0.,0.])
    boxes=native_blade_boxes(spec,angle);sweeps=[]
    for box in boxes:
        sweeps.append(rigid_box_sweep(edges,**box,origin=origin,angular_velocity=[omega,0,0],dt=dt_s,relative_tolerance=1e-11))
    radius=rotor['hub_radius_mm']*.001;half=rotor['hub_half_length_mm']*.001
    hub=x_cylinder_cuts(edges,[0,0],radius,origin[0]-half,origin[0]+half)
    hub_flux=rigid_solid_volume_flux(hub,[0,0,0],[omega,0,0],origin)
    old=hub['solid_volume_m3']+sum(s['old']['solid_volume_m3'] for s in sweeps)
    new=hub['solid_volume_m3']+sum(s['new']['solid_volume_m3'] for s in sweeps)
    face_mass=[dt_s*q+sum(s['swept_solid_volume_m3'][d] for s in sweeps) for d,q in enumerate(hub_flux)]
    area_integral=[dt_s*area+sum(s['integrated_solid_face_area_m2_s'][d] for s in sweeps) for d,area in enumerate(hub['solid_face_area_m2'])]
    mean_area=[area+sum(s['mean_solid_face_area_m2'][d] for s in sweeps) for d,area in enumerate(hub['solid_face_area_m2'])]
    defect=new-old+sum(np.diff(q,axis=d) for d,q in enumerate(face_mass))
    scale=max(float(np.max(abs(new-old))),float(np.max(sum(abs(np.diff(q,axis=d)) for d,q in enumerate(face_mass)))),1e-30)
    tolerance=sum(s['audit']['absolute_GCL_tolerance_m3'] for s in sweeps)+256*np.finfo(float).eps*hub['audit']['analytic_volume_m3']
    if np.max(abs(defect))>tolerance*1.01:raise RuntimeError('Combined actual-rotor geometric conservation failed')
    return dict(old_solid_volume_m3=old,new_solid_volume_m3=new,swept_solid_volume_m3=face_mass,integrated_solid_face_area_m2_s=area_integral,mean_solid_face_area_m2=mean_area,
                audit=dict(physical_start_s=physical_time_s,physical_end_s=physical_time_s+dt_s,physical_dt_s=dt_s,
                           old_angle_rad=angle,new_angle_rad=angle+omega*dt_s,max_local_GCL_defect_m3=float(np.max(abs(defect))),
                           relative_GCL_defect=float(np.max(abs(defect)))/scale,absolute_GCL_tolerance_m3=float(tolerance),
                           blade_geometry_evaluations=sum(s['audit']['geometry_evaluations'] for s in sweeps),
                           blade_subdivisions=sum(s['audit']['subdivisions'] for s in sweeps),
                           scope='Conservative swept transport of the actual analytic native blades and rotating hub after RPM ramp. No prescribed fluid flow and no native pressure/thermal coupling enabled.'))
