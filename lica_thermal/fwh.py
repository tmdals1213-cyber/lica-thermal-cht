"""Free-space impermeable FW-H surface terms, SI units.

A panel carries force ON THE FLUID in N (already area integrated) and,
optionally, rho0*normal_velocity*area in kg/s. A moving panel must
follow the same surface material point in every frame. Subsonic motion,
constant sound speed. No volume quadrupoles, reflections or mean flow.
"""
import numpy as np


def surface_signal(t,positions,forces,observer,c=343.,*,mass_rate=None,panel_block=None):
    """Retarded surface integrals over the common observer-time interval.

    Slice the input before converting to float64. Numpy memory maps are
    supported. Temporary arrays scale with time samples times block size,
    independent of the total number of panels at a fixed block size.
    """
    t=np.asarray(t,float)
    x=np.asarray(positions)
    F=np.asarray(forces)
    obs=np.asarray(observer,float)
    if (t.ndim!=1 or len(t)<5 or np.any(np.diff(t)<=0) or not np.isfinite(t).all()
            or F.ndim!=3 or F.shape[0]!=len(t) or F.shape[2]!=3 or not F.shape[1]
            or x.shape not in (F.shape,F.shape[1:]) or obs.shape!=(3,)
            or not np.isfinite(obs).all() or not np.isfinite(c) or c<=0):
        raise ValueError('Expected time, [time,patch,xyz] force and matching positions')
    m=None if mass_rate is None else np.asarray(mass_rate)
    if m is not None and m.shape!=F.shape[:2]:
        raise ValueError('Invalid surface history')
    if panel_block is None:
        panel_block=min(256,max(1,131072//len(t)))
    if type(panel_block) is not int or panel_block<=0:
        raise ValueError('Expected a positive panel block size')
    fixed=x.ndim==2
    def blocks():
        for i in range(0,F.shape[1],panel_block):
            yield slice(i,i+panel_block)
    # Common support must be identical across all blocks. Read only
    # endpoint coordinates here, so force histories are touched once.
    start=-np.inf
    end=np.inf
    for s in blocks():
        a=x[s] if fixed else x[0,s]
        b=a if fixed else x[-1,s]
        start=max(start,t[0]+np.linalg.norm(obs-a,axis=-1).max()/c)
        end=min(end,t[-1]+np.linalg.norm(obs-b,axis=-1).min()/c)
    to=t-t[0]+start
    to=to[to<=end]
    if len(to)<3:
        raise ValueError('History is shorter than the arrival-time spread')
    pressure=np.zeros_like(to)
    displacement=np.zeros_like(to)
    for s in blocks():
        xyz=np.asarray(x[s] if fixed else x[:,s],float)
        f=np.asarray(F[:,s],float)
        q=None if m is None else np.asarray(m[:,s],float)
        if (not np.isfinite(xyz).all() or not np.isfinite(f).all()
                or (q is not None and not np.isfinite(q).all())):
            raise ValueError('Invalid surface history')
        if not fixed:
            speed=np.linalg.norm(np.diff(xyz,axis=0),axis=2)/np.diff(t)[:,None]
            if np.max(speed)>=c:
                raise ValueError('Supersonic panel')
        R=np.linalg.norm(obs-xyz,axis=-1)
        if R.min()<=0:
            raise ValueError('Observer intersects the surface')
        radial=np.sum(f*(obs-xyz),axis=-1)/R
        arrive=t[:,None]+R/c
        jac=1. if fixed else np.gradient(arrive,t,axis=0,edge_order=2)
        if np.min(jac)<=0. or np.min(np.diff(arrive,axis=0))<=0.:
            raise ValueError('Unresolved panel motion')
        kernel=1./(4*np.pi*R*jac)
        loading=np.gradient(kernel*radial/c,t,axis=0,edge_order=2)/jac+kernel*radial/R
        if q is not None:
            thick=np.gradient(kernel*q,t,axis=0,edge_order=2)/jac
        for j in range(f.shape[1]):
            pressure+=np.interp(to,arrive[:,j],loading[:,j])
            if q is not None:
                displacement+=np.interp(to,arrive[:,j],thick[:,j])
    return to,pressure,displacement


def cut_load(rotor,pressure):
    """Eulerian stationary cuts. Pressure relative to fluid volume average.

    Return patch loads from the last implicit wall shear solve and this
    step's pressure. For an open patch this gauge is part of the model.
    """
    g=rotor.wall.grid
    p=pressure[rotor.cell]-np.average(pressure,weights=g.vol)
    return rotor.force+(p*rotor.area)[:,None]*rotor.normal


def blade_panels(spec,t,rho0):
    """One quadrature point per native analytic blade face, no hub.

    Returns trajectories, outward normals, areas and thickness sources.
    For pressure histories in this same order, force = p[...,None]*n*A.
    """
    from .fan_cut_geometry import native_blade_boxes
    if not np.isfinite(rho0) or rho0<=0:
        raise ValueError('Invalid reference density')
    x=[]; n=[]; area=[]
    for b in native_blade_boxes(spec,0.):
        h=b['half_widths']
        for j in range(3):
            for side in (-1,1):
                normal=b['axes'][:,j]*side
                x.append(b['centre']+normal*h[j])
                n.append(normal)
                area.append(4*np.prod(h)/h[j])
    w=spec['rotor']['rpm']*2.*np.pi/60.
    a=np.asarray(t)*w
    def spin(v):
        i,j,k=np.asarray(v).T
        c,s=np.cos(a)[:,None],np.sin(a)[:,None]
        return np.stack((np.broadcast_to(i,(len(a),len(i))),c*j-s*k,s*j+c*k),axis=-1)
    x,n=spin(x),spin(n)
    v=np.cross([w,0.,0.],x)
    area=np.array(area)
    return x,n,area,rho0*area*np.sum(v*n,axis=-1)
