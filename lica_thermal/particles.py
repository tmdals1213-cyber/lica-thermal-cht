"""One-way point-particle tracking through a saved hot LICA gyroid passage."""
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree
from .gyroid_exchanger import WATER,MU


def drag_step(x,v,u,tau,g_eff,dt):
    """Exact velocity and displacement for locally constant Stokes forcing."""
    steady=u+tau*g_eff
    factor=-np.expm1(-dt/tau)
    return x+dt*steady+tau*factor*(v-steady),v+(steady-v)*factor


def first_contact(g,p,dx,stop):
    """Earliest wall hit along each segment of length <= 0.4 cell.

    GyroidCut.field is piecewise affine in each Cartesian tetrahedron,
    capped by planar enclosure distances. Split at face planes i=k and
    at the six-tetrahedra ordering planes i-j=k (coordinates in cells).
    The minimum of the linear wall distances is concave on each piece.
    Positive endpoints therefore exclude a hidden solid on that piece.
    """
    if (p.shape!=dx.shape or p.shape!=(len(stop),3) or not np.isfinite(stop).all()
            or not np.isfinite(p).all() or not np.isfinite(dx).all()
            or np.any(stop<0) or np.any(stop>1)
            or np.any(np.linalg.norm(dx,axis=1)>.4*g.h)):
        raise ValueError('Invalid collision chord or timestep')
    if not len(stop):
        return stop.copy(),np.zeros(0,bool)
    def planes(v):
        return np.column_stack((v,v[:,0]-v[:,1],v[:,0]-v[:,2],v[:,1]-v[:,2]))/g.h
    x=planes(p)
    d=planes(dx)
    crossing=np.where(d>0,np.floor(x)+1,np.ceil(x)-1)
    b=np.divide(crossing-x,d,out=np.full_like(d,np.inf),where=d!=0)
    # Sparse evaluation of all interior knots and one final point per
    # particle. Sorting is unnecessary for segments without crossings.
    b[(b<=0.)|(b>=stop[:,None])]=np.inf
    knots=np.sort(np.column_stack((b,stop)),axis=1)
    row,col=np.where(np.isfinite(knots))
    q=p[row]+dx[row]*knots[row,col,None]
    hit=g.field(q,1)<=0.
    first=np.full(len(stop),knots.shape[1],dtype=int)
    np.minimum.at(first,row[hit],col[hit])
    touched=first<knots.shape[1]
    frac=stop.copy()
    if touched.any():
        ids=np.flatnonzero(touched)
        j=first[ids]
        lo=np.where(j==0,0.,knots[ids,j-1])
        hi=knots[ids,j]
        start,step=p[ids],dx[ids]
        for _ in range(40):
            mid=.5*(lo+hi)
            inside=g.field(start+step*mid[:,None],1)>0.
            lo=np.where(inside,mid,lo)
            hi=np.where(inside,hi,mid)
        frac[ids]=hi
    return frac,touched


def track(g,velocity,flux,diameter,rho_p,N,seed,dt,duration):
    if min(diameter,rho_p,N,dt,duration)<=0 or not np.isfinite([diameter,rho_p,N,dt,duration]).all():
        raise ValueError('Particle inputs must be finite and positive')
    rnd=np.random.default_rng(seed)
    rho=WATER['rho_kg_m3']
    tau=rho_p*diameter**2/(18*MU)
    force=np.array([0.,-9.81*(1.-rho/rho_p),0.])
    def sample(x):
        vel=[]
        for d,a in enumerate(velocity):
            ij=x/g.h-.5
            ij[:,d]+=.5
            vel.append(map_coordinates(a,ij.T,order=1,mode='nearest'))
        return np.column_stack(vel)
    # Sample the inlet by positive face flux, then uniformly inside that
    # specific open patch. Resampling the face would bias small apertures.
    q=np.maximum(flux[0][0],0.)
    if q.sum()<=0:
        raise ValueError('Need positive inlet flux')
    idx=rnd.choice(q.size,N,p=q.ravel()/q.sum())
    ijk=np.asarray(np.unravel_index(idx,q.shape)).T
    x=np.zeros((N,3))
    x[:,0]=g.h*1.e-7
    accept=np.zeros(N,bool)
    for _ in range(1000):
        if accept.all():
            break
        x[~accept,1:]=g.h*(ijk[~accept]+rnd.random(((~accept).sum(),2)))
        accept[~accept]=g.field(x[~accept],1)>0
    if not accept.all():
        raise RuntimeError('Unresolved inlet sampling')
    v=sample(x)
    initial=x.copy()
    length=g.edges[0][-1]
    code=np.zeros(N,int)
    times=np.full(N,duration)
    max_re=0.
    max_step=0.
    t=0.
    while t<duration-1.e-13 and not code.all():
        ids=np.flatnonzero(code==0)
        p=x[ids]
        h=min(dt,duration-t)
        u=sample(p)
        mid,_=drag_step(p,v[ids],u,tau,force,.5*h)
        um=sample(mid)
        nxt,v1=drag_step(p,v[ids],um,tau,force,h)
        step=float(np.linalg.norm(nxt-p,axis=1).max()/g.h)
        if step>.4:
            raise ValueError('Reduce particle dt for collision resolution')
        max_step=max(step,max_step)
        slip=max(np.linalg.norm(u-v[ids],axis=1).max(),np.linalg.norm(um-v1,axis=1).max())
        max_re=max(max_re,float(rho*diameter*slip/MU))
        # Look for a wall contact along the segment before an exit plane.
        dx=nxt-p
        frac=np.ones(len(p))
        out=nxt[:,0]>=length
        back=nxt[:,0]<=0.
        frac[out]=(length-p[out,0])/dx[out,0]
        frac[back]=-p[back,0]/dx[back,0]
        frac,first=first_contact(g,p,dx,frac)
        code[ids[out]]=1
        code[ids[back]]=2
        code[ids[first]]=3
        x[ids]=p+frac[:,None]*dx
        done=code[ids]!=0
        times[ids[done]]=t+frac[done]*h
        if done.any():
            # Report the velocity at contact/exit, not at the untruncated end.
            _,v1[done]=drag_step(p[done],v[ids[done]],um[done],tau,force,
                                 h*frac[done,None])
        v[ids]=v1
        t+=h
    if max_re>=1.:
        raise ValueError('Stokes-drag approximation out of scope')
    return dict(initial=initial,final=x,velocity=v,status=code,time_s=times),dict(
        N=N,dt_s=dt,duration_s=duration,diameter_m=diameter,seed=seed,density_kg_m3=rho_p,
        max_slip_Re=max_re,max_step_cells=max_step,remaining=int((code==0).sum()),
        outlet=int((code==1).sum()),backflow=int((code==2).sum()),stuck=int((code==3).sum()))


def deposit(g,hits,mass_per_hit,rho_bulk,k_layer):
    """Distribute deposited mass over nearby hot facets at grid resolution."""
    if min(mass_per_hit,rho_bulk,k_layer)<=0 or not np.isfinite([mass_per_hit,rho_bulk,k_layer]).all():
        raise ValueError('Positive deposit parameters required')
    patches=g.patches
    hot=patches['phase']==1
    a=patches['area'][hot]
    tree=cKDTree(patches['point'][hot])
    masses=np.zeros(len(a))
    for pt,ids in zip(hits,tree.query_ball_point(hits,1.4*g.h)):
        if not ids:
            raise ValueError('Particle impact had no matching hot facet')
        dist=np.linalg.norm(tree.data[ids]-pt,axis=1)
        w=a[ids]*np.exp(-.5*(dist/(.65*g.h))**2)
        masses[ids]+=mass_per_hit*w/w.sum()
    thickness=np.zeros(len(hot))
    thickness[hot]=masses/(rho_bulk*a)
    if not np.isclose(masses.sum(),mass_per_hit*len(hits),rtol=1.e-12,atol=0.):
        raise RuntimeError('Patch mass budget failed')
    return thickness,thickness/k_layer
