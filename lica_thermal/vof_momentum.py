"""Consistent bulk advection on LICA's staggered Cartesian grid.

This operator accepts integrated mixture fluxes from VOF and
updates interior face momentum, with prescribed boundary face velocities.
Static cuts use lumped half-cell masses. Viscosity and projection follow separately.
Use the liquid and gas fluxes already carried through the shared VOF faces.
"""
import numpy as np
from .vof import axis_slice,div


def mean_pairs(field,axis):
    return .5*(field[axis_slice(axis,slice(None,-1))]+field[axis_slice(axis,slice(1,None))])


def advect_momentum(velocity, mass_old, mass_new, integrated_mass, *, apertures=None):
    """Conservative implicit donor momentum. Dual control volume = two half cells.

    The two physical end faces of each component have prescribed values.
    Transverse inflows have zero tangential gradient. For stationary cuts,
    dual storage and every dual flux use the same arithmetic half weights.
    This is a lumped dual, not an exact clipping of each geometric half-cell.
    Closed normal velocities are constrained to zero (wall reaction).
    """
    if (mass_old.ndim!=3 or mass_old.shape!=mass_new.shape or min(mass_old.shape)<2
            or len(velocity)!=3 or len(integrated_mass)!=3
            or any(not np.isfinite(m).all() or m.min()<0 for m in (mass_old,mass_new))
            or not np.array_equal(mass_old>0,mass_new>0) or mass_old.max()<=0
            or (apertures is None and mass_old.min()==0)
            or (apertures is not None and len(apertures)!=3)):
        raise ValueError('Positive masses on the same fixed fluid cells required')
    for d,(u,m) in enumerate(zip(velocity,integrated_mass)):
        size=list(mass_old.shape)
        size[d]+=1
        if (u.shape!=tuple(size) or m.shape!=tuple(size)
                or not np.isfinite(u).all() or not np.isfinite(m).all()):
            raise ValueError('Staggered velocity or mass flux shape')
        if apertures is not None:
            ar=apertures[d]
            if (ar.shape!=u.shape or not np.isfinite(ar).all() or ar.min()<0
                    or np.any(u[ar==0]!=0) or np.any(m[ar==0]!=0)
                    or any(np.any(ar[axis_slice(d,s)][mass_old==0]>0)
                           for s in (slice(None,-1),slice(1,None)))):
                raise ValueError('Invalid cut aperture, wall velocity or mass flux')
    scale=max(mass_old.max(),mass_new.max())
    closure=float(abs(mass_new-mass_old+div(integrated_mass)).max()/scale)
    if closure>1.e-10:
        raise ValueError("VOF and advective mixture flux differ")
    new=[]
    worst=0.
    cfl=0.
    zero_gradient=[(0,0)]*3
    for d,u in enumerate(velocity):
        interior=axis_slice(d,slice(1,-1))
        mom=mean_pairs(mass_old,d)
        target=mean_pairs(mass_new,d)
        faces=[]
        leaving=np.zeros_like(mom)
        for k in range(3):
            f=mean_pairs(integrated_mass[k],d)
            faces.append(f)
            left=axis_slice(k,slice(None,-1))
            right=axis_slice(k,slice(1,None))
            leaving+=np.maximum(f[right],0)-np.minimum(f[left],0)
        # A nearly empty cell can discharge the liquid it received earlier
        # in the same split step. Outgoing mass can then exceed OLD mass.
        # The implicit donor matrix uses NEW mass + outgoing on its diagonal.
        free=np.ones(mom.shape,dtype=bool) if apertures is None else apertures[d][interior]>0
        cfl=max(cfl,float(np.divide(leaving,mom,out=np.zeros_like(mom),where=free).max()))
        result=np.array(u,copy=True,dtype=float)
        diag=np.where(free,target+leaving,1.)
        def incoming(values):
            rhs=mom*u[interior]
            for k,f in enumerate(faces):
                if d==k:
                    q=values
                else:
                    padding=zero_gradient.copy()
                    padding[k]=(1,1)
                    q=np.pad(values[interior],padding,mode='edge')
                rhs+=np.maximum(0.,f[axis_slice(k,slice(None,-1))])*q[axis_slice(k,slice(None,-2))]
                rhs-=np.minimum(0.,f[axis_slice(k,slice(1,None))])*q[axis_slice(k,slice(2,None))]
            rhs[~free]=0.
            return rhs
        tol=1.e-13*max(1.,float(np.max(abs(u))))
        for _ in range(300):
            rhs=incoming(result)
            change=rhs/diag-result[interior]
            if np.max(abs(change))<tol:
                break
            result[interior]+=change
        else:
            raise RuntimeError('Implicit momentum transport failed to converge')
        worst=max(worst,float(abs(diag*result[interior]-rhs).max()))
        new.append(result)
    return new,dict(mass_relative=closure,momentum_defect_kg_m_s=worst,dual_courant=cfl)
