"""Resolved, detached VOF interfaces on a Cartesian mesh.

Three-dimensional height functions, one connected crossing per column.
Unresolved curvature or contact with a wall is deliberately unsupported.
"""
import numpy as np
from .vof import youngs, axis_slice


def curvature(a,grid):
    """Return face curvatures [1/m] on the support of the alpha gradient.

    At each face choose the neighbour nearest half fill. Estimate curvature
    there with a 3x3 stencil of column integrals along the dominant normal.
    The sign convention gives positive curvature for a liquid sphere.
    """
    if not np.all(grid.eps==1):
        raise ValueError("Capillary wall model for cut cells is not implemented")
    if any(np.any(a.take([0,-1],axis=d)>1.e-10) for d in range(3)):
        raise ValueError("A detached liquid interface is required")
    grad=youngs(a,grid.eps)/grid.dx
    ids=np.arange(a.size).reshape(a.shape)
    chosen=[]; jumps=[]
    for d in range(3):
        left=axis_slice(d,slice(None,-1))
        right=axis_slice(d,slice(1,None))
        delta=np.diff(a,axis=d)
        # Ignore only roundoff in the curvature stencil selection.
        mask=abs(delta)>1.e-11
        closest=np.where(abs(a[left]-.5)<=abs(a[right]-.5),ids[left],ids[right])
        chosen.append(closest[mask])
        jumps.append(mask)
    faces=[np.zeros_like(m,dtype=float) for m in jumps]
    cells=np.unique(np.concatenate(chosen))
    if not len(cells):
        return faces
    normal=grad.reshape(-1,3)[cells]
    order=np.argsort(-abs(normal),axis=1)
    coords=np.array(np.unravel_index(cells,a.shape)).T
    values=np.full(len(cells),np.nan)
    for choice in range(3):
        for d in range(3):
            sel=np.flatnonzero(np.isnan(values)&(order[:,choice]==d))
            if not len(sel):
                continue
            x,y=[k for k in range(3) if k!=d]
            hx,hy=grid.dx[x],grid.dx[y]
            for radius in (3,4,5,6):
                if not len(sel):
                    break
                offset=np.arange(-radius,radius+1)
                c=coords[sel]
                ix=c[:,x,None,None,None]+np.arange(-1,2)[None,:,None,None]
                iy=c[:,y,None,None,None]+np.arange(-1,2)[None,None,:,None]
                iz=c[:,d,None,None,None]+offset[None,None,None,:]
                # Reject a column
                # leaving the physical domain before reaching a pure end.
                inside=((c[:,d]>=radius)&(c[:,d]+radius<a.shape[d])
                    &(c[:,x]>=1)&(c[:,x]+1<a.shape[x])&(c[:,y]>=1)&(c[:,y]+1<a.shape[y]))
                cols=a.transpose(x,y,d)[np.clip(ix,0,a.shape[x]-1),
                                       np.clip(iy,0,a.shape[y]-1),
                                       np.clip(iz,0,a.shape[d]-1)]
                direction=np.sign(normal[sel,d])[:,None,None]
                pure=(cols[...,0]-cols[...,-1])*direction>1-1.e-9
                mono=(np.diff(cols,axis=-1)*direction[...,None]<=1.e-9).all(axis=-1)
                ok=inside&(pure&mono).all(axis=(1,2))
                h=cols[ok].sum(axis=-1)*grid.dx[d]
                hx1=(h[:,2,1]-h[:,0,1])/(2*hx)
                hy1=(h[:,1,2]-h[:,1,0])/(2*hy)
                hxx=(h[:,2,1]-2*h[:,1,1]+h[:,0,1])/hx**2
                hyy=(h[:,1,2]-2*h[:,1,1]+h[:,1,0])/hy**2
                hxy=(h[:,2,2]-h[:,2,0]-h[:,0,2]+h[:,0,0])/(4*hx*hy)
                values[sel[ok]]=-((1+hy1**2)*hxx+(1+hx1**2)*hyy-2*hx1*hy1*hxy)/(
                                  1+hx1**2+hy1**2)**1.5
                sel=sel[~ok]
    # Thin mixed-cell tips may have a missing pure end in one of the nine
    # columns. Extend once from adjacent, independently resolved heights on
    # the same facing side. Never propagate a filled value a second time.
    missing=np.flatnonzero(~np.isfinite(values))
    if len(missing):
        offsets=np.indices((3,3,3)).reshape(3,-1).T-1
        near=coords[missing,None,:]+offsets[None,:,:]
        flat=np.ravel_multi_index(tuple(near.transpose(2,0,1)),a.shape,mode='clip')
        indices=np.minimum(np.searchsorted(cells,flat),len(cells)-1)
        unit=normal/np.maximum(np.linalg.norm(normal,axis=1,keepdims=True),1.e-30)
        dot=(unit[missing,None,:]*unit[indices]).sum(axis=-1)
        valid=(cells[indices]==flat)&np.isfinite(values[indices])&(dot>.75)
        count=valid.sum(axis=1)
        if np.any(count<3):
            raise ValueError(f'Unresolved height stencils: {(count<3).sum()}/{len(values)}')
        values[missing]=np.where(valid,values[indices],0.).sum(axis=1)/count
    for f,m,c in zip(faces,jumps,chosen):
        f[m]=values[np.searchsorted(cells,c)]
    return faces


def capillary_limit(grid,fluid,sigma):
    if not np.isfinite(sigma) or sigma<0:
        raise ValueError("Nonnegative, finite surface tension required")
    if sigma==0:
        return np.inf
    # Half of the nominal shortest-wave period.
    return .5*np.sqrt(.5*(fluid.rho_l+fluid.rho_g)*grid.dx.min()**3/(np.pi*sigma))
