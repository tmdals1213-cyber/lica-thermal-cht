"""Gas-layer vapor coupling diagnostics for one grid-aligned planar front.

Only the scalar diffusion coefficient is changed in 'centroid'. 'isolated'
and 'pooled' are limiting controls, not proposed transport laws. No volume
or gas storage is added, and the pressure and enthalpy operators stay fixed.
"""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

MODES=('reference','isolated','centroid','pooled')


class PlanarLayer:
    """One resolved strip adjoining pure gas across a full Cartesian face."""
    def __init__(self,grid,gas,axis,*,tol=1.e-7):
        eps=np.asarray(gas,float)
        if (axis not in (0,1,2) or eps.shape!=grid.shape or np.any(grid.partial)
                or not np.all(grid.active) or not np.isfinite(eps).all()
                or eps.min()<0. or eps.max()>1. or not 0.<tol<=1.e-6):
            raise ValueError('Need a full grid with bounded gas fraction')
        slices=np.moveaxis(eps,axis,0).reshape(grid.shape[axis],-1)
        mixed=(slices>tol)&(slices<1.-tol)
        ids=np.flatnonzero(mixed.any(axis=1))
        if len(ids)!=1 or not mixed[ids[0]].all() or np.ptp(slices[ids[0]])>tol:
            raise ValueError('Expected one aligned planar layer')
        i=int(ids[0])
        if i==0 or i+1==len(slices):
            raise ValueError('Layer must have neighbours on both sides')
        if np.all(slices[:i]<=tol) and np.all(slices[i+1:]>=1.-tol):
            sign=1
        elif np.all(slices[:i]>=1.-tol) and np.all(slices[i+1:]<=tol):
            sign=-1
        else:
            raise ValueError('Ambiguous or multiple gas pathways')
        def row(n):
            return tuple(n if d==axis else slice(None) for d in range(3))
        self.axis=axis
        self.sign=sign
        self.strip=row(i)
        self.bulk=row(i+sign)
        self.face=row(max(i,i+sign))
        self.eps=eps[self.strip].copy()
        self.shape=eps.shape
        self.area=grid.areas[axis][self.face]
        self.h=grid.dx[axis]
        self._P=None

    def coefficient(self,conductance,mode,rho_D_dt):
        if mode not in MODES or not np.isfinite(rho_D_dt) or rho_D_dt<=0.:
            raise ValueError('Invalid transfer control')
        if mode in ('reference','pooled'):
            return conductance
        out=list(conductance)
        d=self.axis
        out[d]=out[d].copy()
        # Full gas face. The two gas centroids lie eps*h/2 and h/2 away.
        gap=.5*self.h*(1.+self.eps)
        out[d][self.face]=0. if mode=='isolated' else rho_D_dt*self.area/gap
        return out

    def pool(self,A,b):
        """Constrain Y_strip=Y_bulk by summing each pair of FV equations."""
        n=int(np.prod(self.shape))
        if A.shape!=(n,n) or b.shape!=(n,):
            raise ValueError('Incompatible scalar matrix')
        if self._P is None:
            labels=np.arange(n).reshape(self.shape)
            labels[self.strip]=labels[self.bulk]
            _,ids=np.unique(labels.ravel(),return_inverse=True)
            self._P=coo_matrix((np.ones(n),(np.arange(n),ids)),shape=(n,ids.max()+1)).tocsr()
        P=self._P
        return P@spsolve((P.T@A@P).tocsc(),P.T@b)


def strip_budget(layer,y0,m0,m1,fg,diff,load,sink,y1):
    """Integrated kg in the mixed strip and adjacent gas row, outflow positive.

    Tangential fluxes cancel on the full row. Exterior edges of the pair
    are internal faces of the verification grid or blocked faces.
    """
    d=layer.axis
    if any(k==0 or k==layer.shape[d]-1 for k in (layer.strip[d],layer.bulk[d])):
        raise ValueError('Audit requires cells separated from the boundary')
    q=np.moveaxis(fg[d],d,0)[1:-1]
    k=np.moveaxis(diff[d],d,0)[1:-1]
    z=np.moveaxis(y1,d,0)
    conv=q*np.where(q>=0.,z[:-1],z[1:])
    mol=k*(z[:-1]-z[1:])
    i=layer.strip[d]
    j=layer.bulk[d]
    out={}
    for name,idx,pos in [('strip',i,layer.strip),('bulk',j,layer.bulk)]:
        stored=float((m1[pos]*y1[pos]-m0[pos]*y0[pos]).sum())
        adv=float((conv[idx]-conv[idx-1]).sum())
        diffusion=float((mol[idx]-mol[idx-1]).sum())
        source=float((sink[pos]*y1[pos]-load[pos]).sum())
        out[name]=dict(stored=stored,advective_out=adv,diffusive_out=diffusion,
                       condensed=source,residual=stored+adv+diffusion+source)
    # Compare local source sampling to using the neighbour's Y at the
    # same temperature. This is an algebraic decomposition on this state.
    sampling=float(np.sum(sink[layer.strip]*(y1[layer.strip]-y1[layer.bulk])))
    out['sampling_kg']=sampling
    out['common_Y_kg']=out['strip']['condensed']+out['bulk']['condensed']-sampling
    out['peak_contrast']=float(np.max(np.abs(y1[layer.strip]-y1[layer.bulk])))
    out['strip_capacity_kg']=float(m0[layer.strip].sum())
    out['link_kg']=float(diff[d][layer.face].sum())
    return out
