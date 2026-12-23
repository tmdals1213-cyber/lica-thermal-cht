"""Generalized Newtonian liquid on the LICA staggered grid."""
from dataclasses import dataclass
import numpy as np
from .vof_momentum import mean_pairs


@dataclass(frozen=True)
class CarreauYasuda:
    mu_zero: float
    mu_inf: float
    relaxation_s: float
    n: float
    a: float=2.

    def __post_init__(self):
        q=np.asarray([self.mu_zero,self.mu_inf,self.relaxation_s,self.n,self.a])
        if not np.isfinite(q).all() or q.min()<=0 or self.mu_zero<self.mu_inf or self.n>1.:
            raise ValueError('Expected positive shear-thinning parameters with n<=1')

    def __call__(self,rate):
        g=np.asarray(rate)
        if np.any(g<0) or not np.isfinite(g).all():
            raise ValueError('Invalid strain invariant')
        return self.mu_inf+(self.mu_zero-self.mu_inf)*(1+(self.relaxation_s*g)**self.a)**((self.n-1)/self.a)


@dataclass(frozen=True)
class RegularizedHerschelBulkley:
    """Finite low-shear viscosity. SI consistency in Pa s**n.

    The power term uses sqrt(rate^2 + rate_floor^2). The yield term
    uses exponential regularization. No history or elastic stress.
    """
    yield_Pa: float
    consistency: float
    n: float
    regularization_s: float
    rate_floor_s_inv: float

    def __post_init__(self):
        q=np.array([self.yield_Pa,self.consistency,self.n,self.regularization_s,
                    self.rate_floor_s_inv],float)
        if not np.isfinite(q).all() or q[0]<0 or np.min(q[1:])<=0 or self.n>1:
            raise ValueError('Expected nonnegative yield stress and positive shear-thinning inputs')
        if not np.isfinite(self(0.)):
            raise ValueError('Invalid viscosity limit')

    def __call__(self,rate):
        g=np.asarray(rate,float)
        if np.any(g<0) or not np.isfinite(g).all():
            raise ValueError('Invalid strain invariant')
        inverse=np.divide(-np.expm1(-self.regularization_s*g),g,
                          out=np.full_like(g,self.regularization_s),where=g>0)
        return (self.consistency*np.hypot(g,self.rate_floor_s_inv)**(self.n-1)
                +self.yield_Pa*inverse)


def strain_rate(u,h):
    """sqrt(2 S:S). Normal derivatives on cells, centred transverse derivatives."""
    uc=[mean_pairs(f,d) for d,f in enumerate(u)]
    invariant=2*sum((np.diff(f,axis=d)/h[d])**2 for d,f in enumerate(u))
    for i in range(3):
        for j in range(i+1,3):
            invariant+=(np.gradient(uc[i],h[j],axis=j)+np.gradient(uc[j],h[i],axis=i))**2
    return np.sqrt(invariant)


def solve_viscosity(flow,pred,mass,alpha,dt):
    grid=flow.grid
    rate=strain_rate(pred,grid.dx)
    mu=flow.rheology(rate)*alpha+flow.phases.mu_g*(1-alpha)
    for it in range(1,61):
        u,power,linear=flow.stress.solve(pred,mass,mu,dt,rotor=flow.rotor)
        rate=strain_rate(u,grid.dx)
        if flow.rotor is not None:
            # Resolve a wall-relative rate with the same gap as the spin law.
            w=flow.rotor
            rel=w.omega*w.tangent-(w.P@flow.stress.pack(u)).reshape(-1,3)
            av=np.zeros_like(rate)
            area=np.zeros_like(rate)
            np.add.at(av,w.cell,w.area*np.sum(rel*rel,axis=1)/w.gap**2)
            np.add.at(area,w.cell,w.area)
            rate=np.maximum(rate,np.sqrt(np.divide(av,area,out=np.zeros_like(av),where=area>0)))
        trial=flow.rheology(rate)*alpha+flow.phases.mu_g*(1-alpha)
        delta=float(np.max(abs(trial-mu)/mu))
        if delta<1.e-7:
            keep=(alpha>.99)&grid.active
            stats=dict(viscosity_iterations=it,relative_mu_change=delta,
                       pure_liquid_min_Pa_s=float(mu[keep].min()) if keep.any() else None,
                       pure_liquid_max_Pa_s=float(mu[keep].max()) if keep.any() else None)
            return u,power,linear,stats
        mu=.75*trial+.25*mu
    raise RuntimeError('Viscosity fixed point did not converge')
