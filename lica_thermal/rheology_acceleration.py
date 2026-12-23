"""Safeguarded acceleration of the existing LICA generalized-Newtonian solve.

Uses the same stress matrix, wall interpolation and mass as rheology.py.
Every stress solve, including a rejected extrapolation, uses the same budget.
"""
import numpy as np
from .rheology import strain_rate


def mixture_viscosity(flow,velocity,alpha,*,wall_rate=True):
    """Return the viscosity target of the original fixed point."""
    grid=flow.grid
    rate=strain_rate(velocity,grid.dx)
    w=flow.rotor
    if wall_rate and w is not None:
        v=w.omega*w.tangent-(w.P@flow.stress.pack(velocity)).reshape(-1,3)
        squares=np.zeros_like(rate)
        areas=np.zeros_like(rate)
        np.add.at(squares,w.cell,w.area*np.sum(v*v,axis=1)/w.gap**2)
        np.add.at(areas,w.cell,w.area)
        rate=np.maximum(rate,np.sqrt(np.divide(squares,areas,out=np.zeros_like(areas),where=areas>0)))
    return alpha*flow.rheology(rate)+(1.-alpha)*flow.phases.mu_g


def _next(history,upper,damp):
    """Regularized least squares for the residual differences in log mu."""
    x,r=history[-1]
    fallback=x+damp*r
    if len(history)<2:
        return fallback,False
    DR=np.column_stack([b[1]-a[1] for a,b in zip(history,history[1:])])
    # QR/SVD avoids forming the normal equations in nearly dependent histories.
    coeff=np.linalg.lstsq(DR,r,rcond=1.e-10)[0]
    step=r.copy()
    for j,(a,b) in enumerate(zip(history,history[1:])):
        step-=coeff[j]*(b[0]-a[0]+DR[:,j])
    norm=float(np.max(abs(step)))
    err=float(np.max(abs(r)))
    if not np.isfinite(norm) or norm<.01*err or norm>1.e3*err:
        return fallback,False
    # Limit changes relative to the fixed-point step. Positive viscosities
    # and the zero-shear upper bound are retained at every accepted iterate.
    step*=min(1.,max(1.5,2.*err)/norm)
    return np.minimum(x+step,upper),True


def solve_viscosity(flow,pred,mass,alpha,dt,*,start=None,depth=5,damping=.75,
                    rtol=1.e-7,max_solves=60):
    """Drop-in stress solve. Optional start is a positive mixture field in Pa s."""
    grid=flow.grid
    if (type(depth) is not int or not 0<=depth<=12 or type(max_solves) is not int
            or max_solves<1 or not 0<damping<=1 or not 0<rtol<1 or not np.isfinite(dt) or dt<=0
            or alpha.shape!=grid.shape or not np.isfinite(alpha).all()
            or np.any(alpha<0.) or np.any(alpha>1.)):
        raise ValueError('Invalid nonlinear controls, phase fractions or timestep')
    gas=flow.phases.mu_g
    if np.any(alpha[~grid.active]):
        raise ValueError('Nonzero phase fraction in closed cells')
    active=(alpha>0.)&grid.active
    high=flow.rheology(0.)*alpha+(1.-alpha)*gas
    if not np.isfinite(high).all() or np.any(high<=0.):
        raise ValueError('Need finite positive zero-shear viscosity')
    initial=(mixture_viscosity(flow,pred,alpha,wall_rate=False) if start is None
             else np.broadcast_to(np.asarray(start,float),grid.shape))
    if not np.isfinite(initial).all() or np.any(initial<=0.):
        raise ValueError('Initial viscosity must be finite and positive')
    mu=high.copy()
    upper=np.log(high[active])
    minimum=(1.-alpha[active])*gas+alpha[active]*getattr(flow.rheology,'mu_inf',0.)
    lower=np.log(np.maximum(minimum,np.finfo(float).tiny))
    mu[active]=np.clip(initial[active],minimum,high[active])
    history=[]
    pending=False
    nreject=0
    naccel=0
    total_linear=0
    for it in range(1,max_solves+1):
        u,loss,linear=flow.stress.solve(pred,mass,mu,dt,rotor=flow.rotor)
        total_linear+=linear
        trial=mixture_viscosity(flow,u,alpha)
        if np.any(trial<=0.) or not np.isfinite(trial).all():
            raise ValueError('Invalid constitutive target')
        delta=float(np.max(abs(trial-mu)/mu))
        if delta<rtol:
            keep=(alpha>.99)&grid.active
            stats=dict(viscosity_iterations=it,relative_mu_change=delta,
                       acceleration_attempts=naccel,acceleration_rejections=nreject,
                       stress_iterations_total=total_linear,
                       pure_liquid_min_Pa_s=float(mu[keep].min()) if keep.any() else None,
                       pure_liquid_max_Pa_s=float(mu[keep].max()) if keep.any() else None)
            return u,loss,linear,stats
        x=np.log(mu[active])
        r=np.log(trial[active])-x
        # A nonmonotone guard permits passage through a flat yield region.
        # It only controls trial steps. The acceptance test above is always
        # the original unrelaxed constitutive residual in physical units.
        if pending and np.max(abs(r))>4.*max(np.max(abs(row[1])) for row in history):
            nreject+=1
            history=history[-1:]
            x,r=history[-1]
            candidate=x+damping*r
            pending=False
        else:
            history.append((x,r))
            history=history[-(depth+1):]
            candidate,pending=_next(history,upper,damping)
            naccel+=int(pending)
        mu[active]=np.minimum(np.exp(np.clip(candidate,lower,upper)),high[active])
    raise RuntimeError('Viscosity fixed point did not converge within stress solve budget')


def refine_cg(H,x,rhs,pre,tick):
    """Restore the prescribed true-residual criterion after CG termination.

    Only used when CG succeeded on its recurrence but the re-evaluated
    residual exceeds the original bound. Fail rather than accepting a
    stalled or a nonfinite correction.
    """
    from scipy.sparse.linalg import cg
    target=1.e-11*np.linalg.norm(rhs)
    for _ in range(2):
        r=rhs-H@x
        size=np.linalg.norm(r)
        if size<=target:
            return x
        if not np.isfinite(size):
            raise RuntimeError('Nonfinite true stress residual')
        dx,flag=cg(H,r/size,M=pre,rtol=2.e-13,atol=0.,maxiter=500,callback=tick)
        if flag or not np.isfinite(dx).all():
            raise RuntimeError('Linear stress correction failed')
        x=x+size*dx
    if np.linalg.norm(H@x-rhs)>target:
        raise RuntimeError('Stress residual above tolerance after refinement')
    return x
