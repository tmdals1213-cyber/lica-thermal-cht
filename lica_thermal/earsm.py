"""Wallin--Johansson/Hellsten EARSMko2005 and 2005a equation implementation.

Reference: https://tmbwg.github.io/turbmodels/easmko.html (explicit 2005/2005a, no CC).
G[i,j] = du_i/dx_j. Kinematic deviatoric stress enters as +div(rho*tau).
The incompressible constitutive relation is extended to this low-Mach solver
using dev(S); pressure dilatation -2*k*div(u)/3 is retained in production.
This explicitly declared low-Mach extension is not a compressible TMR solver.
No SST limiter, Kolmogorov time limiter or realizability clipping is added.
"""
import numpy as np

MODEL = 'EARSMko2005'
IMPLEMENTATION = 'EARSMko2005-devS-lowMach-v1'
EARSM_MODELS = ('EARSMko2005','EARSMko2005a')


def implementation_id(model):
    if model not in EARSM_MODELS:raise ValueError('Unknown EARSM variant')
    return model+'-devS-lowMach-v1'


def cubic_root(iis, iiw):
    """Positive branch in Hellsten's analytic cubic, using real cube roots."""
    neq = 81/20
    b1eq = -1.2*neq/(neq*neq-2*iiw)
    a = 1.8+2.25*2.2*np.maximum(1+b1eq*iis, 0.)
    p1 = (a*a/27+.45*iis-(2/3)*iiw)*a
    h = a*a/9+.9*iis+(2/3)*iiw
    p2 = p1*p1-h*h*h
    n = np.empty_like(p1)
    one = p2 >= 0
    r = np.sqrt(p2[one])
    n[one] = a[one]/3+np.cbrt(p1[one]+r)+np.cbrt(p1[one]-r)
    r = np.sqrt(p1[~one]**2-p2[~one])
    n[~one] = a[~one]/3+2*np.cbrt(r)*np.cos(np.arccos(np.clip(p1[~one]/r,-1.,1.))/3)
    return n, a


def improved_3d_root(n,a,iis,iiw,iv,s,rot):
    """Published EARSMko2005a correction, evaluated without 2D cancellation.

    For skew W, V - II_S*II_W/2 = |S*axial(W)|^2. This identity gives exactly
    zero for planar incompressible strain/rotation and avoids cancellation of
    large invariants. Divide numerator/denominator by N powers for stability.
    This is the specified algebraic correction, not an eigenvalue projection.
    """
    axial=np.stack([rot[:,2,1],rot[:,0,2],rot[:,1,0]],axis=1)
    sw=np.einsum('nij,nj->ni',s,axial)
    v_delta=np.sum(sw*sw,axis=1)
    ar=a/n;wr=iiw/n**2
    den=20*(1-.5*ar)-wr*(10+15*ar)+10*ar*wr**2
    correction=n*162*((iv/n**3)**2+v_delta/n**4)/den
    result=n+correction
    if not np.isfinite(result).all() or np.any(den<=0) or np.any(result<=0):
        raise FloatingPointError('Invalid EARSMko2005a 3D root correction')
    return result,correction


def smooth_wall_omega(nu, distance, relative_velocity, normal):
    """Smooth-wall Hellsten omega, molecular shear from resolved wall slip.

    Algebraic zero-shear limit avoids division by zero, without a wall cap.
    """
    slip = np.asarray(relative_velocity)
    tangential = slip-np.sum(slip*normal,axis=-1)[...,None]*normal
    utau = np.sqrt(nu*np.linalg.norm(tangential,axis=-1)/distance)
    dplus = utau*distance/nu
    low = (50/4.3)**2*nu**.7*utau**.3/distance**1.7
    high = (50/8)**2*utau**2/nu
    return np.where(4.3*dplus**.85 < 8, low, high)


class EARSMko2005:
    def __init__(self, *, k_infinity=1e-4,model='EARSMko2005'):
        if not np.isfinite(k_infinity) or k_infinity<=0:
            raise ValueError('EARSM f_mix requires explicit positive k_infinity')
        self.k_infinity=float(k_infinity)
        self.implementation=implementation_id(model);self.model=model

    def evaluate(self,k,omega,distance,grad_u,*,rho=1.,nu=1.5e-5,gradk_dot_gradw=0.,pr_t=.9):
        g=np.asarray(grad_u,dtype=float)
        if g.ndim==2:g=g[None]
        if g.ndim!=3 or g.shape[1:]!=(3,3):raise ValueError('Expected N x 3 x 3 velocity gradient')
        count=len(g)
        k,w,d,rho,nu,cross=[np.broadcast_to(np.asarray(q,dtype=float),(count,)) for q in [k,omega,distance,rho,nu,gradk_dot_gradw]]
        if not all(np.isfinite(q).all() for q in [g,k,w,d,rho,nu,cross]) or np.any(k<0) or any(np.any(q<=0) for q in [w,d,rho,nu]) or not np.isfinite(pr_t) or pr_t<=0:
            raise ValueError('Finite EARSM inputs, k>=0, omega/d/rho/nu/Pr_t>0 required')
        identity=np.eye(3);div=np.trace(g,axis1=1,axis2=2)
        strain=.5*(g+g.transpose(0,2,1))-div[:,None,None]*identity/3
        time=1/(.09*w);s=strain*time[:,None,None];rot=.5*(g-g.transpose(0,2,1))*time[:,None,None]
        r2=rot@rot;iis=np.einsum('nij,nji->n',s,s);iiw=np.trace(r2,axis1=1,axis2=2);iv=np.einsum('nij,nji->n',s,r2)
        n,a=cubic_root(iis,iiw)
        if self.model=='EARSMko2005a':
            n_base=n.copy();n,n_correction=improved_3d_root(n,a,iis,iiw,iv,s,rot)
        q=(5/6)*(n*n-2*iiw)*(2*n*n-iiw)
        b1=-n*(2*n*n-7*iiw)/q;b3=-12*iv/(n*q);b4=-2*(n*n-2*iiw)/q;b6=-6*n/q;b9=6/q
        cmu=-.5*(b1+iiw*b6)
        def times(x,t):return x[:,None,None]*t
        aex=(times(b3,r2-times(iiw/3,identity))+times(b4,s@rot-rot@s)
             +times(b6,s@r2+r2@s-times(iiw,s)-times(2*iv/3,identity))
             +times(b9,rot@s@r2-r2@s@rot))
        # Remove round-off asymmetry/trace only (the mathematical basis is dev).
        aex=.5*(aex+aex.transpose(0,2,1));aex-=times(np.trace(aex,axis1=1,axis2=2)/3,identity)
        nut=cmu*k*time;correction=-times(k,aex)
        tau_per_k=times(2*cmu*time,strain)-aex
        production_per_k=np.einsum('nij,nij->n',tau_per_k,g)-(2/3)*div
        gamma1=np.sqrt(k)/(.09*w*d);gamma2=500*nu/(w*d*d)
        gamma3=20*k/np.maximum(d*d/w*cross,200*self.k_infinity)
        mix=np.tanh(1.5*np.minimum(np.maximum(gamma1,gamma2),gamma3)**4)
        blend=lambda c1,c2:mix*c1+(1-mix)*c2
        beta=blend(.0747,.0828);gamma=blend(.518,.44)
        result=dict(nu_t=nut,f_mix=mix,sigma_k=np.full(count,1.1),sigma_omega=blend(.53,1.),sigma_d=blend(1.,.4),beta=beta,gamma=gamma,
                    production_k=k*production_per_k,production_omega=gamma*w*production_per_k,production_per_k=production_per_k,
                    destruction_k=.09*w*k,destruction_omega=beta*w*w,cross_omega=blend(1.,.4)*np.maximum(cross,0.)/w,
                    alpha_t=nut/pr_t,strain=np.sqrt(2*np.sum(strain*strain,axis=(1,2))),C_mu=cmu,N=n,A3=a,II_S=iis,II_W=iiw,IV=iv,
                    tau_explicit_correction=correction)
        if self.model=='EARSMko2005a':result.update(N_2D=n_base,N_3D_correction=n_correction)
        if not all(np.isfinite(v).all() for v in result.values()) or np.any(nut<0):raise FloatingPointError('Invalid EARSM constitutive state')
        return result
