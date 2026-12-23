"""Fully developed Carreau flow. Symmetry-reduced existing MAC stress.

Prolong a scalar u(y) to all x faces so du/dx=0. Restrict K to that
subspace. The same D and wall gradients, harmonic edge viscosity and
shear-rate function as the 3-D solver are used. Pressure gradient is
prescribed, so this check isolates rheology and the stress operator.
"""
from pathlib import Path
import argparse
import numpy as np
from scipy.optimize import brentq
from scipy.integrate import quad
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
from lica_thermal.vof import PLIC,GeometricVOF
from lica_thermal.vof_flow import ViscousStress
from lica_thermal.rheology import strain_rate,CarreauYasuda
from lica_thermal.runner import atomic_json


def channel(k,n,law,out):
    H=.002 # half-gap [m]
    G=1800. # -dp/dx, Pa/m
    h=2*H/n
    y=(np.arange(n)+.5)*h-H
    def rate(z):
        tau=G*z
        return brentq(lambda s:s*law(s)-tau,0.,1.+tau/law.mu_inf)
    ref=np.array([quad(rate,abs(z),H,epsabs=1.e-12)[0] for z in y])
    g=GeometricVOF(k,(2,n,2),h)
    free=[np.ones_like(a,bool) if d==0 else np.zeros_like(a,bool) for d,a in enumerate(g.areas)]
    stress=ViscousStress(g,free,slip_axes=(0,2))
    m=free[0].size
    P=coo_matrix((np.ones(m),(np.arange(m),np.indices(free[0].shape)[1].ravel())),shape=(m,n)).tocsr()
    rhs=G*h**3*(g.shape[0]-1)*g.shape[2]*np.ones(n)
    u=[np.zeros_like(a) for a in g.areas]
    for i in range(100):
        mu=law(strain_rate(u,g.dx))
        U=spsolve((P.T@stress.stiffness(mu)@P).tocsc(),rhs)
        rel=float(np.max(abs(u[0][1,:,0]-U))/np.max(abs(U)))
        u[0][:]=U[None,:,None]
        if rel<1.e-10:
            break
    else:
        raise AssertionError('Steady channel did not converge')
    error=float(np.linalg.norm(U-ref)/np.linalg.norm(ref))
    row=dict(n=n,n_power=law.n,iterations=i+1,relative_L2=error,
             peak_m_s=float(U.max()),reference_peak_at_centres_m_s=float(ref.max()))
    print(row,flush=True)
    np.savez_compressed(out/f'profile_{n}_{law.n}.npz',y=y,U=U,ref=ref,mu=mu[0,:,0])
    return row


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',type=Path,required=True)
    out=ap.parse_args().out
    out.mkdir(parents=True,exist_ok=False)
    k=PLIC('build/plic_002',2)
    rows=[]
    for exponent in (1.,.52):
        law=CarreauYasuda(.025,.001,.03,exponent)
        data=[channel(k,n,law,out) for n in (16,32,64,128)]
        if (any(a['relative_L2']<=b['relative_L2'] for a,b in zip(data,data[1:]))
                or data[-1]['relative_L2']>.003):
            raise AssertionError('Channel refinement failed')
        rows+=data
    atomic_json(out/'result.json',rows)
