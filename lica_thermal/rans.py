"""Common kinematic turbulent-stress contract for future LICA momentum coupling.

tau = -<u'u'> + 2 k I/3, in m2/s2, enters momentum as +div(tau).
The isotropic part is absorbed in modified incompressible pressure.
SST and EARSMko2005 have independent constitutive and scale equations.
"""
from dataclasses import dataclass
import numpy as np
from .turbulence import SST2003m
from .earsm import EARSM_MODELS


@dataclass
class StressState:
    nu_implicit: np.ndarray
    tau: np.ndarray
    tau_explicit_correction: np.ndarray
    production_raw: np.ndarray
    reynolds_covariance: np.ndarray
    minimum_covariance_eigenvalue: np.ndarray
    scalars: dict


class RANSClosure:
    def __init__(self, model='SST-2003m', *, k_infinity=1e-4):
        if model in EARSM_MODELS:
            from .earsm import EARSMko2005
            self.kernel=EARSMko2005(k_infinity=k_infinity,model=model)
        elif model == 'SST-2003m':
            self.kernel=SST2003m()
        else:
            raise ValueError('Unknown explicitly versioned turbulence model')
        self.name=model

    def evaluate(self,k,omega,distance,grad_u,**kwargs):
        gradients=np.asarray(grad_u,dtype=float)
        if gradients.ndim==2:gradients=gradients[None]
        scalars=self.kernel.evaluate(k,omega,distance,gradients,**kwargs)
        strain=.5*(gradients+np.swapaxes(gradients,1,2))
        dev=strain-np.trace(strain,axis1=1,axis2=2)[:,None,None]/3*np.eye(3)
        linear=2*scalars['nu_t'][:,None,None]*dev
        correction=scalars.get('tau_explicit_correction',np.zeros_like(linear))
        tau=linear+correction
        covariance=(2/3)*np.broadcast_to(k,(len(gradients),))[:,None,None]*np.eye(3)-tau
        production=np.einsum('nij,nij->n',tau,gradients)
        if self.name in EARSM_MODELS:production=scalars['production_k']
        return StressState(scalars['nu_t'],tau,correction,production,
                           covariance,np.linalg.eigvalsh(covariance)[:,0],scalars)


def validate_stress(state):
    """Audit, don't silently clip anisotropy or relabel a nonlinear model."""
    tau=state.tau
    scale=max(float(np.max(np.abs(tau))),1e-30)
    if not np.isfinite(tau).all() or np.max(abs(tau-np.swapaxes(tau,1,2)))>1e-12*scale:
        raise ValueError('Nonfinite or asymmetric turbulent stress')
    if np.max(abs(np.trace(tau,axis1=1,axis2=2)))>1e-12*scale:
        raise ValueError('Isotropic stress must be handled by modified pressure exactly once')
    return {'minimum_covariance_eigenvalue_m2_s2':float(state.minimum_covariance_eigenvalue.min()),
            'nonrealizable_cells':int(np.count_nonzero(state.minimum_covariance_eigenvalue < -1e-12*scale))}
