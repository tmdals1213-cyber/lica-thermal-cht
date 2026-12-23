"""Conservative initialization for the single-temperature air/water VOF state.

Only use this when separate phase temperatures are prescribed as initial
data. Never re-average a restart or alter a reconstructed alpha to remove
a small film. Specific heats are constant, as in VentedPhaseChange.
"""
import numpy as np
from .vof_phase import ThermoState


def _field(value, shape, label):
    x=np.asarray(value,dtype=float)
    if (x.ndim and x.shape!=shape) or not np.isfinite(x).all():
        raise ValueError('Expected finite scalar or cell field for '+label)
    return x


def sensible_temperature(alpha, liquid_K, gas_K, fluid, thermal):
    """One T with the same sensible energy as the two input temperatures."""
    a=np.asarray(alpha,dtype=float)
    if not np.isfinite(a).all() or np.any((a<0.)|(a>1.)):
        raise ValueError('Invalid initial liquid volume fraction')
    tl=_field(liquid_K,a.shape,'liquid temperature')
    tg=_field(gas_K,a.shape,'gas temperature')
    if np.any(tl<=0.) or np.any(tg<=0.):
        raise ValueError('Expected positive absolute phase temperatures')
    props=[fluid.rho_l,fluid.rho_g,thermal.cp_l,thermal.cp_g]
    if not np.isfinite(props).all() or min(props)<=0.:
        raise ValueError('Positive finite densities and heat capacities required')
    cl=a*(fluid.rho_l*thermal.cp_l)
    cg=(1.-a)*(fluid.rho_g*thermal.cp_g)
    c=cl+cg
    if not np.isfinite(c).all() or np.any(c<=0.):
        raise ValueError('Invalid volumetric heat capacity')
    # Reference the dominant phase to preserve the pure endpoints exactly.
    return np.where(cl>=cg,tl+(tg-tl)*(cg/c),tg+(tl-tg)*(cl/c))


def initial_state(solver,alpha,liquid_K,gas_K,*,vapor=None):
    """Initialize a quiescent vented solver, with vapor given as mass fraction.

    Dry and liquid-only cells retain an inert initial vapor fraction. The
    default composition is that of the reservoir, even if gas_K differs.
    """
    a=np.array(alpha,dtype=float,copy=True)
    g=solver.g
    if a.shape!=g.shape or np.any(a[~g.active]!=0.):
        raise ValueError('Expected liquid fractions on open cells of this grid')
    if np.any(a[:,-1,:]>64*np.finfo(float).eps):
        raise ValueError('Liquid at the high-y gas vent')
    t=sensible_temperature(a,liquid_K,gas_K,solver.fluid,solver.prop)
    v=_field(solver.inlet if vapor is None else vapor,a.shape,'vapor mass fraction')
    if np.any((v<0.)|(v>1.)):
        raise ValueError('Vapor mass fraction outside [0,1]')
    return ThermoState(a,solver.flow.zeros(),solver.flow.zeros(),t,
                       np.broadcast_to(v,a.shape).copy())
