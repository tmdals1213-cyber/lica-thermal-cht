"""Independent stationary balance audit of a homogeneous native channel.

This reconstructs the final spatial equations, not the linear-solver residual
or the change per timestep. Its wall-normal reduction requires a separately
recorded homogeneity/transverse-velocity check from the full native arrays.
"""
import numpy as np


def equation_residual(field, conductance, widths, source, loss, wall_g, wall_value):
    """Cellwise |A f - b|/(|diag(A) f|+|offdiag(A) f|+|b|)."""
    f=np.asarray(field);g=np.asarray(conductance)
    diagonal=np.asarray(loss)*widths
    diagonal=diagonal.copy();diagonal[:-1]+=g;diagonal[1:]+=g
    diagonal[0]+=wall_g[0];diagonal[-1]+=wall_g[1]
    rhs=np.asarray(source)*widths
    rhs=rhs.copy();rhs[0]+=wall_g[0]*wall_value[0];rhs[-1]+=wall_g[1]*wall_value[1]
    residual=diagonal*f-rhs
    residual[:-1]-=g*f[1:];residual[1:]-=g*f[:-1]
    scale=abs(diagonal*f)+abs(rhs)
    scale[:-1]+=abs(g*f[1:]);scale[1:]+=abs(g*f[:-1])
    return float(np.max(abs(residual)/np.maximum(scale,1e-30)))


def audit_channel(edges, profile, closure, nu, acceleration, symmetry):
    y,u,k,omega,nut=np.asarray(profile).T
    dy=np.diff(edges);centres=.5*(edges[1:]+edges[:-1]);ny=len(dy)
    if closure.shape!=(ny,14) or not np.allclose(y,centres,rtol=1e-12,atol=1e-15):
        raise ValueError('Native profile/closure coordinates do not match the mesh')
    if not np.isfinite(profile).all() or not np.isfinite(closure).all() or np.any(k<=0) or np.any(omega<=0):
        raise ValueError('Nonfinite/nonpositive native RANS data')
    if np.max(symmetry)>1e-8:
        raise ValueError('Wall-normal residual reduction requires homogeneous, unidirectional flow')
    wall_g=nu/(.5*dy[[0,-1]])
    # The original NUTINTERPOL uses distance-weighted arithmetic interpolation.
    nu_face=nu+(dy[1:]*nut[:-1]+dy[:-1]*nut[1:])/(dy[:-1]+dy[1:])
    momentum_g=nu_face/np.diff(y)
    residuals={'momentum':equation_residual(u,momentum_g,dy,np.full(ny,acceleration),np.zeros(ny),wall_g,[0,0])}
    for name,field,sigma,source,loss,wall_value in (
        ('k',k,closure[:,3],closure[:,7],.09*omega,[0,0]),
        ('omega',omega,closure[:,4],closure[:,8]+np.maximum(closure[:,11],0),
         closure[:,5]*omega+np.maximum(-closure[:,11],0)/omega,60*nu/(.075*(.5*dy[[0,-1]])**2))):
        diff=nu+sigma*nut
        g=1/(.5*dy[:-1]/diff[:-1]+.5*dy[1:]/diff[1:])
        residuals[name]=equation_residual(field,g,dy,source,loss,wall_g,wall_value)
    height=edges[-1]-edges[0];target=acceleration*height/2
    wall_error=np.abs(wall_g*u[[0,-1]]/target-1)
    stress=momentum_g*np.diff(u)
    exact=acceleration*(.5*(edges[0]+edges[-1])-edges[1:-1])
    stress_error=float(np.max(abs(stress-exact))/target)
    return {'scaled_equation_residuals':residuals,
        'wall_shear_relative_errors':wall_error.tolist(),
        'total_shear_profile_relative_error':stress_error,
        'homogeneity_relative_defect':float(symmetry[0]),
        'transverse_velocity_over_friction_velocity':float(symmetry[1]),
        'normalization':'max cell |A f-b|/(|diag(A)f|+|offdiag(A)f|+|b|), final stationary spatial equations',
        'passed':max(residuals.values())<1e-7 and max(wall_error)<1e-6 and stress_error<1e-6}
