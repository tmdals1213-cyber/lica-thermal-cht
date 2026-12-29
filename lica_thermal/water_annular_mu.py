"""Optional transverse conduction and variable-viscosity annular flow."""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

from .gyroid_exchanger import WATER
from .water_annulus import AnnularSection, _gradient
from .water_cht import WaterLaw


def _stiffness(section, theta, law, inner, outer, freeze):
    """Integrate viscosity times gradient products on the same straight cuts."""
    tri, b = section.tri, section.bore
    block = np.zeros((len(tri), 6, 6))
    # Positive tensor Gauss rule on the triangle, Jacobian (1-x).
    x, w = np.polynomial.legendre.leggauss(3)
    x = (x+1.)/2.
    for xi, wi in zip(x, w):
        for eta, wj in zip(x, w):
            p = np.array([xi, (1.-xi)*eta, (1.-xi)*(1.-eta)])
            basis = np.r_[p*(2.*p-1.), 4.*p*np.roll(p, -1)]
            t = theta[tri] @ basis
            if t.min() < -1.e-10 or t.max() > 1.+1.e-10:
                raise RuntimeError('Quadrature temperature outside wall interval')
            T = outer+(inner-outer)*t if freeze is None else freeze
            mu = law.properties(T)['mu_Pa_s']
            grad = _gradient(b.grad, p)
            weight = .5*wi*wj*(1.-xi)*b.weight*mu
            block += weight[:, None, None]*(grad @ grad.transpose(0, 2, 1))
    return coo_matrix((block.ravel(), (np.repeat(tri, 6, axis=1).ravel(),
                                      np.tile(tri, (1, 6)).ravel())),
                      shape=section.K.shape).tocsr()


def solve(section, inner_K, outer_K, *, law=None, freeze_K=None):
    """Impose wall temperatures and the section's positive mass rate.

    T is axially invariant. There is no viscous heating or axial transport
    of net heat. Only viscosity varies. A supplied freeze_K samples one
    viscosity for the entire section, leaving radial conduction unchanged.
    The original AnnularSection retains its constant-property fields.
    """
    if not isinstance(section, AnnularSection) or section.tri.shape[1] != 6:
        raise ValueError('Expected an annular section with quadratic=True')
    if law is None:
        law = WaterLaw()
    if not isinstance(law, WaterLaw):
        raise ValueError('Expected a water property law')
    for value in (inner_K, outer_K) if freeze_K is None else (inner_K, outer_K, freeze_K):
        if np.ndim(value) or not np.isfinite(value):
            raise ValueError('Expected finite scalar temperatures')
        law.check(value)
    inner, outer = float(inner_K), float(outer_K)
    b = section.bore
    free = np.ones(len(section.u), bool)
    for _, nodes in section.walls.values():
        free[nodes] = False
    theta = np.zeros(len(free))
    theta[section.walls['inner'][1]] = 1.
    K = section.K
    theta[free] = spsolve(K[free][:, free], -(K @ theta)[free])
    if (not np.isfinite(theta).all() or theta.min() < -1.e-10
            or theta.max() > 1.+1.e-10):
        raise RuntimeError('Nodal temperature outside wall interval')
    T = outer+(inner-outer)*theta
    law.check(T)
    reaction = K @ theta
    conductance = reaction[section.walls['inner'][1]].sum()
    if not np.isfinite(conductance) or conductance <= 0.:
        raise RuntimeError('Invalid radial conductance')
    A = _stiffness(section, theta, law, inner, outer, freeze_K)
    # Only the three mid-edge P2 functions have nonzero area integrals.
    mid = section.tri[:, 3:]
    load = np.bincount(mid.ravel(), np.repeat(b.weight/3., 3), minlength=len(free))
    u = np.zeros(len(free))
    u[free] = spsolve(A[free][:, free], load[free])
    rho = WATER['rho_kg_m3']
    volume = b.mass/rho
    if not np.isfinite(u).all() or np.any(u[free] <= 0.):
        raise RuntimeError('Nonpositive free velocity')
    drive = volume/(load @ u)
    u *= drive
    face = np.bincount(b.cell, b.weight*u[mid].mean(axis=1),
                       minlength=b.area.size).reshape(b.area.shape)
    if np.any(face[b.area > 0.] <= 0.) or not np.isfinite(face).all():
        raise RuntimeError('Invalid wet aperture volume flux')
    flux = [np.zeros_like(a[b.phase]) for a in b.g.faces]
    flux[0][:] = face
    force = drive*load-A @ u
    total = drive*b.area.sum()
    walls = {}
    for name, (segments, nodes) in section.walls.items():
        perimeter = float(b.ds[segments].sum())
        shear = float(force[nodes].sum()/perimeter)
        if not shear > 0.:
            raise RuntimeError('Invalid wall drag')
        walls[name] = dict(mean_shear_Pa=shear, drag_fraction=float(force[nodes].sum()/total),
                           heat_W_m=float((inner-outer)*reaction[nodes].sum()),
                           perimeter_m=perimeter)
    defects = dict(mass=float(abs(face.sum()/volume-1.)),
                   force=float(abs(force[free]).max()/(drive*load.max())),
                   work=float(abs(u @ (A @ u)/(drive*volume)-1.)),
                   drag=float(abs(force[~free].sum()/total-1.)),
                   heat=float(abs(reaction[~free].sum()/conductance)),
                   thermal=float(abs(reaction[free]).max()/conductance),
                   conduction=float(abs(theta @ reaction/conductance-1.)))
    if (not np.isfinite([*defects.values(), drive, *u]).all() or drive <= 0.
            or max(defects.values()) > 1.e-9):
        raise RuntimeError(f'Annular balance failed {defects}')
    return dict(temperature_K=T, velocity_m_s=u, volume_flux_m3_s=flux,
                gradient_Pa_m=float(drive), conductance_W_mK=float(conductance),
                walls=walls, defects=defects)
