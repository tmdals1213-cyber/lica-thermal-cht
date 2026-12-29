"""Co-current laminar annuli with axial advection and a conducting sleeve.

Density, heat capacity and water conductivity are constant. Viscosity can
vary with each stream's mixed temperature, uniformly over its cross-section.
Each mass rate is constant in x. Axial conduction and dissipation are omitted.
"""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu

from .gyroid_exchanger import MU, WATER
from .water_annulus import AnnularSection
from .water_cht import WaterLaw
from .water_cylwall import _join, _solid

_CP = WATER['cp_J_kgK']
_RHO = WATER['rho_kg_m3']
_BASE = 1.e-4  # kg/s, only for normalizing the developed velocity


def _transport(section):
    """Consistent P2 transport matrix per unit heat capacity rate."""
    # u N_i N_j has degree six. A 4 x 4 Gauss rule integrates the
    # collapsed triangle including its linear Jacobian.
    x, w = np.polynomial.legendre.leggauss(4)
    tri = section.tri
    tensor = np.zeros((6, 6, 6))
    for a, wa in zip((1.+x)/2., w):
        for b, wb in zip((1.+x)/2., w):
            p = np.array([a, (1.-a)*b, (1.-a)*(1.-b)])
            n = np.r_[p*(2.*p-1.), 4.*p*np.roll(p, -1)]
            tensor += .5*wa*wb*(1.-a)*np.einsum('i,j,k->ijk', n, n, n)
    values = np.einsum('ek,ijk->eij', section.u[tri], tensor)
    values *= (section.bore.weight*_RHO/_BASE)[:, None, None]
    mat = coo_matrix((values.ravel(), (np.repeat(tri, 6, axis=1).ravel(),
                                       np.tile(tri, (1, 6)).ravel())),
                     shape=section.K.shape).tocsr()
    if not np.allclose(np.asarray(mat.sum(axis=0)).ravel(), section.mix,
                       rtol=1.e-11, atol=1.e-15):
        raise RuntimeError('Face and transport integrations disagree')
    return mat


def _lift(matrix, ids, size):
    a = matrix.tocoo()
    return coo_matrix((a.data, (ids[a.row], ids[a.col])), shape=(size, size)).tocsr()


def _pair(values, name):
    v = np.asarray(values, float)
    if v.shape != (2,) or not np.isfinite(v).all() or v.min() <= 0.:
        raise ValueError(f'Expected two positive finite values for {name}')
    return v


class AxialWall:
    """Quadratic cut sections joined with the same edge checks as water_cylwall."""

    def __init__(self, *, radii_m, spacing_m, solid_k_W_mK, shift_cells=(0., 0.)):
        r, shift = np.asarray(radii_m, float), np.asarray(shift_cells, float)
        if (r.shape != (4,) or shift.shape != (2,) or abs(shift).max() > .5
                or not np.isfinite(np.r_[r, shift]).all() or r[0] <= 0.
                or any(np.ndim(v) or not np.isfinite(v) or v <= 0.
                       for v in (spacing_m, solid_k_W_mK))
                or np.diff(r).min() <= np.sqrt(2.)*spacing_m):
            raise ValueError('Expected positive properties and resolved concentric layers')
        self.streams = [AnnularSection(inner_m=r[j], outer_m=r[j+1], spacing_m=spacing_m,
                                        mass_kg_s=_BASE, shift_cells=shift, quadratic=True)
                        for j in (0, 2)]
        self.solid = _solid(r[1], r[2], spacing_m, shift, solid_k_W_mK)
        layers = (self.streams[0], self.solid, self.streams[1])
        ids = [np.arange(len(layers[0].points))]
        size = len(ids[0])
        for a, b in zip(layers, layers[1:]):
            left, right, *_ = _join(a, b, spacing_m)
            index = np.full(len(b.points), -1, int)
            index[right] = ids[-1][left]
            unknown = index < 0
            index[unknown] = size+np.arange(unknown.sum())
            ids.append(index)
            size += unknown.sum()
        self.K = sum(_lift(layer.K, idx, size) for layer, idx in zip(layers, ids))
        self.solid_ids = ids[1]
        self.fluid_ids = (ids[0], ids[2])
        self.B = [_lift(_transport(s), idx, size) for s, idx in zip(self.streams, self.fluid_ids)]
        self.drive = np.array([s.momentum['gradient_Pa_m']/(_BASE*MU) for s in self.streams])
        self.law = WaterLaw()

    def _march(self, rates, length, steps):
        """Dimensionless solution for unit inlet contrast. No artificial h."""
        capacity = rates*_CP
        scale = capacity.min()
        dx = length/steps
        adv = sum(c*b for c, b in zip(capacity, self.B))
        march = splu((adv+dx*self.K).tocsc())
        theta = np.zeros(self.K.shape[0])
        theta[self.fluid_ids[0]] = 1.
        # The inlet solid interior has zero advective weight.
        bulk = np.empty((steps+1, 2))
        bulk[0] = [1., 0.]
        q = np.empty((steps, 2))
        left, right = [self.solid.walls[k][1] for k in ('inner', 'outer')]
        errors = dict(equations=0., paired=0., step_energy=0.)
        excursion, worst_step = 0., 0
        for i in range(steps):
            t = march.solve(adv @ theta)
            if not np.isfinite(t).all():
                raise RuntimeError('Nonfinite axial solution')
            outside = max(t.max()-1., -t.min())
            if outside > excursion:
                excursion, worst_step = outside, i+1
            bulk[i+1] = [s.mix @ t[idx] for s, idx in zip(self.streams, self.fluid_ids)]
            reaction = self.solid.K @ t[self.solid_ids]
            q[i] = [reaction[left].sum(), -reaction[right].sum()]
            residual = adv @ (t-theta)+dx*(self.K @ t)
            errors['equations'] = max(errors['equations'], abs(residual).max()/scale)
            errors['paired'] = max(errors['paired'], sum(abs(residual[self.solid_ids[j]]).sum()
                                                          for j in (left, right))/scale)
            exchange = (bulk[i]-bulk[i+1])*capacity*[1., -1.]
            errors['step_energy'] = max(errors['step_energy'], abs(exchange-q[i]*dx).max()/scale)
            theta = t
        heat = dx*q.sum(axis=0)
        totals = (bulk[0]-bulk[-1])*capacity*[1., -1.]
        errors['integral'] = float(np.ptp(np.r_[totals, heat])/scale)
        if (not np.isfinite(bulk).all() or not np.isfinite(q).all()
                or np.min(bulk[:, 0]-bulk[:, 1]) < -1.e-10 or q.min()*dx < -1.e-10*scale
                or np.max(np.diff(bulk, axis=0)*[1., -1.]) > 1.e-10):
            raise RuntimeError('Unexpected heat reversal, check axial resolution')
        if not np.isfinite(list(errors.values())).all() or max(errors.values()) > 1.e-9:
            raise RuntimeError(f'Inconsistent energy transfer {errors}')
        return bulk, q, heat, theta, float(excursion), worst_step, errors

    def solve(self, *, length_m, steps, inlet_K, mass_kg_s=None, drop_Pa=None,
              freeze_K=None, max_iterations=30):
        """Prescribe either two mass rates or two positive pressure drops.

        Heat is positive from the inner stream into the outer stream.
        Profiles follow increasing axial position. Each interface reaction
        is evaluated at the downstream end of the corresponding step.
        """
        if ((mass_kg_s is None) == (drop_Pa is None) or np.ndim(length_m)
                or not np.isfinite(length_m) or length_m <= 0.
                or type(steps) is not int or steps < 1
                or type(max_iterations) is not int or max_iterations < 1
                or (freeze_K is not None and np.ndim(freeze_K))):
            raise ValueError('Specify positive dimensions, iteration limit and one control pair')
        inlet = self.law.check(_pair(inlet_K, 'inlet temperatures'))
        frozen = None if freeze_K is None else float(self.law.properties(freeze_K)['mu_Pa_s'])
        mu0 = self.law.properties(inlet)['mu_Pa_s'] if frozen is None else frozen
        target = None if drop_Pa is None else _pair(drop_Pa, 'pressure drops')
        rates = (_pair(mass_kg_s, 'mass rates') if target is None
                 else target/(length_m*self.drive*mu0))
        delta = inlet[0]-inlet[1]
        history = []
        for iteration in range(max_iterations):
            rates = _pair(rates, 'trial mass rates')
            flux = [[a*(m/_BASE) for a in s.flux] for m, s in zip(rates, self.streams)]
            mass_error = 0.
            for m, (x, y, z) in zip(rates, flux):
                if (not np.isfinite(x).all() or np.any(x < 0.) or y.any() or z.any()
                        or not np.array_equal(x[0], x[-1])):
                    raise RuntimeError('Invalid face transport')
                mass_error = max(mass_error, abs(_RHO*x[0].sum()/m-1.))
            if mass_error > 1.e-10:
                raise RuntimeError('Inconsistent face mass')
            bulk, q, heat, t, excursion, where, defects = self._march(rates, length_m, steps)
            if abs(delta)*excursion > 1.e-9:
                raise RuntimeError(f'Nodal temperature outside inlet range by '
                                   f'{abs(delta)*excursion:.7g} K at step {where}, '
                                   'refine the transverse cut')
            bulk_K = inlet[1]+delta*bulk
            bulk_K[0] = inlet
            if frozen is None:
                mu = self.law.properties(bulk_K)['mu_Pa_s']
            else:
                mu = np.full_like(bulk_K, frozen)
            drops = length_m*self.drive*rates*((mu[1:]+mu[:-1])*.5).mean(axis=0)
            if not np.isfinite(drops).all() or drops.min() <= 0.:
                raise RuntimeError('Invalid pressure loss')
            error = 0. if target is None else float(np.max(abs(drops/target-1.)))
            defects['mass'] = float(mass_error)
            history.append(dict(relative_pressure_error=error, rates_kg_s=rates.tolist(),
                                max_balance_defect=float(max(defects.values()))))
            if error <= 1.e-9:
                break
            rates = rates*(target/drops)
        else:
            raise RuntimeError(f'Pressure feedback failed after {max_iterations} iterations, '
                               f'relative residual {error:.6g}')
        return dict(x_m=np.linspace(0., length_m, steps+1), bulk_K=bulk_K, mu_Pa_s=mu,
                    mass_kg_s=rates.copy(), drop_Pa=drops, heat_W=float(delta*heat[0]),
                    wall_heat_W=delta*heat, interface_W_m=delta*q, volume_flux_m3_s=flux,
                    outlet_K=inlet[1]+delta*t, outlet_ids=tuple(i.copy() for i in self.fluid_ids),
                    solid_ids=self.solid_ids.copy(),
                    velocity_m_s=[s.u*(m/_BASE) for s, m in zip(self.streams, rates)],
                    nodal_excursion_K=float(abs(delta)*excursion),
                    defects=defects, history=history)
