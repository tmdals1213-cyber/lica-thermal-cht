"""Developed axial Stokes flow on an extruded ComponentCut water section."""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

from .gyroid_exchanger import WATER
from .water_cht import WaterLaw, solve as energy


def _cross(a, b):
    return a[..., 0]*b[..., 1]-a[..., 1]*b[..., 0]


def _mesh(field, edges):
    """Clip the two axial face triangles used by ComponentCut, sharing edge roots."""
    ids, points, free, cells, elements = {}, [], [], [], []
    xy = np.stack(np.meshgrid(*edges, indexing='ij'), axis=-1).reshape(-1, 2)
    ny, nz = np.array(field.shape)-1
    f = field.ravel()

    def vertex(i, j):
        if f[i] == 0.:
            j = i
        if f[j] == 0.:
            i = j
        key = min(i, j), max(i, j)
        if key not in ids:
            ids[key] = len(points)
            t = f[i]/(f[i]-f[j]) if i != j else 0.
            points.append(xy[i]+t*(xy[j]-xy[i]))
            free.append(i == j and f[i] > 0.)
        return ids[key]

    for y in range(ny):
        for z in range(nz):
            a = y*(nz+1)+z
            b = a+nz+1
            for tri in ((a, b, b+1), (a, b+1, a+1)):
                polygon = []
                for i, j in zip(tri, tri[1:]+tri[:1]):
                    if f[i] > 0.:
                        polygon.append(vertex(i, i))
                    if (f[i] > 0.) != (f[j] > 0.):
                        polygon.append(vertex(i, j))
                v = list(dict.fromkeys(polygon))
                if len(v) == 4:
                    # Choose the diagonal maximizing the smaller triangle quality.
                    p = np.array([points[i] for i in v])
                    e = np.roll(p, -1, axis=0)-p
                    d = np.roll(e, -1, axis=0)
                    q = _cross(e, d)/np.sum(e*e+d*d+(e+d)**2, axis=1)
                    if min(q[1::2]) > min(q[::2]):
                        v = v[1:]+v[:1]
                for k in range(1, len(v)-1):
                    elements.append((v[0], v[k], v[k+1]))
                    cells.append(y*nz+z)
    return np.array(points), np.array(free), np.array(elements), np.array(cells)


class DevelopedBore:
    """Only for straight, enclosed extrusions. Constant density, zero transverse flow."""

    def __init__(self, g, phase, mass_kg_s):
        if (phase not in (1, 2) or not np.isfinite(mass_kg_s) or mass_kg_s <= 0.
                or not np.isfinite(g.h) or g.h <= 0.):
            raise ValueError('Require a water phase, positive spacing and positive mass rate')
        f = g.node_field[phase-1]
        if (not np.isfinite(f).all() or not np.all(f == f[0])
                or not np.any(f > 0.) or np.any(f[:, [0, -1], :] >= 0.)
                or np.any(f[:, :, [0, -1]] >= 0.)):
            raise ValueError('Require an enclosed extruded passage with a wet interior')
        self.g, self.phase, self.mass = g, phase, float(mass_kg_s)
        self.length = g.h*g.shape[0]
        # Remove only roundoff at nominal wall nodes. Retain resolved small cuts.
        section = f[0].copy()
        scale = max(np.max(abs(np.diff(section, axis=i))) for i in (0, 1))
        section[abs(section) <= 32.*np.finfo(float).eps*scale] = 0.
        if not np.any(section > 0.):
            raise ValueError('Unresolved wet interior')
        self.points, self.free, self.tri, self.cell = _mesh(section, g.edges[1:])
        p = self.points[self.tri]
        twice = _cross(p[:, 1]-p[:, 0], p[:, 2]-p[:, 0])
        if not np.all(twice > 256.*np.finfo(float).eps*g.h**2):
            raise ValueError('Unresolved cut triangle, change grid or shift')
        self.weight = twice/2.
        e = np.roll(p, 1, axis=1)-np.roll(p, -1, axis=1)
        self.grad = np.stack([-e[:, :, 1], e[:, :, 0]], axis=2)/twice[:, None, None]
        size = len(self.points)
        self.M = coo_matrix((np.repeat(self.weight/3., 3),
                             (np.repeat(self.cell, 3), self.tri.ravel())),
                            shape=(int(np.prod(g.shape[1:])), size)).tocsr()
        self.load = np.asarray(self.M.sum(axis=0)).ravel()
        self.area = np.asarray(self.M.sum(axis=1)).reshape(g.shape[1:])
        for actual in (g.faces[0][phase], g.volume[phase]/g.h):
            if (not np.array_equal(actual > 0., np.broadcast_to(self.area > 0., actual.shape))
                    or not np.allclose(actual, self.area, atol=2.e-12*g.h**2, rtol=0.)):
                raise ValueError('Section disagrees with cut geometry')
        edges = np.stack([self.tri, np.roll(self.tri, -1, axis=1)], axis=-1).reshape(-1, 2)
        _, first, count = np.unique(np.sort(edges, axis=1), axis=0, return_index=True,
                                    return_counts=True)
        wall = first[count == 1]
        if (np.any(count > 2) or not len(wall) or self.free[edges[wall]].any()
                or not np.array_equal(np.unique(edges[wall]), np.flatnonzero(~self.free))):
            raise ValueError('Invalid wall topology')
        self.owners = wall//3
        ends = self.points[edges[wall]]
        d = ends[:, 1]-ends[:, 0]
        self.ds = np.linalg.norm(d, axis=1)
        self.inward = np.stack([-d[:, 1], d[:, 0]], axis=1)/self.ds[:, None]
        patches = g.patches
        wall_area = patches['area'][patches['phase'] == phase].sum()
        if not np.isclose(self.ds.sum()*self.length, wall_area, rtol=1.e-10, atol=0.):
            raise ValueError('Wall measure disagrees with cut patches')

    def _viscosity(self, mu):
        a = np.broadcast_to(np.asarray(mu, float), self.area.shape).ravel()[self.cell]
        if not np.isfinite(a).all() or np.any(a <= 0.):
            raise ValueError('Require positive finite dynamic viscosity on wet cells')
        return a

    def stiffness(self, mu):
        local = self.grad @ self.grad.transpose(0, 2, 1)
        local *= (self._viscosity(mu)*self.weight)[:, None, None]
        return coo_matrix((local.ravel(), (np.repeat(self.tri, 3, axis=1).ravel(),
                                          np.tile(self.tri, (1, 3)).ravel())),
                          shape=(len(self.free),)*2).tocsr()

    def wall_shear(self, u, mu):
        """Axial stress along the inward normal on each cut segment, in Pa."""
        grad = np.einsum('ij,ijk->ik', u[self.tri], self.grad)[self.owners]
        return self._viscosity(mu)[self.owners]*np.sum(grad*self.inward, axis=1)

    def solve(self, mu):
        """Return nodal speeds, local +x aperture fluxes, pressure and diagnostics."""
        K, free = self.stiffness(mu), self.free
        u = np.zeros(len(free))
        u[free] = spsolve(K[free][:, free], self.load[free])
        rho = WATER['rho_kg_m3']
        drive = self.mass/(rho*(self.load @ u))
        u *= drive
        flux = [np.zeros_like(a[self.phase]) for a in self.g.faces]
        flux[0][:] = (self.M @ u).reshape(self.area.shape)
        if (not np.all(np.isfinite(u)) or not drive > 0. or np.any(u[free] <= 0.)
                or np.any(flux[0][0][self.area > 0.] <= 0.)):
            raise RuntimeError('Invalid developed velocity or flux')
        force = K @ u
        residual = drive*self.load-force
        reaction = residual[~free].sum()
        shear = self.wall_shear(u, mu)
        defects = dict(force=float(abs(residual[free]).max()/(drive*self.load.max())),
                       mass=float(abs(flux[0].sum(axis=(1, 2))*rho/self.mass-1.).max()),
                       work=float(abs((u @ force)*rho/(drive*self.mass)-1.)),
                       reaction=float(abs(reaction/(drive*self.area.sum())-1.)))
        if not np.isfinite([*defects.values(), *shear]).all() or max(defects.values()) > 1.e-9:
            raise RuntimeError('Imbalanced developed solution')
        p = drive*(self.length-self.g.centres[0])
        return u, flux, p, dict(gradient_Pa_m=float(drive), drop_Pa=float(drive*self.length),
                                shear_Pa=float(shear @ self.ds/self.ds.sum()),
                                reaction_N_m=float(reaction), defects=defects)


def solve_exchange(g, hot_K, cold_K, mass_kg_s, *, law=None, maxiter=40):
    """Feed axial-mean local viscosity back into the developed section equations."""
    law = WaterLaw() if law is None else law
    if (not isinstance(law, WaterLaw) or np.shape(mass_kg_s) != (2,) or not hot_K > cold_K
            or type(maxiter) is not int or maxiter < 1):
        raise ValueError('Require ordered inlets, two rates and a water law')
    ducts = [DevelopedBore(g, p, rate) for p, rate in enumerate(mass_kg_s, 1)]
    mu = [np.full_like(d.area, law.properties(T)['mu_Pa_s'])
          for d, T in zip(ducts, (hot_K, cold_K))]
    history = []
    for iteration in range(1, maxiter+1):
        flows = [d.solve(m) for d, m in zip(ducts, mu)]
        T, result = energy(g, flows[0][1], flows[1][1], hot_K, cold_K, law=law,
                           start_at_inlets=True)
        change = residual = mismatch = 0.
        for p, (d, name) in enumerate(zip(ducts, ('hot', 'cold')), 1):
            wet = d.area > 0.
            updated = law.properties(T[p][:, wet])['mu_Pa_s'].mean(axis=0)
            change = max(change, float(abs(updated/mu[p-1][wet]-1.).max()))
            mu[p-1][wet] = updated
            force = (d.stiffness(mu[p-1]) @ flows[p-1][0])[d.free]
            load = d.load[d.free]*flows[p-1][3]['gradient_Pa_m']
            residual = max(residual, float(abs(force-load).max()/load.max()))
            for port in ('inlet_kg_s', 'outlet_kg_s'):
                mismatch = max(mismatch, abs(result['streams'][name][port]/d.mass-1.))
        if mismatch > 1.e-9:
            raise RuntimeError('Energy and flow port rates differ')
        history.append(dict(iteration=iteration, mu_change=change, refreshed_force=residual,
                            drops_Pa=[r[3]['drop_Pa'] for r in flows], mass_defect=mismatch,
                            heat_W=result['heat_transfer_W'], heat_defect=result['relative_heat_balance'],
                            interface_defect=result['relative_interface_balance'],
                            thermal_residual=result['scaled_thermal_residual']))
        if max(change, residual) <= 1.e-8:
            result.update(model='Developed extruded bores with axial mean mu(T)',
                          momentum_feedback=True, density_feedback=False, coupling_history=history)
            return T, flows, result
    raise RuntimeError('Developed coupling limit, mu change %.6g, force defect %.6g' %
                       (change, residual))
