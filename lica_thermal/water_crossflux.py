"""Conservative transverse flux recovery between two axial velocity profiles.

This is a kinematic reconstruction on extruded annular cuts. It has no
transverse momentum equation. The optional scalar test omits diffusion.
"""
import numpy as np
from scipy.sparse import bmat, coo_matrix, diags
from scipy.sparse.linalg import splu, spsolve

from .gyroid_exchanger import WATER
from .water_annular_mu import solve as profile
from .water_annulus import AnnularSection


class CrossFlux:
    """Minimum L2 transverse field using RT0 edge fluxes and one constraint per triangle."""

    def __init__(self, section):
        if not isinstance(section, AnnularSection) or section.tri.shape[1] != 6:
            raise ValueError('Expected a quadratic annular cut')
        self.section = section
        b = section.bore
        self.volume = b.mass/WATER['rho_kg_m3']
        self.wet = b.area > 0.
        self.n = len(b.tri)
        # Edges opposite vertex i, traversed counterclockwise. The first
        # owner defines the positive normal of each interior edge.
        edges = b.tri[:, [[1, 2], [2, 0], [0, 1]]].reshape(-1, 2)
        _, first, inverse, counts = np.unique(np.sort(edges, axis=1), axis=0,
                                              return_index=True, return_inverse=True,
                                              return_counts=True)
        if np.any(counts > 2) or not np.array_equal(first[counts == 1]//3, b.owners):
            raise ValueError('Invalid cut connectivity')
        internal = counts == 2
        number = np.cumsum(internal)-1
        inv = inverse.ravel()
        slots = np.flatnonzero(internal[inv])
        self.rows = slots//3
        self.cols = number[inv[slots]]
        self.sign = np.where(slots == first[inv[slots]], 1., -1.)
        size = int(internal.sum())
        self.B = coo_matrix((self.sign, (self.rows, self.cols)), shape=(self.n, size)).tocsr()
        self.slots = slots
        # RT0 basis (x-p_i)/(2 area) has unit integrated outward flux
        # on edge i. Edge midpoint quadrature integrates products exactly.
        p = b.points[b.tri]
        self.centres = p.mean(axis=1)
        self.basis = (self.centres[:, None, :]-p)/(2.*b.weight[:, None, None])
        gram = np.zeros((self.n, 3, 3))
        for j in range(3):
            mid = .5*(p[:, (j+1) % 3]+p[:, (j+2) % 3])
            d = mid[:, None, :]-p
            gram += (d @ d.transpose(0, 2, 1))/(12.*b.weight[:, None, None])
        transform = coo_matrix((self.sign, (slots, self.cols)), shape=(3*self.n, size)).tocsr()
        idx = np.arange(3*self.n).reshape(-1, 3)
        M = coo_matrix((gram.ravel(), (np.repeat(idx, 3, axis=1).ravel(),
                                      np.tile(idx, (1, 3)).ravel())), shape=(3*self.n,)*2)
        self.M = (transform.T @ M.tocsr() @ transform).tocsr()
        # Remove only the redundant divergence constraint, then check it too.
        self.keep = np.arange(self.n) != np.argmax(b.weight)
        self.D = self.B[self.keep]
        self.lu = splu(bmat([[self.M, self.D.T], [self.D, None]], format='csc'))
        # Interior triangle edges crossing Cartesian cell boundaries.
        owners = np.empty((2, size), int)
        owners[(self.sign < 0.).astype(int), self.cols] = self.rows
        ij = np.stack(np.unravel_index(b.cell[owners], b.area.shape), axis=-1)
        step = ij[1]-ij[0]
        if np.any(abs(step).sum(axis=1) > 1):
            raise ValueError('Nonadjacent triangle owners')
        self.faces = []
        for axis in range(2):
            select = np.flatnonzero(step[:, axis])
            pos = tuple(np.maximum(ij[0, select], ij[1, select]).T)
            open_area = b.g.faces[axis+1][b.phase, 0]
            used = np.zeros_like(open_area, bool)
            used[pos] = True
            if not np.array_equal(used, open_area > 0.):
                raise ValueError('Projected edges disagree with transverse apertures')
            self.faces.append((select, pos, step[select, axis], used.shape))

    def axial(self, u):
        """Integrate the quadratic velocity on every triangle, then every aperture."""
        s = self.section
        u = np.asarray(u, float)
        if (u.shape != s.u.shape or not np.isfinite(u).all()
                or any(u[nodes].any() for _, nodes in s.walls.values())):
            raise ValueError('Expected a finite no-slip quadratic velocity')
        q = s.bore.weight*u[s.tri[:, 3:]].mean(axis=1)
        if (not np.isfinite(q).all() or q.min() <= 0.
                or abs(q.sum()/self.volume-1.) > 1.e-12):
            raise ValueError('Incompatible axial mass or backflow')
        cells = np.bincount(s.bore.cell, q, minlength=self.wet.size).reshape(self.wet.shape)
        return q, cells

    def between(self, upstream, downstream, dx_m):
        """Return integrated transverse face rates and a slab-average velocity."""
        if np.ndim(dx_m) or not np.isfinite(dx_m) or dx_m <= 0.:
            raise ValueError('Expected positive axial spacing')
        q0, x0 = self.axial(upstream)
        q1, x1 = self.axial(downstream)
        rhs = (q0-q1)/self.volume
        m = self.M.shape[0]
        z = self.lu.solve(np.r_[np.zeros(m), rhs[self.keep]])
        # A small absolute error can dominate a sliver's entire throughput.
        # Reuse the factorization for one residual correction, keeping the
        # original axial rates and the same divergence constraints.
        before = self.B @ z[:m]-rhs
        z -= self.lu.solve(np.r_[self.M @ z[:m]+self.D.T @ z[m:], before[self.keep]])
        f, potential = z[:m], z[m:]
        if not np.isfinite(z).all():
            raise RuntimeError('Nonfinite transverse flux')
        optimality = self.M @ f+self.D.T @ potential
        imbalance = self.B @ f-rhs
        out = np.zeros(3*self.n)
        out[self.slots] = self.sign*f[self.cols]*self.volume
        out = out.reshape(-1, 3)
        v = np.einsum('ti,tij->tj', out, self.basis)/dx_m
        transverse = []
        for select, pos, direction, shape in self.faces:
            face = np.zeros(shape)
            np.add.at(face, pos, direction*f[select]*self.volume)
            transverse.append(face)
        y, z = transverse
        cell = x1-x0+np.diff(y, axis=0)+np.diff(z, axis=1)
        # The no-flux boundary has no free unknowns. Require small residuals
        # relative to local throughput even at the smallest wet apertures.
        scale = (x0+x1+abs(y[1:])+abs(y[:-1])+abs(z[:, 1:])+abs(z[:, :-1]))
        defects = dict(mass=float(max(abs(x.sum()/self.volume-1.) for x in (x0, x1))),
                       triangles=float(abs(imbalance).sum()),
                       cells=float(abs(cell).sum()/self.volume),
                       local=float(np.max(abs(cell[self.wet])/scale[self.wet])),
                       optimality=float(np.max(abs(optimality))))
        if (not np.isfinite(v).all() or not np.isfinite(list(defects.values())).all()
                or max(defects.values()) > 1.e-9):
            raise RuntimeError(f'Transverse projection imbalance {defects}')
        return dict(axial_m3_s=(x0, x1), transverse_m3_s=(y, z),
                    triangle_outward_m3_s=out, velocity_yz_m_s=v,
                    uncorrected_L1=float(abs(x1-x0).sum()/self.volume), defects=defects)

    def advect(self, slab, inlet):
        """Implicit donor-cell transfer of a dimensionless passive scalar."""
        c = np.asarray(inlet, float)
        if c.shape != self.wet.shape or not np.isfinite(c).all():
            raise ValueError('Invalid scalar field')
        x0, x1 = slab['axial_m3_s']
        ids = np.full(c.shape, -1, int)
        ids[self.wet] = np.arange(self.wet.sum())
        a = diags(x1[self.wet], format='csr')
        for axis, face in enumerate(slab['transverse_m3_s']):
            cells = np.moveaxis(ids, axis, 0)
            left, right = cells[:-1], cells[1:]
            q = np.moveaxis(face, axis, 0)[1:-1]
            open_face = q != 0.
            l, r, f = left[open_face], right[open_face], q[open_face]
            donor = np.where(f >= 0., l, r)
            a += coo_matrix((np.r_[f, -f], (np.r_[l, r], np.tile(donor, 2))),
                            shape=a.shape).tocsr()
        rhs = (x0*c)[self.wet]
        out = np.zeros_like(c)
        out[self.wet] = spsolve(a, rhs)
        scale = max(1., abs(c[self.wet]).max())
        error = max(abs((out*x1).sum()-rhs.sum()), abs(a @ out[self.wet]-rhs).sum())
        if (not np.isfinite(out).all() or error > 1.e-9*self.volume*scale
                or out[self.wet].min() < c[self.wet].min()-1.e-9*scale
                or out[self.wet].max() > c[self.wet].max()+1.e-9*scale):
            raise RuntimeError('Nonconservative or unbounded scalar transport')
        return out


def solve(section, x_m, wall_K, *, freeze_K=None, tracer=None):
    """Prescribe inner/outer wall temperatures at each station of one annulus."""
    x, wall = np.asarray(x_m, float), np.asarray(wall_K, float)
    if (x.ndim != 1 or len(x) < 2 or not np.isfinite(x).all() or np.any(np.diff(x) <= 0.)
            or wall.shape != (len(x), 2)):
        raise ValueError('Specify increasing stations and two wall temperatures per station')
    project = CrossFlux(section)
    states = [profile(section, a, b, freeze_K=freeze_K) for a, b in wall]
    drive = np.array([s['gradient_Pa_m'] for s in states])
    slabs = []
    for first, last, dx in zip(states, states[1:], np.diff(x)):
        slab = project.between(first['velocity_m_s'], last['velocity_m_s'], dx)
        if tracer is not None:
            tracer = project.advect(slab, tracer)
        slabs.append(slab)
    return dict(stations=states, slabs=slabs, tracer_out=tracer,
                drop_Pa=float(.5*np.diff(x) @ (drive[1:]+drive[:-1])))
