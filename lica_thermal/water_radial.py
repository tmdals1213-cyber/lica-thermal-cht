"""Optional transverse energy operator for one enclosed extruded water bore."""
import numpy as np
from scipy.sparse import coo_matrix, diags, eye
from scipy.sparse.linalg import spsolve
from scipy.sparse.csgraph import connected_components

from .gyroid_cut_cht import interface_distances, solve as assemble
from .gyroid_exchanger import STEEL, WATER


def _reconstruction(section):
    """Same-phase quadratic differences over a five by five Cartesian window."""
    width = 2
    offsets = np.array([(i, j) for i in range(-width, width+1)
                        for j in range(-width, width+1) if i or j])
    matrices = []
    for phase in (0, 1):
        local = section.indices[phase, 0]
        yz = np.argwhere(local >= 0)
        row = local[local >= 0]
        padded = np.pad(local, width, constant_values=-1)
        positions = yz[:, None, :]+width+offsets
        neighbours = padded[tuple(positions.transpose(2, 0, 1))]
        # Empty cells contribute zero differences, with the same centre on both sides.
        neighbours = np.where(neighbours < 0, row[:, None], neighbours)
        delta = (section.centre[neighbours]-section.centre[row, None])/section.g.h
        y, z = delta.transpose(2, 0, 1)
        terms = np.stack([y, z, y*y, y*z, z*z], axis=2)
        weight = 1./np.maximum(np.linalg.norm(delta, axis=2), .1)
        weighted = terms*weight[:, :, None]
        singular = np.linalg.svd(weighted, compute_uv=False)
        if np.any(singular[:, -1] <= 1.e-8*singular[:, 0]):
            raise ValueError('Insufficient same-phase support for quadratic reconstruction')
        inverse = np.linalg.pinv(weighted)*weight[:, None, :]
        ij = (np.repeat(row, len(offsets)), neighbours.ravel())
        matrices.append([coo_matrix((a.ravel(), ij), shape=section.matrix.shape).tocsr()
                         for a in inverse.transpose(1, 0, 2)])
    operators = []
    for left, right in zip(*matrices):
        C = left+right
        operators.append(C-diags(np.asarray(C.sum(axis=1)).ravel()))
    return operators


class BoreSection:
    """One transverse layer. Fixed properties and prescribed outer solid temperatures."""

    def __init__(self, g, *, solid_k=STEEL['k_W_mK'], quadratic=False):
        if (g.shape[0] != 1 or np.any(g.volume[2]) or not np.any(g.volume[1])
                or not np.all(g.node_field[0, 0] == g.node_field[0, 1])
                or not np.isfinite(g.h) or g.h <= 0. or type(quadratic) is not bool):
            raise ValueError('Require one layer of one straight enclosed water passage')
        self.g = g
        self.solid_k, self.water_k = float(solid_k), WATER['k_W_mK']
        zero = [np.zeros_like(a[1]) for a in g.faces]
        _, a = assemble(g, zero, zero, single_fluid=True, solid_k_W_mK=solid_k, assembly_only=True)
        self.matrix = a['matrix']
        self.ids = a['active_ids']
        self.centre = g.phase_centroids.reshape(-1, 3)[self.ids, 1:]
        self.indices = np.full(g.volume.shape, -1, dtype=int)
        self.indices.flat[self.ids] = np.arange(len(self.ids))
        self.wet = self.ids >= a['phase_cell_count']
        for keep in (self.wet, ~self.wet):
            if connected_components(self.matrix[keep][:, keep], directed=False)[0] != 1:
                raise ValueError('Require connected water and solid regions')
        patches = g.patches
        self.area = patches['area']
        if not len(self.area) or np.any(self.area <= 0.) or np.any(abs(patches['normal'][:, 0]) > 1.e-9):
            raise ValueError('Require a positive extruded interface')
        self.exterior_ids, self.exterior_yz = self._outside()
        self.wall_i = self.indices.ravel()[a['interface_i']]
        self.wall_j = self.indices.ravel()[a['interface_j']]
        self.G = a['interface_G']
        self.df, self.ds = interface_distances(g)
        self.I = eye(len(self.ids), format='csr')
        self.fluid, self.solid = self.I[self.wall_j], self.I[self.wall_i]
        self.quadratic = False
        if quadratic:
            self._correct(half_cell=True)

    def _outside(self):
        """Check that the jacket covers complete cells on each exterior face."""
        g = self.g
        cells, points = [], []
        for axis in (1, 2):
            for end in (0, -1):
                v = np.take(g.volume[0], end, axis=axis)
                if not np.allclose(v, g.h**3, atol=0., rtol=1.e-11):
                    raise ValueError('Require a full outer jacket of solid cells')
                rows = np.take(self.indices[0], end, axis=axis).ravel()
                face = np.take(g.face_centroids[axis][0], end, axis=axis)
                cells.append(rows)
                points.append(face.reshape(-1, 3)[:, 1:])
        return np.concatenate(cells), np.concatenate(points)

    def _correct(self, *, half_cell):
        """Change shared fluxes in equal and opposite pairs. False is diagnostic only."""
        if self.quadratic:
            raise RuntimeError('Correction already assembled')
        ops = _reconstruction(self)
        g = self.g

        def correction(ids, face, offset):
            # Fit T(face) + offset.grad T(face) minus the cell value.
            y, z = ((face-self.centre[ids])/g.h).T
            u, v = (offset/g.h).T
            coeff = (y+u, z+v, y*y+2.*y*u, y*z+y*v+z*u, z*z+2.*z*v)
            return sum(diags(d) @ A[ids] for d, A in zip(coeff, ops))

        point = g.patches['point'][:, 1:]
        normal = g.patches['normal'][:, 1:]  # directed from solid to water
        F = self.fluid-self.solid
        original = diags(self.G) @ F
        if half_cell:
            # Numerical trace weights. The derivative terms below must change with them.
            self.df = np.full_like(self.df, .5*g.h)
            self.ds = np.full_like(self.ds, .5*g.h)
        self.G = self.area/(self.df/self.water_k+self.ds/self.solid_k)
        self.fluid += correction(self.wall_j, point, self.df[:, None]*normal)
        self.solid += correction(self.wall_i, point, -self.ds[:, None]*normal)
        new = diags(self.G) @ (self.fluid-self.solid)
        self.matrix += F.T @ (new-original)

        # Correct non-orthogonal same-material faces too. The full-cell stencil is unchanged.
        for axis in (1, 2):
            field = np.moveaxis(self.indices, axis+1, -1)
            a, b = field[..., :-1], field[..., 1:]
            area = np.moveaxis(g.faces[axis], axis+1, -1)[..., 1:-1]
            mid = np.moveaxis(g.face_centroids[axis], axis+1, -2)[..., 1:-1, 1:]
            # Even a full face can have a cut neighbour on one side.
            partial = np.moveaxis(g.volume < (1.-1.e-12)*g.h**3, axis+1, -1)
            cut = (area < (1.-1.e-12)*g.h**2) | partial[..., :-1] | partial[..., 1:]
            keep = (a >= 0) & (b >= 0) & (area > 0.) & cut
            i, j, face = a[keep], b[keep], mid[keep]
            if not len(i):
                continue
            d = axis-1
            dia = np.zeros_like(face)
            dib = np.zeros_like(face)
            dia[:, d] = self.centre[i, d]-face[:, d]
            dib[:, d] = self.centre[j, d]-face[:, d]
            k = np.where(self.wet[i], self.water_k, self.solid_k)
            G = area[keep]*k/(dib[:, d]-dia[:, d])
            delta = correction(i, face, dia)-correction(j, face, dib)
            self.matrix += (self.I[i]-self.I[j]).T @ diags(G) @ delta
        self.quadratic = True

    def solve(self, water_W, outer_K):
        """Cell-integrated water power in W. Boundary values follow exterior_yz."""
        g = self.g
        power = np.asarray(water_W, float)
        boundary = np.broadcast_to(np.asarray(outer_K, float), self.exterior_ids.shape)
        if (power.shape != g.shape[1:] or not np.isfinite(power).all()
                or np.any(power[g.volume[1, 0] == 0.] != 0.)
                or not np.isfinite(boundary).all() or np.any(boundary <= 0.)):
            raise ValueError('Require finite water loads and positive boundary temperatures')
        ref = float(boundary[0]+(boundary-boundary[0]).mean())
        ids = self.exterior_ids
        ext = 2.*g.h*self.solid_k
        diagonal = ext*np.bincount(ids, minlength=len(self.ids))
        matrix = self.matrix+diags(diagonal)
        rhs = np.zeros(len(self.ids))
        rhs[self.wet] = power[g.volume[1, 0] > 0.]
        np.add.at(rhs, ids, ext*(boundary-ref))
        x = spsolve(matrix, rhs)
        if not np.isfinite(x).all() or np.any(x+ref <= 0.):
            raise RuntimeError('Invalid computed temperature')
        q = self.G*(self.fluid @ x-self.solid @ x)/self.area
        tf = self.fluid @ x-q*self.df/self.water_k
        ts = self.solid @ x+q*self.ds/self.solid_k
        Q = float(power.sum())
        outward = ext*(x[ids]-(boundary-ref))
        Qout = float(outward.sum())
        Qwall = float(q @ self.area)
        # With zero generation a boundary-driven field can still transfer finite heat.
        scale = max(float(abs(power).sum()), .5*float(abs(outward).sum()), 1.e-14)
        defects = dict(cell=float(abs(matrix @ x-rhs).max()/scale),
                       wall=abs(Qwall-Q)/scale, outer=abs(Qout-Q)/scale,
                       trace_K=float(abs(tf-ts).max()))
        if not np.isfinite(list(defects.values())).all() or max(defects.values()) > 1.e-8:
            raise RuntimeError('Unbalanced transverse heat solution')
        T = np.full(g.volume.shape, np.nan)
        T.flat[self.ids] = x+ref
        return T, tf+ref, q, dict(scale_W=scale, water_W=Q, wall_W=Qwall, exterior_W=Qout, defects=defects)
