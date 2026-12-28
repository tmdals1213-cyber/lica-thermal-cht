"""Fully developed, constant-property flow and heat transfer on an annular cut."""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import spsolve

from .component_geometry import ComponentCut
from .gyroid_exchanger import MU, WATER
from .water_bore import DevelopedBore


class _AnnularCut(ComponentCut):
    """One Cartesian layer, with the same simplex cuts as the component solver."""

    def __init__(self, a, b, h, offset):
        self.h = h
        side = int(np.ceil(b/h))+3
        self.shape = (1, 2*side, 2*side)
        self.kind, self.pitch, self.warp = 'annulus', 2.*b, False
        self.edges = [np.arange(n+1)*h for n in self.shape]
        self.centres = [.5*(e[:-1]+e[1:]) for e in self.edges]
        self.cell_centres = np.stack(np.meshgrid(*self.centres, indexing='ij'), axis=-1)
        self.origin = (side+offset)*h
        _, y, z = np.meshgrid(*self.edges, indexing='ij')
        r = np.hypot(y-self.origin[0], z-self.origin[1])
        self.node_field = np.stack([np.minimum(r-a, b-r), -np.ones_like(r)])
        self.build()
        self.audit['design'] = dict(inner_m=a, outer_m=b, shift_cells=offset.tolist())


def _walls(bore, mid, quadratic):
    """Match the signed radial split to exactly two simple boundary loops."""
    all_edges = np.stack([bore.tri, np.roll(bore.tri, -1, axis=1)], axis=-1).reshape(-1, 2)
    pairs, first, ids_all, counts = np.unique(np.sort(all_edges, axis=1), axis=0,
                                             return_index=True, return_inverse=True,
                                             return_counts=True)
    ids_all = ids_all.ravel()+len(bore.free)
    exterior = first[counts == 1]
    edges = all_edges[exterior]
    if not np.array_equal(exterior//3, bore.owners):
        raise RuntimeError('Section and wall edge order disagree')
    radius = np.linalg.norm(bore.points-bore.g.origin, axis=1)
    inside = radius < mid
    if np.any(inside[edges[:, 0]] != inside[edges[:, 1]]):
        raise ValueError('Unresolved gap between wall loops')
    result = {}
    for name, select in [('inner', inside), ('outer', ~inside)]:
        segment = select[edges[:, 0]]
        nodes, ids, degree = np.unique(edges[segment].ravel(), return_inverse=True,
                                       return_counts=True)
        if len(nodes) < 3 or np.any(degree != 2):
            raise ValueError('Missing or non-manifold wall loop')
        i, j = ids.reshape(-1, 2).T
        ds = bore.ds[segment]
        graph = coo_matrix((ds, (i, j)), shape=(len(nodes),)*2)
        if connected_components(graph, directed=False)[0] != 1:
            raise ValueError('Disconnected wall loop')
        if quadratic:
            nodes = np.r_[nodes, ids_all[exterior[segment]]]
        result[name] = (segment, nodes)
    return result, pairs, ids_all.reshape(-1, 3), exterior % 3


# Integral of N_i N_j divided by triangle area. Basis order 0,1,2,01,12,20.
_M2 = np.array([[6, -1, -1, 0, -4, 0], [-1, 6, -1, 0, 0, -4],
                [-1, -1, 6, -4, 0, 0], [0, 0, -4, 32, 16, 16],
                [-4, 0, 0, 16, 32, 16], [0, -4, 0, 16, 16, 32]])/180.


def _gradient(grad, bary):
    """P2 gradients from the original barycentric gradients."""
    v = (4.*bary-1.)[:, None]*grad
    e = 4.*(bary[:, None]*np.roll(grad, -1, axis=1)+np.roll(bary, -1)[:, None]*grad)
    return np.concatenate([v, e], axis=1)


def _quadratic(b, pairs, midpoints, edge_id, walls):
    """Add shared edge unknowns while preserving the cut geometry exactly."""
    points = np.vstack([b.points, b.points[pairs].mean(axis=1)])
    tri = np.column_stack([b.tri, midpoints])
    n = len(points)
    free = np.ones(n, bool)
    for _, nodes in walls.values():
        free[nodes] = False
    stiffness = np.zeros((len(tri), 6, 6))
    wall_grad = np.empty((len(b.owners), 6, 2))
    # Edge midpoint quadrature integrates gradient products exactly.
    for i in range(3):
        grad = _gradient(b.grad, np.roll([.5, .5, 0.], i))
        stiffness += (b.weight/3.)[:, None, None]*(grad @ grad.transpose(0, 2, 1))
        wall_grad[edge_id == i] = grad[b.owners[edge_id == i]]
    K = coo_matrix((stiffness.ravel(), (np.repeat(tri, 6, axis=1).ravel(),
                                      np.tile(tri, (1, 6)).ravel())), shape=(n, n)).tocsr()
    load = np.bincount(midpoints.ravel(), np.repeat(b.weight/3., 3), minlength=n)
    u = np.zeros(n)
    u[free] = spsolve(MU*K[free][:, free], load[free])
    volume = b.mass/WATER['rho_kg_m3']
    drive = volume/(load @ u)
    u *= drive
    local = b.weight[:, None]*(u[tri] @ _M2)
    # P2 corner basis functions change sign. These are integration weights,
    # while the net volume transported by each wet aperture must be positive.
    mix = np.bincount(tri.ravel(), local.ravel(), minlength=n)/volume
    face = np.bincount(b.cell, b.weight*u[midpoints].mean(axis=1),
                       minlength=b.area.size).reshape(b.area.shape)
    if (not np.isfinite(u).all() or drive <= 0. or np.any(u[free] <= 0.)
            or np.any(face[b.area > 0.] <= 0.)):
        raise RuntimeError('Nonpositive quadratic flow or velocity')
    flux = [np.zeros_like(a[b.phase]) for a in b.g.faces]
    flux[0][:] = face
    force = drive*load-MU*(K @ u)
    defects = dict(force=float(abs(force[free]).max()/(drive*load.max())),
                   mass=float(abs(face.sum()/volume-1.)),
                   work=float(abs(MU*(u @ (K @ u))/(drive*volume)-1.)),
                   reaction=float(abs(force[~free].sum()/(drive*b.area.sum())-1.)))
    if not np.isfinite(list(defects.values())).all() or max(defects.values()) > 1.e-9:
        raise RuntimeError(f'Imbalanced quadratic momentum {defects}')
    state = dict(gradient_Pa_m=float(drive), drop_Pa=float(drive*b.length), defects=defects)
    return points, tri, wall_grad, K, mix, u, flux, force, state


class AnnularSection:
    """No-slip concentric walls. One heated or cooled wall and one insulated wall.

    Supply the mass rate in kg/s. The signed wall-to-bulk temperature difference
    sets the heat rate per length. Bulk temperature varies linearly downstream,
    with a constant transverse profile relative to the active wall. Set
    quadratic=True to enrich both fields on the same straight-sided cuts.
    """

    def __init__(self, *, inner_m, outer_m, spacing_m, mass_kg_s, shift_cells=(0., 0.),
                 quadratic=False):
        shift = np.asarray(shift_cells, float)
        if (not np.isfinite([inner_m, outer_m, spacing_m]).all()
                or not 0. < inner_m < outer_m or spacing_m <= 0. or type(quadratic) is not bool
                or shift.shape != (2,) or not np.isfinite(shift).all() or abs(shift).max() > .5):
            raise ValueError('Invalid radii, spacing or half-cell shift')
        if outer_m-inner_m <= np.sqrt(2.)*spacing_m:
            raise ValueError('An aperture diagonal can span both walls')
        self.dh = 2.*(outer_m-inner_m)
        geom = _AnnularCut(inner_m, outer_m, spacing_m, shift)
        b = self.bore = DevelopedBore(geom, 1, mass_kg_s)
        self.walls, pairs, mid, edge = _walls(b, .5*(inner_m+outer_m), quadratic)
        if quadratic:
            (self.points, self.tri, self.wall_grad, K, self.mix, self.u, self.flux,
             self.force, self.momentum) = _quadratic(b, pairs, mid, edge, self.walls)
        else:
            self.points, self.tri, self.wall_grad = b.points, b.tri, b.grad[b.owners]
            self.u, self.flux, _, self.momentum = b.solve(MU)
            K = b.stiffness(1.)
            self.force = self.momentum['gradient_Pa_m']*b.load-b.stiffness(MU) @ self.u
            vel = self.u[b.tri]
            local = b.weight[:, None]*(vel+vel.sum(axis=1)[:, None])/12.
            self.mix = np.bincount(b.tri.ravel(), local.ravel(), minlength=len(b.free))
            self.mix *= WATER['rho_kg_m3']/b.mass
        if not np.isfinite(self.mix).all() or abs(self.mix.sum()-1.) > 1.e-10:
            raise RuntimeError('Velocity and thermal weights disagree')
        self.K = WATER['k_W_mK']*K
        self.shear = MU*self._normal(self.u)

    def _normal(self, values):
        b = self.bore
        grad = np.einsum('ij,ijk->ik', values[self.tri[b.owners]], self.wall_grad)
        return np.sum(grad*b.inward, axis=1)

    def solve(self, *, active, wall_minus_bulk_K):
        """Return signed heat fluxes into the fluid. The duct pressure falls along x."""
        delta = wall_minus_bulk_K
        if (active not in self.walls or np.ndim(delta) != 0
                or not np.isfinite(delta) or delta == 0.):
            raise ValueError('Choose inner or outer and a finite nonzero wall difference')
        b = self.bore
        unknown = np.ones(len(self.u), bool)
        unknown[self.walls[active][1]] = False
        # Solve for the drop Tw - T at one W/m of axial enthalpy increase.
        shape = np.zeros(len(unknown))
        shape[unknown] = spsolve(self.K[unknown][:, unknown], self.mix[unknown])
        resistance = float(self.mix @ shape)
        if not np.isfinite(resistance) or resistance <= 0.:
            raise RuntimeError('Invalid wall-to-bulk resistance')
        if np.min(shape) < -1.e-10*resistance:
            raise RuntimeError(f'{active} wall temperature overshoot, '
                               f'minimum normalized drop {np.min(shape)/resistance:.6g}')
        duty = delta/resistance
        theta = duty*shape
        reaction = self.mix*duty-self.K @ theta
        raw = WATER['k_W_mK']*self._normal(theta)
        walls = {}
        for name, (segments, nodes) in self.walls.items():
            ds = b.ds[segments]
            perimeter = float(ds.sum())
            walls[name] = dict(perimeter_m=perimeter, force_N_m=float(self.force[nodes].sum()),
                               mean_shear_Pa=float(self.force[nodes].sum()/perimeter),
                               raw_shear_Pa=self.shear[segments], segment_m=ds,
                               heat_W_m=float(reaction[nodes].sum()),
                               mean_flux_W_m2=float(reaction[nodes].sum()/perimeter),
                               raw_flux_W_m2=raw[segments])
        heated = walls[active]
        h = 1./(resistance*heated['perimeter_m'])
        defects = dict(equations=float(abs(reaction[unknown]).max()/abs(duty)),
                       heat=abs(heated['heat_W_m']/duty-1.),
                       bulk=float(abs(self.mix @ theta/delta-1.)),
                       work=float(abs(theta @ (self.K @ theta)/(delta*duty)-1.)))
        if (not np.isfinite([h, *defects.values(), *raw]).all()
                or max(defects.values()) > 1.e-9):
            raise RuntimeError('Unbalanced developed thermal solution')
        return dict(wall_minus_local_K=theta, walls=walls, duty_W_m=duty,
                    slope_K_m=duty/(b.mass*WATER['cp_J_kgK']), resistance_mK_W=resistance,
                    h_W_m2K=h, Nu=h*self.dh/WATER['k_W_mK'], defects=defects)
