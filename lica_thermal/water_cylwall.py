"""Optional steady transverse conduction across water / solid / water annuli.

Temperatures and axial velocities are invariant in x. Net axial enthalpy
transport is zero. Water viscosity varies at quadrature points. The two
positive mass rates refer to independent axial flows at fixed density.
"""
from types import SimpleNamespace

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree

from .gyroid_exchanger import WATER
from .water_annular_mu import _stiffness
from .water_annulus import AnnularSection, _AnnularCut, _gradient, _walls
from .water_bore import DevelopedBore
from .water_cht import WaterLaw


def _solid(a, b, spacing, offset, k):
    # Use only the clipped triangulation. DevelopedBore requires a positive
    # normalization even for mesh construction. No flow is assigned to the solid.
    mesh = DevelopedBore(_AnnularCut(a, b, spacing, offset), 1, 1.)
    walls, edges, mid, _ = _walls(mesh, (a+b)/2., True)
    tri = np.column_stack([mesh.tri, mid])
    points = np.vstack([mesh.points, mesh.points[edges].mean(axis=1)])
    block = np.zeros((len(tri), 6, 6))
    for i in range(3):
        g = _gradient(mesh.grad, np.roll([.5, .5, 0.], i))
        block += (k*mesh.weight/3.)[:, None, None]*(g @ g.transpose(0, 2, 1))
    K = coo_matrix((block.ravel(), (np.repeat(tri, 6, axis=1).ravel(),
                                    np.tile(tri, (1, 6)).ravel())),
                   shape=(len(points),)*2).tocsr()
    return SimpleNamespace(bore=mesh, K=K, walls=walls, points=points, tri=tri)


def _trace(band, side):
    """Quadratic trace nodes in oriented edge order, plus chord lengths."""
    mask, nodes = band.walls[side]
    faces = band.tri[band.bore.owners[mask]]
    # _walls appends one midpoint per selected edge in the order of ds.
    # An owner can occur twice, so identify its edge by that midpoint.
    mid = nodes[nodes >= len(band.bore.points)]
    inside = faces[:, 3:] == mid[:, None]
    if not np.all(inside.sum(axis=1) == 1):
        raise ValueError('Unresolved quadratic trace')
    j = np.argmax(inside, axis=1)
    i = np.arange(len(j))
    edge = np.column_stack([faces[i, j], faces[i, 3+j], faces[i, (j+1) % 3]])
    return edge, j, band.bore.ds[mask]


def _join(left, right, spacing):
    """Identify the same P2 edge chain in each local coordinate system."""
    a, b = left.walls['outer'][1], right.walls['inner'][1]
    x = left.points[a]-left.bore.g.origin
    y = right.points[b]-right.bore.g.origin
    dist, order = cKDTree(y).query(x)
    if len(a) != len(b) or np.unique(order).size != len(b) or dist.max() > 1.e-9*spacing:
        raise ValueError('Nonmatching cut interface, refine the mesh')
    b = b[order]
    le, jl, ds = _trace(left, 'outer')
    re, jr, _ = _trace(right, 'inner')
    match = np.full(len(right.points), -1, int)
    match[b] = a
    lookup = {tuple(row): i for i, row in enumerate(match[re[:, ::-1]])}
    if set(map(tuple, le)) != set(lookup):
        raise ValueError('Interface edge pairing failed')
    return a, b, le, ds, jl, jr, np.array([lookup[tuple(row)] for row in le])


def _normal_flux(band, side, edge_id, temperature, k):
    """Outward Fourier flux from the one-sided gradient at each chord midpoint."""
    mask = band.walls[side][0]
    owners = band.bore.owners[mask]
    grad = np.empty((len(owners), 2))
    for i in range(3):
        rows = edge_id == i
        ids = owners[rows]
        basis = _gradient(band.bore.grad[ids], np.roll([.5, .5, 0.], i))
        grad[rows] = np.einsum('ij,ijk->ik', temperature[band.tri[ids]], basis)
    return k*np.sum(grad*band.bore.inward[mask], axis=1)


def _flow(band, theta, hot, cold, law, freeze):
    """One axial pressure gradient per stream, no transverse mass flux."""
    b, tri = band.bore, band.tri
    A = _stiffness(band, theta, law, hot, cold, freeze)
    mid = tri[:, 3:]
    rhs = np.bincount(mid.ravel(), np.repeat(b.weight/3., 3), minlength=len(theta))
    free = np.ones(len(theta), bool)
    for _, nodes in band.walls.values():
        free[nodes] = False
    u = np.zeros(len(theta))
    u[free] = spsolve(A[free][:, free], rhs[free])
    if not np.isfinite(u).all() or u[free].min() <= 0.:
        raise RuntimeError('Invalid developed velocity')
    volume = b.mass / WATER['rho_kg_m3']
    G = volume/(rhs @ u)
    u *= G
    q = np.bincount(b.cell, b.weight*u[mid].mean(axis=1),
                    minlength=b.area.size).reshape(b.area.shape)
    if (q[b.area > 0.] <= 0.).any() or not np.isfinite(q).all():
        raise RuntimeError('Invalid wet aperture flow')
    flux = [np.zeros_like(f[b.phase]) for f in b.g.faces]
    flux[0][:] = q
    load = G*rhs-A @ u
    stress = {side: float(load[nodes].sum()/b.ds[mask].sum())
              for side, (mask, nodes) in band.walls.items()}
    defects = dict(mass=float(abs(q.sum()/volume-1.)),
                   force=float(abs(load[free]).max()/(G*rhs.max())),
                   work=float(abs(u @ (A @ u)/(G*volume)-1.)),
                   drag=float(abs(load[~free].sum()/(G*b.area.sum())-1.)))
    if (not np.isfinite([*defects.values(), *stress.values(), G]).all()
            or min(stress.values()) <= 0. or G <= 0. or max(defects.values()) > 1.e-9):
        raise RuntimeError(f'Coupled section momentum balance failed {defects}')
    return dict(velocity_m_s=u, volume_flux_m3_s=flux, gradient_Pa_m=float(G),
                shear_Pa=stress, defects=defects)


def solve(*, radii_m, spacing_m, mass_kg_s, inner_K, outer_K, solid_k_W_mK,
          shift_cells=(0., 0.), freeze_K=None):
    """Return a coupled P2 section with perfect thermal contact at both interfaces.

    Four increasing radii bound three layers. Input and output water tuples
    follow radial order, regardless of the sign of the heat flow. heat_W_m
    is positive toward larger radius. Only viscosity is temperature dependent.
    """
    radii, mass, offset = [np.asarray(x, float) for x in (radii_m, mass_kg_s, shift_cells)]
    if (radii.shape != (4,) or mass.shape != (2,) or offset.shape != (2,)
            or not np.isfinite(np.r_[radii, mass, offset]).all()
            or radii[0] <= 0. or np.any(np.diff(radii) <= 0.)
            or mass.min() <= 0. or abs(offset).max() > .5):
        raise ValueError('Expected four radii, two mass rates and a half-cell shift')
    values = [inner_K, outer_K, solid_k_W_mK, spacing_m]
    if freeze_K is not None:
        values.append(freeze_K)
    if any(np.ndim(x) or not np.isfinite(x) or x <= 0. for x in values):
        raise ValueError('Expected finite positive parameters')
    law = WaterLaw()
    law.check([inner_K, outer_K] if freeze_K is None else [inner_K, outer_K, freeze_K])
    if np.diff(radii).min() <= np.sqrt(2.)*spacing_m:
        raise ValueError('Grid diagonal can cross a whole layer')
    a, b, c, d = radii
    water = [AnnularSection(inner_m=lo, outer_m=hi, spacing_m=spacing_m,
                            mass_kg_s=m, shift_cells=offset, quadratic=True)
             for (lo, hi), m in zip(((a, b), (c, d)), mass)]
    layers = (water[0], _solid(b, c, spacing_m, offset, solid_k_W_mK), water[1])
    pairs = [_join(l, r, spacing_m) for l, r in zip(layers, layers[1:])]
    ids = [np.arange(len(layers[0].points))]
    size = len(ids[0])
    for layer, (left, right, *_) in zip(layers[1:], pairs):
        index = np.full(len(layer.points), -1, int)
        index[right] = ids[-1][left]
        unknown = index < 0
        index[unknown] = size+np.arange(unknown.sum())
        size += unknown.sum()
        ids.append(index)
    blocks = []
    for layer, index in zip(layers, ids):
        k = layer.K.tocoo()
        blocks.append(coo_matrix((k.data, (index[k.row], index[k.col])),
                                 shape=(size, size)).tocsr())
    K = sum(blocks)
    inner, outer = ids[0][layers[0].walls['inner'][1]], ids[2][layers[2].walls['outer'][1]]
    free = np.ones(size, bool)
    free[inner] = free[outer] = False
    t = np.zeros(size)
    t[inner] = 1.
    t[free] = spsolve(K[free][:, free], -(K @ t)[free])
    if not np.isfinite(t).all() or t.min() < -1.e-10 or t.max() > 1.+1.e-10:
        raise RuntimeError('Invalid normalized temperature in composite wall')
    residual = K @ t
    gain = float(residual[inner].sum())
    if not np.isfinite(gain) or gain <= 0.:
        raise RuntimeError('Invalid section conductance')
    delta = float(inner_K)-float(outer_K)
    temperature = float(outer_K)+delta*t
    law.check(temperature)
    reactions = [layer.K @ t[i] for i, layer in zip(ids, layers)]
    defects = dict(thermal=float(abs(residual[free]).max()/gain),
                   heat=float(abs(residual[outer].sum()/gain+1.)),
                   work=float(abs(t @ residual/gain-1.)))
    interfaces = []
    conductivity = (WATER['k_W_mK'], solid_k_W_mK, WATER['k_W_mK'])
    for j, (l, r, trace, lengths, jl, jr, order) in enumerate(pairs):
        ql, qr = -reactions[j][l], reactions[j+1][r]
        defects[f'interface_{j}'] = float(np.sum(abs(ql-qr))/gain)
        defects[f'radial_{j}'] = float(max(abs(ql.sum()/gain-1.), abs(qr.sum()/gain-1.)))
        mean = (temperature[ids[j][trace]] @ np.array([1., 4., 1.])) @ lengths/(6.*lengths.sum())
        # Use differences from the outer temperature to avoid differentiating
        # a large uniform offset. These point samples do not enter the balance.
        left = _normal_flux(layers[j], 'outer', jl, t[ids[j]], conductivity[j])
        right = _normal_flux(layers[j+1], 'inner', jr, t[ids[j+1]], conductivity[j+1])
        samples = delta*np.stack((left, -right[order]))
        if not np.isfinite(samples).all():
            raise RuntimeError('Invalid interface gradient')
        interfaces.append(dict(temperature_K=float(mean), perimeter_m=float(lengths.sum()),
                               chord_m=lengths, midpoint_radial_flux_W_m2=samples,
                               flux_W_m2=float(delta*ql.sum()/lengths.sum()),
                               outward_left_W_m=float(delta*ql.sum()),
                               outward_right_W_m=float(-delta*qr.sum())))
    if not np.isfinite(list(defects.values())).all() or max(defects.values()) > 1.e-9:
        raise RuntimeError(f'Composite conduction balance failed {defects}')
    flows = [_flow(layers[j], t[ids[j]], float(inner_K), float(outer_K), law, freeze_K)
             for j in (0, 2)]
    return dict(heat_W_m=delta*gain, conductance_W_mK=gain, interfaces=interfaces,
                temperature_K=[temperature[i] for i in ids],
                radius_m=[np.linalg.norm(layer.points-layer.bore.g.origin, axis=1) for layer in layers],
                flows=flows, defects=defects)
