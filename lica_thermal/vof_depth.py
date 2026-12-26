"""Optional wall-speed extrapolation from near-wall liquid volume histories."""
import numpy as np
from scipy.spatial import cKDTree

from .vof import youngs
from .vof_footprint import FootprintAngle
from .vof_wetting import plane, unit


def _patches(model):
    """Area centroids of the represented wall, in cubic cell units."""
    tri = model.tri
    cross = np.cross(tri[:, :, 1]-tri[:, :, 0], tri[:, :, 2]-tri[:, :, 0])
    weight = np.linalg.norm(cross, axis=-1)*model.valid
    area = weight.sum(axis=1)
    if np.any(area <= 0.):
        raise ValueError("Unresolved wall patch")
    offset = np.sum(tri.mean(axis=2)*weight[..., None], axis=1)/area[:, None]
    return np.argwhere(model.grid.partial)+offset


def _centroid(grid, mid, mask, normal):
    """Differentiate the constant-volume PLIC offset with respect to normal."""
    def offset(n):
        _, d, _ = plane(grid, mid, mask, n)
        return d*np.abs(n).sum(axis=1)

    step = 1.e-4
    return np.column_stack([(offset(normal+step*e)-offset(normal-step*e))/(2.*step)
                            for e in np.eye(3)])


def _profiles(model, a, b):
    g = model.grid
    patches = _patches(model)
    margin = np.minimum.reduce([a, b, 1.-a, 1.-b])
    mask = g.active & (margin > 1.e-7)
    distance, index = cKDTree(patches).query(np.argwhere(mask)+.5)
    mask[mask] = distance < 3.3
    near = index[distance < 3.3]
    # Use a cut cell's own facet even if another centroid is closer.
    near[g.partial[mask]] = model.cut_index[g.partial & mask]
    w = model.wall[g.partial][near]
    mid = .5*(a+b)
    n = unit(youngs(mid, g.eps)[mask])
    t = n-w*np.sum(n*w, axis=1, keepdims=True)
    valid = (np.linalg.norm(t, axis=1) > 1.e-7) & (np.linalg.norm(w, axis=1) > .99)
    if not valid.any():
        raise ValueError("Missing shared interface near the wall")
    mask[mask] = valid
    t, w, near = unit(t[valid]), w[valid], near[valid]
    vec, before, _ = plane(g, a, mask, t)
    _, after, _ = plane(g, b, mask, t)
    # All coordinates and shifts below are in cell widths.
    shift = (after-before)/np.linalg.norm(vec, axis=1)
    local = _centroid(g, mid, mask, t)
    pos = np.argwhere(mask)+local
    depth = np.sum((pos-patches[near])*w, axis=1)
    if not np.isfinite(local).all() or not np.isfinite(shift).all():
        raise ValueError("Invalid PLIC sample")
    keep = ((local >= -1.e-7) & (local <= 1.+1.e-7)).all(axis=1)
    keep &= (depth >= 0.) & (depth < 2.3)
    weight = margin[mask]*g.eps[mask]
    return tuple(v[keep] for v in (pos, t, w, shift, weight, depth))


def _intercept(u, y, shift, volume):
    """Quadratic along the contact line, linear through the depth."""
    if (len(u) < 8 or min(u) > -.5 or max(u) < .5 or min(y) > .75
            or np.ptp(y) < .75 or not np.any((abs(u) < 1.75) & (y < .75))):
        raise ValueError("Missing depth or bracketing samples")
    basis = np.column_stack((np.ones_like(u), u, u*u, y, u*y, u*u*y))
    weight = np.sqrt(volume)*np.exp(-.25*(u/1.4)**2)
    mat = weight[:, None]*basis
    coef, _, rank, sv = np.linalg.lstsq(mat, weight*shift, rcond=None)
    if rank != 6 or sv[0] > 100.*sv[-1]:
        raise ValueError("Ill-conditioned depth fit")
    if max(abs(basis @ coef-shift)) > .35 or abs(coef[0]) > .75:
        raise ValueError("Unresolved depth fit or excessive contact displacement")
    return coef[0]


def _estimate(line, samples, h):
    pos, t, w, shift, volume, depth = samples
    # Bound the local search before applying the wall chart filters.
    groups = cKDTree(pos).query_ball_point(line.position/h, 5., return_sorted=True)
    result = np.empty(len(line.length))
    for i, (x, tangent, wall) in enumerate(zip(line.position/h, line.outward, line.wall)):
        ids = np.asarray(groups[i], dtype=int)
        delta = pos[ids]-x
        u = delta @ np.cross(wall, tangent)
        keep = ((abs(u) < 3.6) & (abs(delta @ tangent) < 1.5) &
                (t[ids] @ tangent > .5) & (w[ids] @ wall > .85))
        ids = ids[keep]
        result[i] = _intercept(u[keep], depth[ids], shift[ids], volume[ids])
    return h*result


class DepthFootprintAngle(FootprintAngle):
    """For a smooth fixed wall, cubic grid and near-linear velocity profile."""

    def measure(self, previous, current, elapsed, *, two_rows=False):
        if two_rows is not False:
            raise ValueError("Use FootprintAngle for flat-wall two-row inference")
        dx = self.grid.dx
        if self.theta_deg != 90. or not np.allclose(dx, dx[0], rtol=1.e-12, atol=0.):
            raise ValueError("Depth inference requires cubic cells and 90 degrees")
        line, _ = super().measure(previous, current, elapsed)
        samples = _profiles(self, np.asarray(previous, float), np.asarray(current, float))
        speed = _estimate(line, samples, dx[0])/elapsed
        if not np.isfinite(speed).all():
            raise ValueError("Invalid extrapolated contact speed")
        return line, speed
