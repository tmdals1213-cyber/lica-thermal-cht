"""Optional contact speed from mixed-volume changes in a fixed cut band."""
import numpy as np
from scipy.spatial import cKDTree

from .vof import youngs
from .vof_footprint import FootprintAngle, _quadratic
from .vof_wetting import plane, unit


def _pairs(model, a, b):
    """Freeze one physical normal per cut cell for both PLIC inversions."""
    g = model.grid
    margin = np.minimum.reduce([a, b, 1.-a, 1.-b])
    mask = g.partial & (margin > 1.e-7)
    normal = unit(youngs(.5*(a+b), g.eps)[mask]/g.dx)
    wall = model.wall[mask]
    tangent = normal-wall*np.sum(normal*wall, axis=1, keepdims=True)
    good = ((np.linalg.norm(tangent, axis=1) > 1.e-7) &
            (np.linalg.norm(wall, axis=1) > .99))
    if not good.any():
        raise ValueError("Missing shared mixed cut cells")
    mask[mask] = good
    t = unit(tangent[good])
    vec, before, _ = plane(g, a, mask, t)
    _, after, _ = plane(g, b, mask, t)
    # Unit-cell coefficient to physical plane distance in metres.
    delta = (after-before)/np.linalg.norm(vec/g.dx, axis=1)
    if not np.isfinite(delta).all():
        raise ValueError("Nonfinite paired PLIC displacement")
    centers = (np.argwhere(mask)+.5)*g.dx
    return centers, t, wall[good], delta, g.eps[mask]*margin[mask]


def _interpolate(line, pairs, h):
    """Project signed paired displacements onto the current contact chart."""
    centers, tangent, wall, delta, weight = pairs
    groups = cKDTree(centers).query_ball_point(line.position, 3.6*h, return_sorted=True)
    result = np.empty(len(groups))
    for i, (x, t, w) in enumerate(zip(line.position, line.outward, line.wall)):
        ids = np.asarray(groups[i], dtype=int)
        ids = ids[(tangent[ids] @ t > .45) & (wall[ids] @ w > .85)]
        relative = (centers[ids]-x)/h
        if not len(ids) or min(np.linalg.norm(relative, axis=1)) > 1.75:
            raise ValueError("Missing nearby shared cut cells")
        along = relative @ np.cross(w, t)
        result[i] = h*_quadratic(along, delta[ids]/h, weight[ids])[0]
    if not np.isfinite(result).all() or max(abs(result)) > .75*h:
        raise ValueError("Invalid or excessive paired contact displacement")
    return result


class PairedFootprintAngle(FootprintAngle):
    """For near-rigid motion at 90 degrees on a fixed wall with cubic cells."""

    def measure(self, previous, current, elapsed, *, two_rows=False):
        """Estimate m/s in the lab frame. Keep all footprint matching checks."""
        if two_rows is not False:
            raise ValueError("Use FootprintAngle for flat-wall two-row inference")
        dx = self.grid.dx
        if self.theta_deg != 90. or not np.allclose(dx, dx[0], rtol=1.e-12, atol=0.):
            raise ValueError("Paired inference requires cubic cells and 90 degrees")
        line, _ = super().measure(previous, current, elapsed)
        pairs = _pairs(self, np.asarray(previous, float), np.asarray(current, float))
        shift = _interpolate(line, pairs, dx[0])
        speed = shift/elapsed
        if not np.isfinite(speed).all():
            raise ValueError("Invalid paired contact speed")
        return line, speed
