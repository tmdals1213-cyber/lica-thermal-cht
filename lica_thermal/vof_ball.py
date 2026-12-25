"""Initialize VOF by the intersection volume of a ball and the open cut cells."""
import numpy as np

from .gyroid_cut import CORNERS, TETS, positive_simplex


def _dot(a, b):
    return np.einsum('...i,...i->...', a, b)


def _edge(a, b, n, d):
    """Oriented face fan, in radius units. Vertices are relative to the plane foot."""
    # Split the directed edge at its crossings of the circle of radius
    # sqrt(1-d²). Inside, the fan volume is d times its signed area / 3.
    v = b-a
    vv = _dot(v, v)
    t = np.divide(-_dot(a, v), vv, out=np.zeros_like(vv), where=vv > 0.)
    foot = a+t[:, None]*v
    gap = 1.-d*d-_dot(foot, foot)
    span = np.sqrt(np.divide(np.maximum(gap, 0.), vv, out=np.zeros_like(vv), where=vv > 0.))
    hi = np.clip(t+span, 0., 1.)
    lo = np.clip(t-span, 0., 1.)
    use = hi > lo

    def outside(p, q, normal, height):
        # Flux of the inverse-square field equals solid angle / 3.
        # Replace the inner circular sector by the linear field's flux.
        z = abs(height)
        cross = _dot(np.cross(p, q), normal)
        dot = _dot(p, q)
        rp = np.sqrt(z*z+_dot(p, p))
        rq = np.sqrt(z*z+_dot(q, q))
        omega = 2.*np.arctan2(cross, (rp+z)*(rq+z)+dot)
        angle = np.arctan2(cross, dot)
        sector = .5*np.maximum(1.-z, 0.)**2*(2.+z)
        return np.sign(height)*(omega-angle*sector)/3.

    value = np.zeros_like(d)
    for mask, left, right in ((~use, None, None), (use & (lo > 0.), None, lo),
                               (use & (hi < 1.), hi, None)):
        if not mask.any():
            continue
        p = a[mask] if left is None else a[mask]+left[mask, None]*v[mask]
        q = b[mask] if right is None else a[mask]+right[mask, None]*v[mask]
        value[mask] += outside(p, q, n[mask], d[mask])
    return value+d*(hi-lo)*_dot(np.cross(a, b), n)/6.


def _face(vertices, normal):
    """Flux through an outward-oriented planar polygon."""
    d = _dot(vertices[:, 0], normal)
    points = vertices-d[:, None, None]*normal[:, None, :]
    return sum(_edge(points[:, i-1], points[:, i], normal, d)
               for i in range(points.shape[1]))


def _clip(points, levels):
    """Group open polygons by sign pattern without changing triangle winding."""
    code = (levels > 0.).astype(int) @ np.array([1, 2, 4])
    for pattern in np.unique(code):
        if not pattern:
            continue
        mask = code == pattern
        p, level = points[mask], levels[mask]
        polygon = []
        for i in range(3):
            j = (i+1) % 3
            keep = bool(pattern & (1 << i))
            if keep:
                polygon.append(p[:, i])
            if keep != bool(pattern & (1 << j)):
                t = level[:, i]/(level[:, i]-level[:, j])
                polygon.append(p[:, i]+t[:, None]*(p[:, j]-p[:, i]))
        yield mask, np.stack(polygon, axis=1)


def _volume(origin, width, levels):
    """Divergence integral on six box faces and the embedded boundary."""
    xyz = origin[:, None, :]+CORNERS*width
    result = np.zeros(len(origin))
    for axis in range(3):
        u, v = (axis+1) % 3, (axis+2) % 3
        for side in (0, 1):
            # Both triangles share the 00 -> 11 diagonal used by the grid.
            indices = np.flatnonzero(CORNERS[:, axis] == side)
            key = CORNERS[indices, u]+2*CORNERS[indices, v]
            order = [0, 1, 3, 2] if side else [0, 2, 3, 1]
            ids = indices[np.argsort(key)[order]]
            normal = np.broadcast_to((2*side-1)*np.eye(3)[axis], origin.shape)
            if levels is None:
                result += _face(xyz[:, ids], normal)
                continue
            for tri in (ids[[0, 1, 2]], ids[[0, 2, 3]]):
                for mask, polygon in _clip(xyz[:, tri], levels[:, tri]):
                    result[mask] += _face(polygon, normal[mask])
    if levels is not None:
        # For positive fluid levels the outward wall direction is -grad(level).
        for tet in TETS:
            values = levels[:, tet]
            vertices = CORNERS[tet]*width
            matrix = vertices[1:]-vertices[0]
            gradient = (values[:, 1:]-values[:, :1]) @ np.linalg.inv(matrix).T
            local = np.broadcast_to(vertices, (len(values), 4, 3))
            for ids, _, _, patch in positive_simplex(local, values, True)[2]:
                n = -gradient[ids]
                n /= np.linalg.norm(n, axis=1)[:, None]
                raw = np.cross(patch[:, 1]-patch[:, 0], patch[:, 2]-patch[:, 0])
                factor = np.sign(_dot(raw, n))
                result[ids] += factor*_face(patch+origin[ids, None, :], n)
    return result


_EDGES = np.array(sorted({tuple(sorted((i, j))) for tet in TETS
                          for i in tet for j in tet if i < j}))


def _classify(origin, width, levels):
    """Bound the open region by its positive vertices and zero-level crossings."""
    # A near-empty cut cell can be a pure phase even when the ball cuts
    # its Cartesian box. Avoid subtracting almost equal face fluxes there.
    vertices = origin[:, None, :]+CORNERS*width
    i, j = _EDGES.T
    cross = (levels[:, i] > 0.) != (levels[:, j] > 0.)
    frac = np.divide(levels[:, i], levels[:, i]-levels[:, j],
                     out=np.zeros(cross.shape), where=cross)
    points = np.concatenate((vertices, vertices[:, i]+frac[..., None]*(
        vertices[:, j]-vertices[:, i])), axis=1)
    valid = np.column_stack((levels > 0., cross))
    full = np.all((_dot(points, points) <= 1.) | ~valid, axis=1)
    # A supporting plane normal to the open vertex mean certifies
    # exclusion. A failed test simply leaves the cell for integration.
    direction = np.sum(points*valid[..., None], axis=1)
    length = np.linalg.norm(direction, axis=1)
    proj = np.einsum('nei,ni->ne', points, direction)
    empty = (length > 0.) & np.all((proj >= length[:, None]) | ~valid, axis=1)
    return full, empty


def sphere_fraction(grid, center, radius):
    """Return liquid fraction of open volume and roundoff diagnostics.

    Coordinates in metres start at the lower grid corner. The ball is
    clipped by the box and the grid's piecewise-linear immersed solid.
    This is an initial condition, with no changes to the time integrator.
    """
    c = np.asarray(center, dtype=float)
    if (c.shape != (3,) or not np.isfinite(c).all() or np.ndim(radius)
            or not np.isfinite(radius) or radius <= 0.):
        raise ValueError("Finite center and positive radius required")
    a = np.zeros(grid.shape)
    affected = 0
    repair = 0.
    max_repair = 0.
    # Limit the coordinate lists to the bounding box of the ball.
    lo = np.clip(np.floor((c-radius)/grid.dx), 0, grid.shape).astype(int)
    hi = np.clip(np.ceil((c+radius)/grid.dx), 0, grid.shape).astype(int)
    region = tuple(slice(i, j) for i, j in zip(lo, hi))
    index = lo+np.argwhere(grid.active[region])
    delta = abs((index+.5)*grid.dx-c)
    full = np.linalg.norm(delta+.5*grid.dx, axis=1) <= radius
    hit = np.linalg.norm(np.maximum(delta-.5*grid.dx, 0.), axis=1) < radius
    a[tuple(index[full].T)] = 1.
    mixed = index[hit & ~full]
    cuts = mixed[grid.partial[tuple(mixed.T)]]
    free = mixed[~grid.partial[tuple(mixed.T)]]
    needs = []
    for start in range(0, len(cuts), 1024):
        subset = cuts[start:start+1024]
        signs = grid.levels[tuple(subset.T)].reshape(-1, 8)
        inside, outside = _classify((subset*grid.dx-c)/radius, grid.dx/radius, signs)
        a[tuple(subset[inside].T)] = 1.
        needs.append(subset[~(inside | outside)])
    active_cuts = np.concatenate(needs) if needs else cuts
    for cut, cells in ((False, free), (True, active_cuts)):
        for start in range(0, len(cells), 1024):
            ids = cells[start:start+1024]
            selected = tuple(ids.T)
            levels = grid.levels[selected].reshape(-1, 8) if cut else None
            vol = _volume((ids*grid.dx-c)/radius, grid.dx/radius, levels)*float(radius)**3
            open_volume = grid.vol[selected]
            value = vol/open_volume
            if not np.isfinite(value).all() or min(value) < -1.e-9 or max(value) > 1.+1.e-9:
                raise ValueError("Sphere integration lost cut-cell accuracy")
            bounded = np.clip(value, 0., 1.)
            correction = abs(value-bounded)
            repair += float(correction @ open_volume)
            max_repair = max(max_repair, float(max(correction)))
            affected += int(np.count_nonzero(correction))
            a[selected] = bounded
    return a, dict(integrated_cells=len(free)+len(active_cuts), cut_cells=len(active_cuts),
                   certified_pure_cuts=len(cuts)-len(active_cuts),
                   repaired_cells=affected, max_fraction_repair=max_repair,
                   absolute_repair_m3=repair, liquid_m3=float(np.sum(a*grid.vol)))
