"""Signed contact speed from two resolved VOF footprints on one fixed wall."""
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from .vof import youngs
from .vof_dynamic import DynamicWallAngle
from .vof_wetting import WallAngle, plane, unit


@dataclass(frozen=True)
class Footprint:
    """One length-weighted crossing position per cut cell, in physical units."""
    cut_ids: np.ndarray
    position: np.ndarray
    outward: np.ndarray
    wall: np.ndarray
    length: np.ndarray


def _segments(tri, signed, valid, dx):
    """Integrate the intersection segments of the wall triangles with a PLIC."""
    # Classifying exact zeros on the same side gives one owner for an edge
    # shared by triangles across a transversal crossing.
    following = np.roll(signed, -1, axis=2)
    mask = (signed < 0.) != (following < 0.)
    frac = np.divide(signed, signed-following, out=np.zeros_like(signed), where=mask)
    xyz = (tri+frac[..., None]*(np.roll(tri, -1, axis=2)-tri))*dx
    first = np.sum(xyz*(mask & (signed < 0.))[..., None], axis=2)
    last = np.sum(xyz*(mask & (following < 0.))[..., None], axis=2)
    weights = np.linalg.norm(first-last, axis=2)*valid
    length = weights.sum(axis=1)
    keep = length > 1.e-10*min(dx)
    moment = ((first+last)*weights[..., None]).sum(axis=1)*.5
    return keep, length[keep], moment[keep]/length[keep, None]


def footprint(model, alpha):
    """Use the same equilibrium angle on both snapshots, without feedback."""
    g = model.grid
    a = np.asarray(alpha, dtype=float)
    if (a.shape != g.shape or not np.isfinite(a).all() or np.any((a < 0.) | (a > 1.))
            or np.any(a[~g.active] != 0.)):
        raise ValueError("Expected bounded liquid fractions on the fixed grid")
    mixed = g.partial & (a > 1.e-7) & (a < 1.-1.e-7)
    n = unit(youngs(a, g.eps)[mixed]/g.dx)
    wall = model.wall[mixed]
    t = n-wall*(n*wall).sum(axis=1, keepdims=True)
    good = (np.linalg.norm(t, axis=1) > 1.e-7) & (np.linalg.norm(wall, axis=1) > .99)
    if not good.any():
        raise ValueError("No resolved wall contact")
    mixed[mixed] = good
    wall, t = wall[good], unit(t[good])
    # Only true intersections of the prescribed plane supply displacement.
    # A pre-rotation-only anchor in the curvature fit is not such a crossing.
    fixed = WallAngle._prescribed(model, mixed, wall, t)
    vec, offset, _ = plane(g, a, mixed, fixed)
    ids = model.cut_index[mixed]
    triangles = model.tri[ids]
    signed = np.einsum('ni,ntji->ntj', vec, triangles)-offset[:, None, None]
    keep, length, local = _segments(triangles, signed, model.valid[ids], g.dx)
    if not keep.any():
        raise ValueError("No resolved PLIC intersections")
    return Footprint(ids[keep], np.argwhere(mixed)[keep]*g.dx+local,
                     t[keep], wall[keep], length)


def _quadratic(u, v, length):
    if len(u) < 4 or min(u) > -.5 or max(u) < .5:
        raise ValueError("Unbracketed or missing contact line")
    weight = np.sqrt(length)*np.exp(-.25*(u/1.4)**2)
    mat = weight[:, None]*np.column_stack((np.ones_like(u), u, u*u))
    coeff, _, rank, sv = np.linalg.lstsq(mat, weight*v, rcond=None)
    if rank != 3 or sv[0] > 100.*sv[-1]:
        raise ValueError("Ill-conditioned contact stencil")
    residual = (mat @ coeff-weight*v)/weight
    if max(abs(residual)) > .35 or abs(coeff[1]) > 1.:
        raise ValueError("Unresolved or ambiguous contact chart")
    return coeff[:2]


def _graph(line, indices, x, outward, along, wall, h):
    """Local quadratic in a common wall chart. Length weighting resists slivers."""
    ids = np.asarray(indices, dtype=int)
    ok = ((line.outward[ids] @ outward > .45) & (line.wall[ids] @ wall > .85))
    ids = ids[ok]
    delta = (line.position[ids]-x)/h
    return _quadratic(delta @ along, delta @ outward, line.length[ids]/h)


def displacement(old, now, h):
    """Outward displacement at current contacts in metres, positive on advance."""
    trees = [cKDTree(line.position) for line in (old, now)]
    # Check both directions, including loss of a well-separated component.
    for source, target in ((old, trees[1]), (now, trees[0])):
        if max(target.query(source.position)[0]) > 1.75*h:
            raise ValueError("Unmatched footprint or excessive displacement")
    groups = [tree.query_ball_point(now.position, 3.25*h, return_sorted=True)
              for tree in trees]
    shift = np.empty(len(now.length))
    for i, (x, t, w) in enumerate(zip(now.position, now.outward, now.wall)):
        along = np.cross(w, t)
        before, _ = _graph(old, groups[0][i], x, t, along, w, h)
        after, slope = _graph(now, groups[1][i], x, t, along, w, h)
        shift[i] = h*(after-before)/np.hypot(1., slope)
    if np.max(abs(shift)) > .75*h:
        raise ValueError("Contact motion exceeds the subcell tracking limit")
    return shift


def _extrapolate(model, previous, current, line, shift):
    """Linear wall intercept of two row-averaged shifts for a horizontal cut."""
    g = model.grid
    cells = np.argwhere(g.partial)
    j = cells[0, 1]
    fraction = g.eps[g.partial]
    if (model.theta_deg != 90. or not np.allclose(g.dx, g.dx[0], rtol=1.e-12, atol=0.)
            or j+1 >= g.shape[1] or np.any(cells[:, 1] != j) or not g.partial[:, j, :].all()
            or not np.all(g.eps[:, j+1, :] == 1.) or np.ptp(fraction) > 1.e-10
            or np.max(abs(model.wall[g.partial]-[0., 1., 0.])) > 1.e-9):
        raise ValueError("Two-row inference requires a flat +Y cut, cubic grid and 90 degrees")
    # The first full row has mean height depth+h/2. At 90 degrees a
    # vertical PLIC depends only on projected area. Re-use the cut-row
    # inversion on that fraction, with identical in-plane Youngs data
    # in both rows. The resulting line lives in the same horizontal chart.
    def projected(alpha):
        field = np.zeros(g.shape)
        field[:, j:j+2, :] = np.asarray(alpha)[:, j+1:j+2, :]
        return footprint(model, field)

    h = g.dx[0]
    top = projected(current)
    delta = displacement(projected(previous), top, h)
    upper = np.empty(len(shift))
    tree = cKDTree(top.position)
    for i, (x, t, w) in enumerate(zip(line.position, line.outward, line.wall)):
        ids = np.asarray(tree.query_ball_point(x, 3.25*h, return_sorted=True), dtype=int)
        ids = ids[top.outward[ids] @ t > .45]
        offset = (top.position[ids]-x)/h
        u = offset @ np.cross(w, t)
        if not len(ids) or min(np.linalg.norm(offset, axis=1)) > 1.5:
            raise ValueError("Missing corresponding upper contact stencil")
        upper[i] = h*_quadratic(u, delta[ids]/h, top.length[ids]/h)[0]
    # Evaluate the secant through (depth/2, shift) and (depth+h/2, upper)
    # at zero wall distance. This assumes the speed varies linearly.
    result = shift+(shift-upper)*fraction[0]/(1.+fraction[0])
    if max(abs(result)) > .75*h:
        raise ValueError("Extrapolated motion exceeds the subcell tracking limit")
    return result


class FootprintAngle(DynamicWallAngle):
    """Optional explicit angle feedback using the previous accepted time interval."""
    _available = None

    def measure(self, previous, current, elapsed, *, two_rows=False):
        """Return current crossings and signed lab-frame speeds in m/s."""
        if type(two_rows) is not bool:
            raise ValueError('Select two_rows with a boolean')
        if np.ndim(elapsed) or not np.isfinite(elapsed) or elapsed <= 0.:
            raise ValueError("Positive elapsed time required")
        old, now = footprint(self, previous), footprint(self, current)
        shift = displacement(old, now, max(self.grid.dx))
        if two_rows:
            shift = _extrapolate(self, previous, current, now, shift)
        speed = shift/elapsed
        if not np.isfinite(speed).all():
            raise ValueError("Invalid inferred contact speed")
        return now, speed

    @contextmanager
    def from_history(self, previous, current, elapsed, wall_velocity=(0., 0., 0.), *, two_rows=False):
        """Hold a lagged normal velocity for one transport and momentum step."""
        line, speed = self.measure(previous, current, elapsed, two_rows=two_rows)
        g = self.grid
        centers = (np.argwhere(g.partial)+.5)*g.dx
        distance, nearest = cKDTree(line.position).query(centers)
        nearest[line.cut_ids] = np.arange(len(speed))
        velocity = (speed[:, None]*line.outward)[nearest]
        with self.motion(velocity, wall_velocity):
            self._available = ((distance <= 1.75*max(g.dx)) &
                               ((self.wall[g.partial]*line.wall[nearest]).sum(axis=1) > .85))
            try:
                yield self
            finally:
                self._available = None

    def orient(self, a, directions, mixed):
        contact = super().orient(a, directions, mixed)
        if self._available is not None and not self._available[self.cut_index[contact]].all():
            raise ValueError("New contact outside the measured footprint band")
        return contact
