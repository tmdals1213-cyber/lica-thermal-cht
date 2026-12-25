"""Opt-in conditioning for an isolated Cartesian vertex near an immersed wall."""
import numpy as np
from scipy.ndimage import minimum_filter

from .gyroid_cut import CORNERS, positive_simplex


def prepare(level, mode):
    """Resolve isolated zero contacts once at shared nodes, before any cuts."""
    if mode not in ('local', 'roundoff'):
        raise ValueError("Expected strict, local or roundoff vertex mode")
    field = level.copy()
    snapped = np.zeros(field.shape, bool)
    if mode == 'roundoff':
        neighbours = np.ones((3, 3, 3), bool)
        neighbours[1, 1, 1] = False
        scale = minimum_filter(abs(field), footprint=neighbours, mode='constant', cval=0.)
        snapped = (field != 0.) & (abs(field) <= 32.*np.finfo(float).eps*scale)
        # Limit snapping to interior, transverse crossings. A near-zero
        # extremum or pair of adjacent small levels can encode a real film.
        for axis in range(3):
            left = np.roll(field, 1, axis)
            right = np.roll(field, -1, axis)
            snapped &= ((left > 0.) & (right < 0.)) | ((left < 0.) & (right > 0.))
        field[snapped] = 0.
    if np.any(field == 0.):
        counts = np.lib.stride_tricks.sliding_window_view(field == 0., (2, 2, 2))
        if np.any(counts.sum(axis=(-1, -2, -3)) > 1):
            raise ValueError("Only isolated zero vertices are supported")
    record = dict(mode=mode, exact_zero_nodes=int(np.sum(level == 0.)),
                  snapped_nodes=int(snapped.sum()),
                  max_level_change=float(np.max(abs(level[snapped]), initial=0.)))
    return field, record


def measure(points, levels):
    """Use edge ratios for a simplex with one positive vertex."""
    result = positive_simplex(points, levels)[0]
    single = (levels > 0.).sum(axis=1) == 1
    if single.any():
        rows = levels[single]
        apex = rows.max(axis=1, keepdims=True)
        # The parent is a unit cube tetrahedron or a unit square triangle.
        # Ratios avoid differences of nearly coincident physical coordinates.
        ratios = apex/np.where(rows > 0., apex, apex-rows)
        result[single] = ratios.prod(axis=1)/(6. if rows.shape[1] == 4 else 2.)
        if np.any(result[single] <= 0.):
            raise ValueError("Unrepresentable positive simplex measure")
    return result


def _scales(levels):
    """Return affected rows and inverse dilation factors, all powers of two."""
    ids = np.flatnonzero((levels > 0.).sum(axis=1) == 1)
    rows = levels[ids]
    peak = rows.max(axis=1)
    other = np.partition(rows, -2, axis=1)[:, -2]
    longest = peak/(peak-other)
    use = longest < 1./64.
    if np.any(longest[use] < np.cbrt(np.finfo(float).tiny)):
        raise ValueError("Corner volume outside the supported floating-point range")
    exponent = np.frexp(longest[use])[1]
    return ids[use], np.ldexp(np.ones(len(exponent)), exponent+1)


class VertexPLIC:
    """Use the original PLIC in a dilated frame for one-positive-corner cuts.

    Slab and liquid fractions are relative to open volume and invariant
    under this homothety. The absolute plane offset is rounded on return.
    Use the reconstructed fraction and fluxes from the local frame.
    """
    def __init__(self, kernel):
        self.base = kernel
        self.meta = kernel.meta
        self.workers = kernel.workers

    def sweep(self, normal, levels, alpha, slabs, axis):
        g = np.asarray(levels, dtype=float)
        if g.ndim != 2 or g.shape[1] != 8 or not np.isfinite(g).all():
            raise ValueError("Expected eight finite signed levels per cell")
        ids, inverse = _scales(g)
        if not len(ids):
            return self.base.sweep(normal, levels, alpha, slabs, axis, relative_slabs=True)
        # Add the same constant to all eight values. Within each tetrahedron
        # touching the apex this stretches every cut edge by 1/inverse.
        # The farthest crossing stays within half the edge. No other
        # tetrahedron can acquire a positive vertex.
        transformed = g.copy()
        positive = g[ids].max(axis=1)
        transformed[ids] += (positive/inverse-positive)[:, None]
        if np.any((transformed[ids] > 0.).sum(axis=1) != 1):
            raise ValueError("Dilation changed the open vertex set")
        out = self.base.sweep(normal, transformed, alpha, slabs, axis, relative_slabs=True)
        direction = np.asarray(normal, dtype=float)[ids]
        m = direction/abs(direction).sum(axis=1, keepdims=True)
        center = (m*CORNERS[np.argmax(g[ids], axis=1)]).sum(axis=1)
        out[ids, 2] *= inverse**3
        out[ids, 3] = center+inverse*(out[ids, 3]-center)
        if np.any(out[ids, 2] <= 0.) or not np.isfinite(out[ids]).all():
            raise ValueError("Invalid reconstructed corner volume or offset")
        return out
