"""Optional continuous inner and outer wall schedules for an annular march."""
import numpy as np

from .water_cht import WaterLaw
from .water_crossmarch import solve


def _axis(values):
    x = np.asarray(values, dtype=float)
    if x.ndim != 1 or len(x) < 2 or not np.isfinite(x).all():
        raise ValueError('Expected at least two finite positions')
    widths = np.diff(x)
    if not np.isfinite(widths).all() or (widths <= 0.).any():
        raise ValueError('Positions must increase strictly')
    return x


def slab_walls(x_m, knots_m, pairs_K):
    """Exact length averages of a piecewise linear temperature on each wall.

    Both schedules share a knot axis. Extra knots can lie outside the march,
    but the entire prescribed profile must lie in the liquid table. No
    extrapolation. Inner wall first, outer second.
    """
    x = _axis(x_m)
    knots = _axis(knots_m)
    pairs = WaterLaw().check(pairs_K)
    if pairs.shape != (len(knots), 2):
        raise ValueError('Supply one inner and outer wall pair per knot')
    if knots[0] > x[0] or knots[-1] < x[-1]:
        raise ValueError('The wall profile must cover the march')
    s = np.union1d(x, knots[(knots > x[0]) & (knots < x[-1])])
    values = np.column_stack([np.interp(s, knots, row) for row in pairs.T])
    avg = np.empty((len(x)-1, 2))
    start = np.searchsorted(s, x)
    for j, (a, b) in enumerate(zip(start[:-1], start[1:])):
        # Convex means avoid large differences of cumulative wall integrals.
        weights = np.diff(s[a:b+1])/(x[j+1]-x[j])
        avg[j] = np.average(.5*(values[a:b]+values[a+1:b+1]), axis=0, weights=weights)
        # At a table endpoint a weighted sum can miss the endpoint by an ulp.
        same = np.all(values[a:b+1] == values[a], axis=0)
        avg[j, same] = values[a, same]
    return avg


def march(model, x_m, inlet_K, knots_m, pairs_K, *, freeze_K=None, relax=1., max_iter=50):
    """Keep the original momentum, heat, mass and acceptance checks in solve."""
    walls = slab_walls(x_m, knots_m, pairs_K)
    result = solve(model, x_m, inlet_K, walls, freeze_K=freeze_K,
                   relax=relax, max_iter=max_iter)
    result['slab_wall_K'] = walls
    return result
