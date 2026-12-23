"""Filtered exact contact for near-wall chords in the saved GyroidCut interpolant."""
from fractions import Fraction
import numpy as np
from .gyroid_cut import GyroidCut, WIDTH, SHELL, PERIOD


def _r(x):
    # The geometry is defined by its stored binary64 inputs.
    return Fraction(float(x))


def exact_contact(g, start, step, stop):
    """First closed-wall contact (fraction, hit) for one already checked short chord.

    Split the chord exactly at changes of simplex. Within each interval all
    five constraints are affine. The period scaling of the implicit field is
    positive and has no effect on its root. Callers must enforce the 0.4 h
    chord limit so each family can be crossed at most once.
    """
    p = tuple(map(_r, start))
    d = tuple(map(_r, step))
    h, end = _r(g.h), _r(stop)
    zero = Fraction(0)
    times = {zero, end}

    def planes(x):
        return x + (x[0]-x[1], x[0]-x[2], x[1]-x[2])

    for a, b in zip(planes(p), planes(d)):
        if b:
            index = a//h + 1 if b > 0 else -((-a)//h) - 1
            t = (index*h-a)/b
            if 0 < t < end:
                times.add(t)
    lo_wall, hi_wall = _r(SHELL), _r(PERIOD+SHELL)

    def values(t):
        xyz = [x+t*v for x, v in zip(p, d)]
        u = [x/h for x in xyz]
        cell = [max(0, min(int(size)-1, x//1)) for x, size in zip(u, g.shape)]
        frac = [x-i for x, i in zip(u, cell)]
        last = _r(g.node_field[tuple(cell)])
        implicit = last-_r(WIDTH)
        for axis in sorted(range(3), key=frac.__getitem__, reverse=True):
            cell[axis] += 1
            node = _r(g.node_field[tuple(cell)])
            implicit += (node-last)*frac[axis]
            last = node
        return (implicit, xyz[1]-lo_wall, hi_wall-xyz[1],
                xyz[2]-lo_wall, hi_wall-xyz[2])

    ta, fa = zero, values(zero)
    if min(fa) <= 0:
        return 0., True
    for tb in sorted(times)[1:]:
        fb = values(tb)
        if min(fb) <= 0:
            root = min(a/(a-b) for a, b in zip(fa, fb) if b <= 0)
            return float(ta+(tb-ta)*root), True
        ta, fa = tb, fb
    return float(end), False


def grazing_rows(g, rows, points, field):
    """Select uncertain chords without using the filter width as a sticking radius."""
    if type(g) is not GyroidCut:
        return np.empty(0, dtype=int)
    # Also catch poorly conditioned shallow crossings at the end of a
    # short segment. This is a filter for extra work, not an error bound.
    scale = np.maximum(g.h, np.max(np.abs(points), axis=1))
    close = np.abs(field) <= np.sqrt(np.finfo(float).eps)*scale
    return np.unique(rows[close])
