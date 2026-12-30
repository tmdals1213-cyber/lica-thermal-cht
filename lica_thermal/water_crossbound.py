"""Optional conservative entrance correction for backward annular heat steps."""
from copy import copy

import numpy as np
from scipy.sparse import coo_matrix

from .water_crossheat import CrossHeat
from .water_crossmu import CrossMu


class BoundedHeat:
    """Retry a source-free step with positive normal resistances on a patch.

    The existing CrossHeat object remains unchanged. Transverse upwinding
    and both axial velocity profiles are identical in each solve. The
    diagonal replacement loses multi-point accuracy on skew elements.
    """

    def __init__(self, heat):
        if not isinstance(heat, CrossHeat):
            raise ValueError('Expected the RT0 heat operator')
        self.base = heat
        self.flow = f = heat.flow
        self.law = heat.law
        b = f.section.bore
        p = b.points[b.tri]
        edges = np.roll(p, 1, axis=1)-np.roll(p, -1, axis=1)
        length2 = (edges**2).sum(axis=2)
        # Normal centroid-to-edge distance / edge length = 2 area/(3 length^2).
        self.resistance = (2./3.)*b.weight[:, None]/length2
        if not np.isfinite(self.resistance).all() or self.resistance.min() <= 0.:
            raise ValueError('Invalid triangle resistance')
        self.local = np.zeros((f.n, 3, 3))
        for j in range(3):
            mid = .5*(p[:, j]+p[:, (j+1) % 3])
            delta = mid[:, None, :]-p
            self.local += (delta @ delta.transpose(0, 2, 1))/(12*b.weight[:, None, None])
        self.adjacent = (abs(f.B) @ abs(f.B.T)).tocsr()
        self.rows = np.arange(3*f.n).reshape(-1, 3)

    def mixed_gram(self, patch):
        """Replace local element blocks before assembly of shared edge fluxes."""
        mask = np.asarray(patch)
        if mask.dtype != bool or mask.shape != (self.flow.n,):
            raise ValueError('Expected one boolean per triangle')
        blocks = self.local.copy()
        blocks[mask] = self.resistance[mask, :, None]*np.eye(3)
        ids = self.rows
        matrix = coo_matrix((blocks.ravel(), (np.repeat(ids, 3, axis=1).ravel(),
                                              np.tile(ids, (1, 3)).ravel()))).tocsr()
        transform = self.base.transform
        return (transform.T @ matrix @ transform).tocsr()

    def advance(self, u0, u1, dx_m, inlet_K, wall_K, source_W_m3, *,
                reference_K=303.15, scheme='backward'):
        """Use only for backward source-free transport with in-table temperatures."""
        if scheme != 'backward' or np.any(np.asarray(source_W_m3) != 0.):
            raise ValueError('Bounded option supports source-free backward steps only')
        inlet, wall = self.law.check(inlet_K), self.law.check(wall_K)
        if inlet.shape != (self.flow.n,) or wall.shape != (2,):
            raise ValueError('Expected inlet triangles and two walls')
        lo = float(min(inlet.min(), wall.min()))
        hi = float(max(inlet.max(), wall.max()))
        operator = copy(self.base)
        mask = np.zeros(self.flow.n, bool)
        passes = []
        for sweep in range(6):
            out = operator.advance(u0, u1, dx_m, inlet, wall, source_W_m3,
                                   reference_K=reference_K, scheme=scheme)
            t = out['outlet_K']
            bad = (t < lo-1.e-9) | (t > hi+1.e-9)
            passes.append(dict(changed=int(mask.sum()), outside=int(bad.sum()),
                               min_K=float(t.min()), max_K=float(t.max()),
                               imbalance_W=out['imbalance_W']))
            if not bad.any():
                q = self.flow.axial(u1)[0]
                area = self.flow.section.bore.weight
                out['correction'] = dict(passes=passes, limits_K=(lo, hi), mask=mask,
                    area_fraction=float(area[mask].sum()/area.sum()),
                    volume_fraction=float(q[mask].sum()/q.sum()))
                return out
            if mask.all():
                break
            # Grow on both sides of the offending edges. If a violation
            # persists within an existing patch, expand the patch by one ring.
            grown = mask | bad | ((self.adjacent @ bad) > 0.)
            if np.array_equal(grown, mask):
                grown |= (self.adjacent @ mask) > 0.
            if sweep == 4:
                grown[:] = True
            mask = grown
            operator.gram = self.mixed_gram(mask)
        raise RuntimeError(f'Unbounded diagonal heat solve {passes[-1]}')


class BoundedMu(CrossMu):
    """Opt into bounded heat solves within the existing viscosity iteration."""

    def __init__(self, section):
        super().__init__(section)
        self.heat = BoundedHeat(self.heat)
