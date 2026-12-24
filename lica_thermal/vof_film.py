"""Opt-in height reconstruction for continuous films on an immersed floor.

The y columns must contain one wetted floor, liquid and then gas. The
sidewalls have a reflected height (zero outward slope). This is a geometry
operator for the existing VOF solver, with no depth-averaged flow closure.
"""
import numpy as np


class FilmPlanarityError(ValueError):
    """The flat-film closure rejected a column field. No volume was edited."""

    def __init__(self, diagnostics):
        super().__init__("Flat-film transport needs a planar floor and level liquid surface")
        self.diagnostics = diagnostics


def level_metrics(film, alpha):
    """Report the same gate used by flat transport, including occupancy."""
    eta, _, _, _ = film.geometry(alpha)
    wet = alpha > 0
    return dict(floor_span_m=float(np.ptp(film.floor)), level_span_m=float(np.ptp(eta)),
                limit_m=float(film.roundoff), wet_vent_cells=int(wet[:, -1, :].sum()),
                support_mismatches=int(np.count_nonzero(wet != wet[0, :, 0][None, :, None])))


def flat_layer_depths(g, alpha):
    """Lengths of liquid and gas segments in a sharp, horizontal film."""
    info = level_metrics(WettedFilm(g), alpha)
    if (info['wet_vent_cells'] or info['floor_span_m'] > info['limit_m']
            or info['level_span_m'] > info['limit_m'] or info['support_mismatches']):
        raise FilmPlanarityError(info)
    upper_wet = alpha[:, 1:, :] > 0
    if np.any(upper_wet & g.active[:, :-1, :] & (alpha[:, :-1, :] < 1.-1.e-12)):
        raise ValueError("Flat-film transport requires a sharp liquid column")
    area = g.dx[0]*g.dx[2]
    return g.vol*alpha/area, g.vol*(1.-alpha)/area


class WettedFilm:
    """Use as the wetting argument of ClosedTwoPhase for an unbroken film."""

    def __init__(self, grid):
        self.grid = grid
        nx, ny, nz = grid.shape
        hx, hy, hz = grid.dx
        if min(nx, nz) < 3 or ny < 2:
            raise ValueError("Film reconstruction requires at least a 3 by 2 by 3 grid")
        self.depth = ny * hy
        self.area = hx * hz
        self.roundoff = 64*np.spacing(self.depth)
        self.floor = np.zeros((nx, nz, 2, 2))
        if grid.levels is not None:
            # The same two triangles per base square as embedded_grid.
            # Require the vertical level convention so vertex heights and
            # the volume-derived column height have the same geometry.
            level = grid.levels
            for i in range(2):
                for k in range(2):
                    delta = level[..., i, 1, k] - level[..., i, 0, k]
                    if np.max(abs(delta - hy)) > self.roundoff:
                        raise ValueError("Use a floor with nodal levels y - H(x,z)")
            self.floor = -level[:, 0, :, :, 0, :].copy()
            if self.floor.min() < 0 or self.floor.max() >= self.depth:
                raise ValueError("The immersed floor must lie inside the vertical domain")
        mean = (2*self.floor[..., 0, 0] + self.floor[..., 0, 1] +
                self.floor[..., 1, 0] + 2*self.floor[..., 1, 1])/6.
        self.base = self.depth - grid.vol.sum(axis=1)/self.area
        if np.max(abs(self.base - mean)) > self.roundoff:
            raise ValueError("Floor geometry disagrees with column volumes")
        self.last = {}

    def geometry(self, a):
        """Return column mean surface level, slopes and signed curvature in SI."""
        g = self.grid
        if (a.shape != g.shape or not np.isfinite(a).all() or a.min() < -1.e-12
                or a.max() > 1.+1.e-12 or np.any(a[~g.active] != 0)):
            raise ValueError("Invalid film volume fractions")
        if np.any(a[:, -1, :] > 1.e-7):
            raise ValueError("Film requires a gas layer above the interface")
        # Do not turn a detached drop or a gas pocket into a film by summing it.
        if np.any((np.diff(a, axis=1) > 1.e-7) & g.active[:, :-1, :]):
            raise ValueError("Disconnected or overturned liquid column")
        hx, hy, hz = g.dx
        thickness = (g.vol*a).sum(axis=1)/self.area
        if thickness.min() <= self.roundoff:
            raise ValueError("Dry column requires a contact-line model")
        eta = self.base + thickness
        # Suppress floating-point noise in derivatives only. No VOF repair.
        h = np.pad(eta-eta.mean(), 1, mode='edge')
        if np.ptp(eta) <= self.roundoff:
            h.fill(0.)
        mid = h[1:-1, 1:-1]
        xm, xp = h[:-2, 1:-1], h[2:, 1:-1]
        zm, zp = h[1:-1, :-2], h[1:-1, 2:]
        x = (xp-xm)/(2*hx)
        z = (zp-zm)/(2*hz)
        xx = (xp-2*mid+xm)/hx**2
        zz = (zp-2*mid+zm)/hz**2
        xz = (h[2:, 2:]-h[2:, :-2]-h[:-2, 2:]+h[:-2, :-2])/(4*hx*hz)
        kappa = -((1+z*z)*xx - 2*x*z*xz + (1+x*x)*zz)/(1+x*x+z*z)**1.5
        # The reconstructed tangent plane must clear both solid triangles.
        clearance = min(float((eta + (i-.5)*hx*x + (k-.5)*hz*z -
                               self.floor[..., i, k]).min())
                        for i in range(2) for k in range(2))
        if clearance <= self.roundoff:
            raise ValueError("Reconstructed surface intersects the floor")
        if not np.isfinite(kappa).all() or np.max(abs(kappa))*max(hx, hz) > 2.:
            raise ValueError("Unresolved film curvature")
        self.last = dict(contact_count=0, min_clearance_m=clearance,
                         min_depth_cells=float(thickness.min()/hy),
                         subcell_columns=int((thickness < hy).sum()),
                         max_abs_curvature_m_inv=float(np.max(abs(kappa))))
        return eta, x, z, kappa

    def orient(self, a, directions, mixed):
        """Override the normal in PLIC transport, phase area and surface stress."""
        _, x, z, _ = self.geometry(a)
        i, _, k = np.nonzero(mixed)
        directions[mixed] = np.column_stack((-x[i, k], np.ones(i.size), -z[i, k]))*self.grid.dx
        return np.zeros_like(mixed, dtype=bool)

    def curvature(self, a):
        """Extend the column curvature onto the three sets of interior MAC faces."""
        _, _, _, c = self.geometry(a)
        nx, ny, nz = self.grid.shape
        return [np.broadcast_to(.5*(c[:-1]+c[1:])[:, None, :], (nx-1, ny, nz)),
                np.broadcast_to(c[:, None, :], (nx, ny-1, nz)),
                np.broadcast_to(.5*(c[:, :-1]+c[:, 1:])[:, None, :], (nx, ny, nz-1))]
