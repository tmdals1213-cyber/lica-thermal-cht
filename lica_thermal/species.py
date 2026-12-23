"""Dilute species on Cartesian cut cells, SI units.

A fixed-geometry fast path for repeated RHS solves and a moving-mass adapter.
Arrays start with the *fluid region* index, then x,y,z. Regions never share a
species DOF, even when they occupy the same background cell. Diffusion uses
positive two-point conductances along the face axis, not a high-order
non-orthogonal correction. No reaction or momentum feedback is implied.
"""
from dataclasses import dataclass
import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import splu

from .material_scalar import material_scalar_step


def _fraction(x, label):
    if not np.isfinite(x).all() or np.any(x < 0) or np.any(x > 1 + 5e-13):
        raise ValueError(f"{label} must be a finite mass fraction in [0,1]")


def _check_edges(edges, shape):
    i, j, k = map(np.asarray, edges)
    if (i.ndim != 1 or j.shape != i.shape or k.shape != i.shape or
            i.dtype.kind not in "iu" or j.dtype.kind not in "iu" or
            np.any(i < 0) or np.any(j < 0) or np.any(i >= np.prod(shape)) or
            np.any(j >= np.prod(shape)) or not np.isfinite(k).all() or np.any(k < 0)):
        raise ValueError("Invalid species links")
    block = np.prod(shape[1:])
    if np.any(i // block != j // block):
        raise ValueError("Species diffusion through a separating wall")
    if np.any(i == j):
        raise ValueError("Self-link")
    return i, j, k


def moving_species_step(y, old_mass_kg, new_mass_kg, face_mass_kg, dt_s, *,
                        inflow, exchange=None, linear_solver=None,
                        supply_kg_s=None, sink_kg_s=None):
    """Use LICA's moving-phase operator with unit capacity and optional wall exchange.

    face_mass_kg already includes dt and face aperture. Each axis may carry a
    (positive, negative) pair for reversals. exchange is in kg/s.
    """
    mo, mn = np.asarray(old_mass_kg), np.asarray(new_mass_kg)
    _fraction(np.asarray(y)[mo > 0], "old Y")
    bc = np.asarray(inflow, dtype=float)
    _fraction(bc[~np.isnan(bc)], "inflow")
    if exchange is not None:
        _check_edges(exchange, mo.shape)
    yn, r = material_scalar_step(
        y, mo, mn, face_mass_kg, np.ones(len(mo)), dt_s, exchange=exchange,
        inflow_K=bc, linear_solver=linear_solver, reference_value=0.,
        power_W=supply_kg_s, linear_sink=sink_kg_s)
    _fraction(yn[mn > 0], "new Y")
    return yn, dict(delta_species_kg=r["stored_quantity_change"],
                    external_species_kg=r["net_external_quantity"],
                    defect_kg=r["balance_defect"],
                    max_gcl=r["max_phase_mass_relative_defect"],
                    opened=r["newly_occupied_phase_cells"],
                    emptied=r["newly_emptied_phase_cells"])


def diffusion_links(volume, centroids, areas, rho_D):
    """Cell-centered rho*D_eff [kg/(m s)] with resistances in series."""
    v = np.asarray(volume)
    c = np.asarray(centroids)
    gamma = np.broadcast_to(rho_D, v.shape)
    if v.ndim != 4 or c.shape != v.shape+(3,) or len(areas) != 3:
        raise ValueError("Cut-cell geometry must include each region, x,y,z")
    if not np.isfinite(v).all() or np.any(v < 0):
        raise ValueError("Invalid fluid volume")
    if np.any(gamma[v > 0] < 0) or not np.isfinite(gamma[v > 0]).all():
        raise ValueError("Invalid diffusivity")
    ids = np.arange(v.size).reshape(v.shape)
    links = []
    for d, area in enumerate(areas):
        ax = d+1
        expected = list(v.shape)
        expected[ax] += 1
        if list(area.shape) != expected or not np.isfinite(area).all() or np.any(area < 0):
            raise ValueError("Invalid open face area")
        def at(s):
            return (slice(None),)*ax+(s,)
        l, r = at(slice(None, -1)), at(slice(1, None))
        a = area[at(slice(1, -1))]
        active = (a > 0) & (v[l] > 0) & (v[r] > 0)
        if np.any((a > 0) & ~active):
            raise ValueError("Open internal face touches an absent region")
        active &= (gamma[l] > 0) & (gamma[r] > 0)
        u, w = gamma[l][active], gamma[r][active]
        h = c[..., d][r][active]-c[..., d][l][active]
        if not np.isfinite(h).all() or np.any(h <= 0):
            raise ValueError("Nonpositive centroid separation")
        # Harmonic face coefficient (midpoint approximation on cut cells).
        links.append((ids[l][active], ids[r][active], 2*a[active]/(h*(1/u+1/w))))
    return tuple(np.concatenate(group) for group in zip(*links))


@dataclass(frozen=True)
class Wall:
    """One entry per wet facet. Positive flux means vapor joins liquid."""
    cells: np.ndarray       # full flattened fluid-region indexing
    kg_s: np.ndarray        # conductance incl. facet area
    equilibrium: np.ndarray # interfacial mass fraction


class FixedTransport:
    """Conservative implicit upwind Euler for time-independent mass flux.

    Rebuild when mass, geometry, face flux, conductance, or dt changes.
    Pass dt_s=None for a steady solve with an anchor in every component.
    Boundary values shape (regions,3,2) include all incoming backflow.
    """
    def __init__(self, mass_kg, face_kg_s, areas, links, dt_s, *, wall=None):
        m = np.asarray(mass_kg, float)
        if (m.ndim != 4 or not np.isfinite(m).all() or np.any(m < 0) or
                not np.any(m > 0) or len(face_kg_s) != 3 or len(areas) != 3):
            raise ValueError("Invalid mass or Cartesian face count")
        if dt_s is not None and (not np.isfinite(dt_s) or dt_s <= 0):
            raise ValueError("Invalid timestep")
        self.dt = dt_s
        self.shape = m.shape
        self.present = m > 0
        self.mass = m[self.present]
        n = self.mass.size
        ids = np.full(m.shape, -1, dtype=np.int64)
        ids[self.present] = np.arange(n)
        self.region = np.nonzero(self.present)[0]
        self.count = len(m)
        self.boundary = []
        self.out = np.zeros(n)
        div, through = np.zeros_like(m), np.zeros_like(m)
        rows, cols, data = [], [], []
        for d, (q, a) in enumerate(zip(face_kg_s, areas)):
            ax = d+1
            expected = list(m.shape)
            expected[ax] += 1
            if (list(q.shape) != expected or q.shape != a.shape or
                    not np.isfinite(q).all() or not np.isfinite(a).all() or
                    np.any(a < 0) or np.any((a == 0) & (q != 0))):
                raise ValueError("Flux on closed face or invalid staggered array")
            div += np.diff(q, axis=ax)
            def at(s):
                return (slice(None),)*ax+(s,)
            left, right = at(slice(None, -1)), at(slice(1, None))
            through += abs(q[left])+abs(q[right])
            f = q[at(slice(1, -1))]
            use = f != 0
            i, j, f = ids[left][use], ids[right][use], f[use]
            if np.any(i < 0) or np.any(j < 0):
                raise ValueError("Transport crosses absent fluid")
            up, down = np.where(f > 0, i, j), np.where(f > 0, j, i)
            rows.extend([up, down])
            cols.extend([up, up])
            data.extend([abs(f), -abs(f)])
            for side, index in enumerate([0, -1]):
                b = q[at(index)]*(2*side-1)
                cells = ids[at(index)]
                if np.any((cells < 0) & (b != 0)):
                    raise ValueError("Boundary flux outside fluid")
                sel = b < 0
                incoming = cells[sel]
                self.boundary.append((incoming, self.region[incoming], d, side, -b[sel]))
                np.add.at(self.out, cells[b > 0], b[b > 0])
        mx = lambda a: np.max(abs(a).reshape(len(m), -1), axis=1)
        self.gcl = mx(div)/np.maximum(mx(through), 1.e-300)
        if np.any(self.gcl > 2.e-9):
            raise ValueError(f"Stationary mass balance failed {self.gcl}")
        i, j, k = _check_edges(links, self.shape)
        i, j = ids.flat[i], ids.flat[j]
        if np.any(i < 0) or np.any(j < 0):
            raise ValueError("Diffusion through absent region")
        rows.extend([i, j, i, j])
        cols.extend([i, j, j, i])
        data.extend([k, k, -k, -k])
        self.storage = self.mass/self.dt if self.dt is not None else np.zeros(n)
        self.wall_source = np.zeros(n)
        self.wall_sink = np.zeros(n)
        self.facets = None
        if wall is not None:
            cell, coeff, eq = (np.asarray(x) for x in (wall.cells, wall.kg_s, wall.equilibrium))
            if (cell.ndim != 1 or cell.dtype.kind not in "iu" or np.any(cell < 0)
                    or np.any(cell >= m.size) or coeff.shape != cell.shape
                    or eq.shape != cell.shape or not np.isfinite(coeff).all() or np.any(coeff < 0)):
                raise ValueError("Invalid wall law")
            _fraction(eq, "wall Y")
            cell = ids.flat[cell]
            if np.any(cell < 0):
                raise ValueError("Wall outside fluid")
            self.facets = cell, coeff.copy(), eq.copy()
            np.add.at(self.wall_source, cell, coeff*eq)
            np.add.at(self.wall_sink, cell, coeff)
        a = coo_matrix((np.concatenate(data), (np.concatenate(rows), np.concatenate(cols))),
                       shape=(n, n)).tocsc()
        self.a = a + diags(self.storage + self.out + self.wall_sink, format="csc")
        if self.dt is None:
            from scipy.sparse.csgraph import connected_components
            _, labels = connected_components(self.a, directed=False)
            if np.any(np.bincount(labels, weights=self.out+self.wall_sink) == 0):
                raise ValueError("Unanchored steady species region")
        self.factor = splu(self.a, permc_spec="COLAMD")

    def step(self, old, inflow):
        bc = np.asarray(inflow, dtype=float)
        if bc.shape != (self.count, 3, 2):
            raise ValueError("Boundary shape expected (regions,3,2)")
        y = np.zeros_like(self.mass)
        if self.dt is not None:
            if np.shape(old) != self.shape:
                raise ValueError("Old field shape")
            y = np.asarray(old)[self.present]
            _fraction(y, "old Y")
        incoming = np.zeros_like(self.mass)
        for cell, reg, d, side, rate in self.boundary:
            value = bc[reg, d, side]
            _fraction(value, "inflow including backflow")
            np.add.at(incoming, cell, rate*value)
        rhs = self.storage*y + incoming + self.wall_source
        new = self.factor.solve(rhs)
        _fraction(new, "solved Y")
        wall_rate = np.empty(0)
        if self.facets is not None:
            cells, k, yeq = self.facets
            wall_rate = k*(new[cells]-yeq)
        total = lambda z: np.bincount(self.region, weights=z, minlength=self.count)
        stored = total(self.storage*(new-y))
        fed, drained = total(incoming), total(self.out*new)
        to_wall = total(self.wall_sink*new-self.wall_source)
        balance = stored + drained + to_wall - fed
        audit = dict(stored_kg_s=stored, inlet_kg_s=fed, outlet_kg_s=drained,
                     wall_kg_s=to_wall, defect_kg_s=balance, inventory_kg=total(self.mass*new),
                     residual_inf_kg_s=float(np.max(abs(self.a @ new-rhs))),
                     low=float(new.min()), high=float(new.max()))
        result = np.full(self.shape, np.nan)
        result[self.present] = new
        return result, wall_rate, audit
