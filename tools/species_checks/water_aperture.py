"""Grid translation tests with analytic rectangular cuts and physical wall areas."""
import argparse
import json
from pathlib import Path

import numpy as np

from lica_thermal.gyroid_exchanger import WATER, MU
from lica_thermal.gyroid_ibm import StreamGeometry, SurfaceProjection
from lica_thermal.water_cht import WaterLaw
from lica_thermal.water_aperture import DevelopedDuct, solve_exchange
from .water_duct import SIDE, RATE, RATES, gradient, galerk_grad, source_hashes


class ShiftedSquares:
    """Exact box intersections in a steel jacket, without corner tessellation."""

    def __init__(self, n, offsets, nx=4, twin=False):
        dy, dz = offsets
        if not (0. <= dy < 1. and 0. <= dz < 1.):
            raise ValueError('Offsets must be fractions of a cell')
        h = self.h = SIDE/n
        self.shape = (nx, 2*n+7 if twin else n+5, n+5)
        self.edges = [np.arange(m+1)*h for m in self.shape]
        self.centres = [.5*(e[:-1]+e[1:]) for e in self.edges]
        starts = [2.+dy, n+5.+dy] if twin else [2.+dy]
        self.origins = [(y*h, (2.+dz)*h) for y in starts]
        self.faces, self.face_centroids = [], []
        for d in (-1, 0, 1, 2):
            dims = np.array(self.shape)
            coord = self.centres.copy()
            if d >= 0:
                dims[d] += 1
                coord[d] = self.edges[d]
            xyz = np.stack(np.meshgrid(*coord, indexing='ij'), axis=-1)
            fraction = np.zeros((3, *dims))
            centroids = np.broadcast_to(xyz, (3, *xyz.shape)).copy()
            moment = xyz.copy()
            solid = np.ones(tuple(dims))
            for p, y in enumerate(starts, 1):
                f, contact = np.ones(tuple(dims)), np.ones(tuple(dims))
                for a, start in ((1, y), (2, 2.+dz)):
                    grid = np.arange(dims[a]).reshape(tuple(dims[a] if i == a else 1 for i in range(3)))
                    if d == a:
                        f *= (grid > start) & (grid < start+n)
                        contact *= (grid >= start) & (grid <= start+n)
                    else:
                        left, right = np.maximum(grid, start), np.minimum(grid+1, start+n)
                        width = np.maximum(right-left, 0.)
                        f *= width
                        contact *= width
                        centroids[p, ..., a] = np.where(width > 0., .5*h*(left+right), xyz[..., a])
                fraction[p] = f
                solid -= contact
                moment -= contact[..., None]*centroids[p]
            fraction[0] = solid
            np.divide(moment, solid[..., None], where=solid[..., None] > 0., out=centroids[0])
            if d == -1:
                self.volume = fraction*h**3
                self.phase_centroids = centroids
            else:
                self.faces.append(fraction*h**2)
                self.face_centroids.append(centroids)
        # Connect both phases inside the same cell on a cut surface. At a
        # grid plane use the two cells adjacent to the interface.
        patch = {k: [] for k in ('phase', 'fluid', 'solid', 'point', 'normal', 'area')}
        for p, y in enumerate(starts, 1):
            for d, start, cross in ((1, y, 2.+dz), (2, 2.+dz, y)):
                for wall, sign in ((start, 1), (start+n, -1)):
                    for j in range(int(cross), int(np.ceil(cross+n))):
                        a, b = max(j, cross), min(j+1, cross+n)
                        for i in range(nx):
                            def index(direction):
                                idx = [i, j, j]
                                idx[d] = int(np.floor(wall)) if direction == 1 else int(np.ceil(wall))-1
                                return int(np.ravel_multi_index(tuple(idx), self.shape))
                            normal = np.eye(3)[d]*sign
                            point = np.array([i+.5, .5*(a+b), .5*(a+b)])
                            point[d] = wall
                            values = (p, index(sign), index(-sign), point*h, normal, (b-a)*h*h)
                            for k, value in zip(patch, values):
                                patch[k].append(value)
        self.patches = {k: np.asarray(v) for k, v in patch.items()}

    def field(self, points, phase):
        a, b = self.origins[phase-1]
        y, z = points[..., 1]-a, points[..., 2]-b
        return np.minimum.reduce((y, z, SIDE-y, SIDE-z))


SHIFTS = ((0., 0.), (.1, .25), (.3, .7), (.5, .5), (.001, .001))


def shear(section, nodal, mu):
    """Integrate one-sided reconstructed velocity slopes. Independent of reactions."""
    result = []
    for axis, cross, values, field in ((section.y, section.z, nodal, mu),
                                       (section.z, section.y, nodal.T, mu.T)):
        wet = np.flatnonzero(cross.integral @ np.ones(len(cross.nodes)) > 0.)
        rows = np.flatnonzero(axis.integral @ np.ones(len(axis.nodes)) > 0.)
        for sign in (1, -1):
            nodes = axis.nodes[::sign]
            d1, d2 = abs(nodes[1:3]-nodes[0])
            i, j = axis.inside[::sign][:2]
            derivative = (d2/d1*values[i, cross.inside]-d1/d2*values[j, cross.inside])/(d2-d1)
            integrated = cross.integral @ np.r_[0., derivative, 0.]
            result.append(float(integrated[wet] @ field[rows[::sign][0], wet]))
    return result


def section_case(n, shift, varying=False):
    g = ShiftedSquares(n, shift)
    duct = DevelopedDuct(g, 1, RATE)
    s = duct.section
    mu = np.full_like(s.area, MU)
    wet = s.area > 0.
    if varying:
        y = g.face_centroids[0][1, 0, ..., 1]
        t = (y[wet]-g.origins[0][0])/SIDE
        mu[wet] = WaterLaw().properties(303.15+60.*t)['mu_Pa_s']
    vel, flux, p, audit = duct.solve(mu)
    target = galerk_grad(128) if varying else gradient()
    drag = shear(s, vel[0][0], mu)
    x = g.centres[0]
    bulk = (p*s.area).sum(axis=(1, 2))/s.area.sum()
    slope = -float(np.polyfit(x, bulk, 1)[0])
    return dict(n=n, shift_cells=list(shift), reference_Pa_m=target,
                min_open_fraction=float(s.area[wet].min()/g.h**2),
                pressure_gradient_Pa_m=slope, relative_pressure_error=abs(slope/target-1.),
                reconstructed_drag_N_m=drag, relative_drag_error=abs(sum(drag)/(target*SIDE**2)-1.),
                minimum_flow_fraction=float(flux[0][0][wet].min()*duct.op.rho/RATE),
                **audit)


def sample_flux(shift, n=6):
    """Give both maps the same positive square-duct series on the same free faces."""
    g = ShiftedSquares(n, shift)
    stream = StreamGeometry(g, 1)
    k = np.pi*np.arange(1., 2048., 2.)
    y, z = [(c-start)/SIDE for c, start in zip(g.centres[1:], g.origins[0])]
    iy, iz = (np.flatnonzero((c > 1.e-10) & (c < 1.-1.e-10)) for c in (y, z))
    yy, zz = np.outer(y[iy], k), np.outer(z[iz], k)
    factor = 1.-(np.exp(-zz)+np.exp(zz-k))/(1.+np.exp(-k))
    sample = gradient()*SIDE**2/MU*((4./k**3*np.sin(yy)) @ factor.T)
    assert sample.min() > 0.
    u = np.zeros(stream.areas[0].shape[1:])
    u[np.ix_(iy, iz)] = sample
    record = dict(n=n, shift_cells=list(shift))
    for label, mode in [('centroid', False), ('wall_hats', True)]:
        op = SurfaceProjection(stream, WATER['rho_kg_m3'], RATE, developed_rectangular=mode)
        v = [np.zeros_like(a) for a in stream.areas]
        v[0][:] = u
        full = op.E @ op.pack(v)[op.free]
        rates = op.unpack(op.F @ full)[0][0]
        wet = stream.areas[0][0] > 0.
        fractions = rates[wet]*op.rho/RATE
        record[label] = dict(negative=int((fractions < 0.).sum()), minimum=float(fractions.min()),
                             negative_fraction=float(abs(fractions[fractions < 0.].sum())),
                             total_relative_error=float(abs(fractions.sum()-1.)))
    return record


def unrestricted_probe(shift):
    """Rejected diagnostic. Recreate full cell multipliers on the same axial map."""
    from scipy.sparse import diags, vstack
    from scipy.sparse.linalg import splu
    g = ShiftedSquares(6, shift)
    duct = DevelopedDuct(g, 1, RATE)
    op, s = duct.op, duct.section
    h = g.h
    mu = np.full_like(s.area, MU)
    u, _, state, _ = s._balance(mu, RATE)
    dt = .001
    q = [np.zeros_like(a) for a in op.g.areas]
    q[0][:] = u
    base = op.pack(q)[op.free]
    pred = op.unpack(op.E @ base)
    load = np.zeros_like(u)
    load[s.interior] = np.asarray(s.loaded.sum(axis=0)).reshape(
        u[s.interior].shape, order='F')*state['gradient_Pa_m']
    step = dt*load/(op.rho*h*h)
    pred[0] -= step
    pred[0][[0, -1]] += .5*step
    B = vstack(((op.D @ op.F @ op.E)[op.active], op.B[-1:]), format='csr')
    target = np.zeros(B.shape[0])
    target[-1] = RATE/op.rho
    weights = B @ diags(op.root)
    scale = 1./np.sqrt(np.asarray(weights.multiply(weights).sum(axis=1)).ravel())
    A = diags(scale) @ weights
    u0 = op.inverse_metric*(op.E.T @ op.pack(pred))
    rhs = scale*(target-B @ u0)
    factor = splu((A @ A.T).tocsc())
    dual = factor.solve(rhs)
    for _ in range(4):
        residual = rhs-A @ (A.T @ dual)
        if abs(residual).max() < 1.e-13:
            break
        dual += factor.solve(residual)
    v = u0+op.root*(A.T @ dual)
    p = op.rho*h**3/dt*(scale*dual)[:-1]
    x = np.flatnonzero(op.active) % g.shape[0]
    ref = (g.edges[0][-1]-g.centres[0][x])*state['gradient_Pa_m']
    return dict(shift_cells=list(shift), smallest_scaled_singular_value=float(
                    np.linalg.svd(A.toarray(), compute_uv=False)[-1]),
                local_pressure_error_over_drop=float(abs(p-ref).max()/state['drop_Pa']),
                velocity_change_over_bulk=float(abs(v-base).max()/op.inlet_speed),
                mass_error=float(abs(B @ v-target).max()/(op.inlet_speed*h*h)))


def exchange_case():
    g = ShiftedSquares(4, (.1, .25), nx=6, twin=True)
    T, flows, r = solve_exchange(g, 353.15, 298.15, RATES)
    return dict(n=4, shift_cells=[.1, .25], inlet_K=[353.15, 298.15],
                mass_kg_s=list(RATES), thermal_range_K=[float(np.nanmin(T)), float(np.nanmax(T))],
                streams=r['streams'], history=r['coupling_history'], final=[f[3] for f in flows])


def report():
    sources = ['lica_thermal/'+f for f in
               ('water_200kPa.json', 'water_cht.py', 'gyroid_cut_cht.py', 'gyroid_exchanger.py',
                'gyroid_ibm.py', 'pressure_direct.py', 'thermal_linear.py', 'water_aperture.py')]
    sources.extend(['tools/species_checks/'+f for f in
                    ('water_duct.py', 'water_aperture.py', 'test_water_aperture.py')])
    return dict(scope='Straight rectangular passages, fully developed pressure subspace only',
                side_m=SIDE, density_kg_m3=WATER['rho_kg_m3'], flow_kg_s=RATE, mu_Pa_s=MU,
                sample_only=[sample_flux(shift) for shift in SHIFTS],
                rejected_pressure_diagnostic=[unrestricted_probe(s) for s in
                                              ((.1, .1), (.01, .01), (.001, .001))],
                constant=[section_case(n, shift) for n in (6, 12, 24) for shift in SHIFTS],
                variable=[section_case(n, (.1, .25), True) for n in (6, 12, 24)],
                feedback=exchange_case(), source_sha256=source_hashes(sources))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    results = report()
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open('x', encoding='utf8', newline='\n') as fp:
        json.dump(results, fp, indent=2, allow_nan=False)
        fp.write('\n')
