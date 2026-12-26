"""Square duct verification using the production pressure and ghost map."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from lica_thermal.gyroid_exchanger import WATER, MU
from lica_thermal.water_cht import WaterLaw
from lica_thermal.water_duct import ProjectedDuct, solve_ducts

SIDE = .002
RATE = 4.e-7
HOT, COLD = 353.15, 298.15
RATES = (4.e-7, 3.2e-7)


class Squares:
    """Aligned square ducts extruded along x inside a one-cell steel jacket."""

    def __init__(self, n, nx, twin=False):
        h = self.h = SIDE/n
        self.shape = (nx, 2*n+3 if twin else n+2, n+2)
        self.edges = [np.arange(m+1)*h for m in self.shape]
        self.centres = [.5*(e[:-1]+e[1:]) for e in self.edges]
        xyz = np.stack(np.meshgrid(*self.centres, indexing='ij'), axis=-1)
        label = np.zeros(self.shape, dtype=int)
        label[:, 1:n+1, 1:-1] = 1
        if twin:
            label[:, n+2:-1, 1:-1] = 2
        self.y0 = [h, h*(n+2)]
        self.volume = np.stack([(label == p)*h**3 for p in range(3)])
        self.phase_centroids = np.broadcast_to(xyz, (3, *xyz.shape)).copy()
        self.faces, self.face_centroids = [], []
        patch = {k: [] for k in ('phase', 'fluid', 'solid', 'point', 'normal', 'area')}
        ids = np.arange(label.size).reshape(label.shape)
        for d in range(3):
            c = self.centres.copy()
            c[d] = self.edges[d]
            centres = np.stack(np.meshgrid(*c, indexing='ij'), axis=-1)
            self.face_centroids.append(np.broadcast_to(centres, (3, *centres.shape)).copy())
            pad = [(0, 0)]*3
            pad[d] = (1, 1)
            phase = np.pad(label, pad, mode='edge')
            L, R = [phase.take(np.arange(self.shape[d]+1)+i, d) for i in (0, 1)]
            self.faces.append(np.stack([((L == p) & (R == p))*h*h for p in range(3)]))
            for face in np.argwhere(L != R):
                t = tuple(face)
                phase = int(max(L[t], R[t]))
                normal = np.eye(3, dtype=int)[d]
                left, right = ids[tuple(face-normal)], ids[t]
                if L[t] == phase:
                    left, right, normal = right, left, -normal
                for k, value in zip(patch, (phase, right, left, centres[t], normal, h*h)):
                    patch[k].append(value)
        self.patches = {k: np.asarray(v) for k, v in patch.items()}

    def field(self, points, phase):
        y, z = points[..., 1]-self.y0[phase-1], points[..., 2]-self.h
        return np.minimum.reduce([y, z, SIDE-y, SIDE-z])


def gradient():
    odd = np.arange(1, 1500, 2)
    shape = 1.-192./np.pi**5*np.sum(np.tanh(odd*np.pi/2)/odd**5)
    return 12.*MU*RATE/(WATER['rho_kg_m3']*SIDE**4*shape)


def water_field(shape):
    y = (np.arange(shape[1])+.5)/shape[1]
    return np.broadcast_to(WaterLaw().properties(303.15+60.*y)['mu_Pa_s'][:, None], shape)


def galerk_grad(modes, variable=True):
    """Independent cross-section reference. Sine in y and exact ODE in z."""
    from scipy.linalg import eigh
    # Gauss integration on all 12 smooth spline intervals, unit square.
    x, w = np.polynomial.legendre.leggauss(64)
    t = ((np.arange(12)[:, None]+.5*(1.+x))/12.).ravel()
    mu = WaterLaw().properties(303.15+60.*t)['mu_Pa_s'] if variable else np.full_like(t, MU)
    weights = mu*np.tile(w/24., 12)
    index = np.arange(1, modes+1)
    k = np.pi*index
    phi = np.sin(t[:, None]*k)
    grad = k*np.cos(t[:, None]*k)
    A = grad.T @ (weights[:, None]*grad)
    B = phi.T @ (weights[:, None]*phi)
    lam, vec = eigh(A, B)
    load = vec.T @ ((1.-(-1.)**index)/k)
    # Integral of the zero-endpoint solution to -v''+lambda*v=1.
    root = np.sqrt(lam)
    conductance = np.sum(load**2*(1.-2.*np.tanh(.5*root)/root)/lam)
    return float(RATE/(WATER['rho_kg_m3']*SIDE**4*conductance))


def duct_case(n, variable):
    g = Squares(n, n//2)
    duct = ProjectedDuct(g, 1, RATE)
    mu = water_field(duct.shape) if variable else np.full(duct.shape, MU)
    exact = galerk_grad(128) if variable else gradient()
    v, f, p, audit = duct.solve(mu)
    length = g.edges[0][-1]
    G = audit['inlet_constraint_pressure_Pa']/length
    profile = p[duct.box].mean(axis=(1, 2))
    G_fit = -np.polyfit(g.centres[0], profile, 1)[0]
    wall = sum(audit['wall_drag_N'])/(SIDE**2*length)
    return dict(n=n, reference_Pa_m=exact, gradient_Pa_m=float(G_fit),
                port_over_length_Pa_m=float(G), integrated_drag_over_volume_Pa_m=float(wall),
                pressure_error=float(abs(G_fit/exact-1.)), drag_error=float(abs(wall/exact-1.)),
                transverse_over_bulk=float(max(abs(v[1]).max(), abs(v[2]).max())/duct.op.inlet_speed),
                mass_per_slice_kg_s=(f[0].sum(axis=(1, 2))*duct.op.rho).tolist(), checks=audit)


def simultaneous():
    """Small direct velocity-pressure system using the same discrete stress."""
    from scipy.sparse import bmat
    from scipy.sparse.linalg import spsolve
    duct = ProjectedDuct(Squares(4, 6), 1, RATE)
    op = duct.op
    x, y, z = [np.linspace(-1., 1., n) for n in duct.shape]
    T = 330.+20.*x[:, None, None]+10.*y[:, None]+5.*z
    mu = WaterLaw().properties(T)['mu_Pa_s']
    K = duct.stiffness(mu)
    rhs = np.r_[np.zeros(len(op.free)), op.target]
    exact = spsolve(bmat([[K, -op.B.T], [op.B, None]], format='csc'), rhs)
    q, pressure = np.split(exact, [len(op.free)])
    v, flux, p, audit = duct.solve(mu)
    observed = np.r_[p.ravel(order='F')[op.pressure_active],
                     audit['inlet_constraint_pressure_Pa']]
    return dict(speed_error_over_bulk=float(abs(op.pack(v)[op.free]-q).max()/op.inlet_speed),
                pressure_error_over_drop=float(abs(observed-pressure).max()/pressure[-1]),
                cross_flow_over_bulk=float(max(abs(v[d][op.g.areas[d] > 0.]).max()
                                               for d in (1, 2))/op.inlet_speed),
                mass_defect=float(abs(sum(np.diff(f, axis=d) for d, f in enumerate(flux))).max()
                                  /(op.inlet_speed*op.g.h**2)))


def coupled():
    g = Squares(4, 7, twin=True)
    T, flows, r = solve_ducts(g, HOT, COLD, RATES)
    return dict(shape=list(g.shape), h_m=g.h, inlet_K=[HOT, COLD], prescribed_kg_s=list(RATES),
                streams=r['streams'], thermal_range_K=[float(np.nanmin(T)), float(np.nanmax(T))],
                history=r['coupling_history'], final=[flow[3] for flow in flows])


def failures():
    reasons = {}
    g = Squares(4, 7, twin=True)
    try:
        solve_ducts(g, HOT, COLD, RATES, maxiter=1)
    except RuntimeError as e:
        reasons['outer_limit'] = str(e)
    g.volume[1, 0, 1, 1] *= .9
    try:
        ProjectedDuct(g, 1, RATE)
    except ValueError as e:
        reasons['partial_cell'] = str(e)
    if len(reasons) != 2:
        raise AssertionError('Expected a rejected step and an unsupported geometry')
    return reasons


def source_hashes(files):
    return {p: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in files}


def report():
    sources = ['lica_thermal/'+f for f in
               ('water_200kPa.json', 'water_cht.py', 'gyroid_cut_cht.py', 'gyroid_exchanger.py',
                'gyroid_ibm.py', 'pressure_direct.py', 'thermal_linear.py', 'water_duct.py',
                'vof_flow.py', 'vof.py', 'vof_momentum.py')]
    sources.extend(['tools/species_checks/water_duct.py', 'tools/species_checks/test_water_duct.py'])
    return dict(scope='Projected steady Stokes in aligned ducts. Native comparison is separate.',
                side_m=SIDE, mass_kg_s=RATE, density_kg_m3=WATER['rho_kg_m3'], viscosity_Pa_s=MU,
                sine_reference=[dict(modes=m, constant_Pa_m=galerk_grad(m, False),
                                     water_Pa_m=galerk_grad(m)) for m in (64, 128, 192)],
                square_series_Pa_m=gradient(),
                constant=[duct_case(n, False) for n in (6, 12, 24)],
                transverse_water=[duct_case(n, True) for n in (6, 12, 24)],
                direct_comparison=simultaneous(), feedback=coupled(), rejections=failures(),
                source_sha256=source_hashes(sources))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    results = report()
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open('x', encoding='utf8', newline='\n') as fp:
        json.dump(results, fp, indent=2, allow_nan=False)
        fp.write('\n')
