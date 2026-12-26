"""Pressure-driven plate references and two-stream water feedback fixtures."""
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

from lica_thermal.component_geometry import ComponentCut
from lica_thermal.vof_flow import ViscousStress
from lica_thermal.water_cht import WaterLaw, solve as energy
from lica_thermal.water_shear import channel, solve_plates
from .water_energy import HOT, COLD

GAP = .002
DRIVE = 15.
PRESSURE = (5., 7.)
MASS = (2.e-6, 1.6e-6)


class Plates(ComponentCut):
    """Planar outer channels with two different partial wall rows."""

    def __init__(self, shape=(16, 11, 1), h=.0004):
        self.h, self.shape = h, shape
        self.family, self.kind = 'gyroid', 'exchanger'
        self.warp, self.level, self.pitch = False, None, .008
        self.edges = [np.arange(n+1)*h for n in shape]
        self.centres = [.5*(e[:-1]+e[1:]) for e in self.edges]
        self.cell_centres = np.stack(np.meshgrid(*self.centres, indexing='ij'), axis=-1)
        _, y, _ = np.meshgrid(*self.edges, indexing='ij')
        self.node_field = np.stack([4.4*h-y, y-6.9*h])
        self.build()


def pressure_reference(n, jump=False):
    """Independent moments of fluidity integrated in physical coordinates."""
    law = WaterLaw()
    y = (np.arange(n)+.5)*GAP/n

    def mu(z):
        if jump:
            return np.where(z < .5*GAP, .0003, .0012)
        return law.properties(COLD+(HOT-COLD)*z/GAP)['mu_Pa_s']

    # Split the quadrature at interpolation knots and at velocity samples.
    knots = np.arange(0., 61., 5.)*GAP/60.
    edges = np.unique(np.r_[knots, y, .5*GAP, GAP])
    xi, w = np.polynomial.legendre.leggauss(12)
    half = .5*np.diff(edges)
    z = edges[:-1, None]+half[:, None]*(xi+1.)
    weights = half[:, None]*w/mu(z)
    lower = DRIVE*(weights*z).sum()/weights.sum()
    du = weights*(lower-DRIVE*z)
    reference = np.cumsum(du.sum(axis=1))[np.searchsorted(edges, y)-1]
    integral = ((GAP-z)*du).sum()
    u, tau, report = channel(np.full(n, GAP/n), mu(y), drive_Pa_m=DRIVE)
    return dict(n=n, velocity_L2=float(np.linalg.norm(u-reference)/np.linalg.norm(reference)),
                flow_relative=float(abs(report['flow_m2_s']/integral-1.)),
                stress_over_total=float(abs(tau-(lower-DRIVE*np.linspace(0., GAP, n+1))).max()
                                        /(DRIVE*GAP)),
                reference_flow_m2_s=float(integral), reference_lower_Pa=float(lower), **report)


def mac_channel(n):
    """Restrict LICA's 3-D symmetric stress to u(y) on the same uniform grid."""
    shape = (2, n, 2)
    h = GAP/n
    grid = SimpleNamespace(dx=(h,)*3, vol=np.full(shape, h**3))
    free = [np.full(np.array(shape)+d, i == 0) for i, d in enumerate(np.eye(3, dtype=int))]
    stress = ViscousStress(grid, free, slip_axes=(0, 2))
    index = np.indices(free[0].shape)[1].ravel()
    m = index.size
    P = coo_matrix((np.ones(m), (np.arange(m), index)), shape=(m, n)).tocsr()
    mu = WaterLaw().properties(COLD+(HOT-COLD)*(np.arange(n)+.5)/n)['mu_Pa_s']
    K = stress.stiffness(np.broadcast_to(mu[:, None], shape))
    # One internal x face and two spanwise strips per y station.
    mac = spsolve((P.T @ K @ P).tocsc(), np.full(n, 2.*h**3*DRIVE))
    u, _, _ = channel(np.full(n, h), mu, drive_Pa_m=DRIVE)
    return float(np.max(abs(u-mac))/u.max())


def tensor(n):
    """Three cyclic stream functions with free slip on the faces of a pi cube."""
    h = np.pi/n
    shape = (n,)*3
    grid = SimpleNamespace(dx=(h,)*3, vol=np.full(shape, h**3))
    amp = (.18, .12, .09)
    centres = [(np.arange(n)+.5)*h]*3

    def viscosity(coords):
        return .001*(1.+sum(a*np.cos(x) for a, x in zip(amp, coords)))

    mu = viscosity(np.meshgrid(*centres, indexing='ij', sparse=True))
    free, velocity, exact, omitted = [], [], [], []
    for i in range(3):
        axes = list(centres)
        axes[i] = np.arange(n+1)*h
        pos = np.meshgrid(*axes, indexing='ij', sparse=True)
        j, k = (i+1) % 3, (i+2) % 3
        x, y, z = pos[i], pos[j], pos[k]
        u = 2.*np.sin(x)*np.cos(2.*y)-np.cos(z)*np.sin(2.*x)
        grad = [-.001*a*np.sin(p) for a, p in zip(amp, pos)]
        scalar = -5.*viscosity(pos)*u
        correction = (4.*(np.cos(x)*np.cos(2.*y)-np.cos(z)*np.cos(2.*x))*grad[i]
                      -3.*np.sin(x)*np.sin(2.*y)*grad[j]-3.*np.sin(z)*np.sin(2.*x)*grad[k])
        free.append(np.broadcast_to((x > .5*h) & (x < np.pi-.5*h), u.shape))
        velocity.append(u)
        exact.append(scalar+correction)
        omitted.append(correction)
    stress = ViscousStress(grid, free, slip_axes=(0, 1, 2))
    K = stress.stiffness(mu)
    u, ref = stress.pack(velocity), stress.pack(exact)
    f = -(K @ u)/h**3
    return dict(n=n, full_L2=float(np.linalg.norm(f-ref)/np.linalg.norm(ref)),
                omitted_gradient_L2=float(np.linalg.norm(stress.pack(omitted))/np.linalg.norm(ref)),
                dissipation=float(u @ (K @ u)), symmetry_max=float(abs(K-K.T).max()))


def coupled():
    g = Plates()
    output = {}
    for name, config in [('pressure', dict(drive_Pa_m=PRESSURE)), ('mass', dict(mass_kg_s=MASS))]:
        _, _, rep = solve_plates(g, HOT, COLD, **config)
        output[name] = {key: rep[key] for key in (
            'control', 'streams', 'heat_transfer_W', 'reference_density_kg_m3', 'hydraulics',
            'coupling_history', 'prescribed_flux_defects', 'relative_heat_balance',
            'relative_interface_balance')}
    return output


def first_flux(g):
    """Inlet viscosities at the first pressure-driven iteration."""
    fluxes = []
    for p, inlet in enumerate((HOT, COLD), 1):
        widths = g.faces[0][p, 0, :, 0]/g.h
        mask = widths > 0.
        mu = float(WaterLaw().properties(inlet)['mu_Pa_s'])
        u, _, _ = channel(widths[mask], np.full(mask.sum(), mu), drive_Pa_m=PRESSURE[p-1])
        v = np.zeros_like(widths)
        v[mask] = u
        flow = [np.zeros_like(a[p]) for a in g.faces]
        flow[0][:] = v[:, None]*g.faces[0][p, 0]
        fluxes.append(flow)
    return fluxes


def failures():
    g = Plates()
    fluxes = first_flux(g)
    result = {}
    for key, case in [('one_outer_iteration', lambda: solve_plates(
            g, HOT, COLD, drive_Pa_m=PRESSURE, maxiter=1)),
            ('midpoint_start', lambda: energy(g, *fluxes, HOT, COLD, law=WaterLaw()))]:
        try:
            case()
        except RuntimeError as exc:
            result[key] = str(exc)
        else:
            raise AssertionError('Expected failure')
    _, passed = energy(g, *fluxes, HOT, COLD, law=WaterLaw(), start_at_inlets=True)
    result['same_flux_with_inlet_start'] = {k: passed[k] for k in (
        'temperature_min_K', 'temperature_max_K', 'scaled_thermal_residual', 'heat_transfer_W')}
    return result


def report():
    sources = ['lica_thermal/'+f for f in
               ('water_200kPa.json', 'water_cht.py', 'gyroid_cut_cht.py', 'gyroid_exchanger.py',
                'component_geometry.py', 'gyroid_cut.py', 'thermal_linear.py', 'water_shear.py',
                'vof_flow.py', 'vof.py', 'vof_momentum.py')]
    sources += ['tools/species_checks/'+f for f in
                ('water_energy.py', 'water_shear.py', 'test_water_shear.py')]
    return dict(scope='Fixed density. Plate momentum and separate Cartesian stress comparisons.',
                gap_m=GAP, drive_Pa_m=DRIVE, inlet_K=[HOT, COLD],
                smooth=[pressure_reference(n) for n in (16, 32, 64, 128)],
                jump=[pressure_reference(n, True) for n in (16, 32, 64, 128)],
                mac_channel_max_relative=mac_channel(32), manufactured=[tensor(n) for n in (5, 10, 20)],
                plate_fixture=coupled(), rejections=failures(),
                source_sha256={p: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in sources})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    results = report()
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open('x', encoding='utf8', newline='\n') as fp:
        json.dump(results, fp, indent=2, allow_nan=False)
        fp.write('\n')
