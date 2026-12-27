"""Translated cylindrical water passages with independent radial Stokes integrals."""
import argparse
import json
from pathlib import Path

import numpy as np

from lica_thermal.component_geometry import ComponentCut
from lica_thermal.gyroid_exchanger import WATER, MU
from lica_thermal.water_bore import DevelopedBore, solve_exchange
from lica_thermal.water_cht import WaterLaw
from .water_duct import RATE, RATES, source_hashes

RADIUS = .001
SHIFTS = ((0., 0.), (.21, .37), (.5, .5))


class Bores(ComponentCut):
    def __init__(self, n, shift, radius=RADIUS, nx=1, twin=False):
        self.radius = radius
        h = self.h = 2.*radius/n
        m = int(np.ceil(n))+6
        self.shape = (nx, 2*m if twin else m, m)
        self.kind, self.family, self.warp, self.level = 'exchanger', 'gyroid', False, None
        self.pitch = m*h
        self.edges = [np.arange(k+1)*h for k in self.shape]
        self.centres = [.5*(e[:-1]+e[1:]) for e in self.edges]
        self.cell_centres = np.stack(np.meshgrid(*self.centres, indexing='ij'), axis=-1)
        self.origin = (np.array(shift)+3.+np.floor(n/2.))*h
        _, y, z = np.meshgrid(*self.edges, indexing='ij')
        Y, Z = self.origin
        fields = [radius-np.hypot(y-Y, z-Z)]
        fields.append(radius-np.hypot(y-Y-m*h, z-Z) if twin else -np.ones_like(y))
        self.node_field = np.stack(fields)
        self.build()


def reference(radius, r2, variable, order=8):
    """x = (r/R)^2. Integrate the radial stress law, independently of the mesh."""
    q = RATE/WATER['rho_kg_m3']
    if not variable:
        drive = 8.*MU*q/(np.pi*radius**4)
        return drive, drive*radius**2/(4.*MU)*(1.-r2)
    x = np.unique(np.r_[np.linspace(0., 1., 61), r2])
    xi, w = np.polynomial.legendre.leggauss(order)
    ds = np.diff(x)[:, None]/2.
    s = x[:-1, None]+ds*(xi+1.)
    weight = w*ds/WaterLaw().properties(303.15+60.*s)['mu_Pa_s']
    drive = 4.*q/(np.pi*radius**4*np.sum(s*weight))
    integral = np.r_[weight.sum(axis=1)[::-1].cumsum()[::-1], 0.]
    return drive, drive*radius**2/4.*integral[np.searchsorted(x, r2)]


def compare(n, shift, radius=RADIUS, variable=False):
    g = Bores(n, shift, radius)
    bore = DevelopedBore(g, 1, RATE)
    wet = bore.area > 0.
    mu = np.full_like(bore.area, MU)
    if variable:
        points = g.face_centroids[0][1, 0, :, :, 1:][wet]
        x = np.sum(((points-g.origin)/radius)**2, axis=1)
        mu[wet] = WaterLaw().properties(303.15+60.*x)['mu_Pa_s']
    u, flux, _, state = bore.solve(mu)
    r2 = np.sum(((bore.points[bore.free]-g.origin)/radius)**2, axis=1)
    G, exact = reference(radius, np.r_[0., r2], variable)
    tau = G*radius/2.
    local = abs(bore.wall_shear(u, mu)/tau-1.)
    errors = dict(area=float(bore.area.sum()/(np.pi*radius**2)-1.),
                  perimeter=float(bore.ds.sum()/(2.*np.pi*radius)-1.),
                  gradient=float(state['gradient_Pa_m']/G-1.),
                  speed_max_over_centre=float(abs(u[bore.free]-exact[1:]).max()/exact[0]),
                  shear=float(state['shear_Pa']/tau-1.),
                  shear_mean_abs=float(local @ bore.ds/bore.ds.sum()),
                  shear_max_abs=float(local.max()))
    return dict(diameter_cells=n, shift_cells=list(shift), radius_m=radius,
                h_m=g.h, radial_temperature=variable, reference_gradient_Pa_m=float(G),
                reference_shear_Pa=float(tau), min_area_fraction=float(bore.area[wet].min()/g.h**2),
                min_flow_fraction=float(flux[0][0][wet].min()*WATER['rho_kg_m3']/RATE),
                relative_errors=errors, **state)


def feedback():
    g = Bores(6.37, SHIFTS[1], nx=4, twin=True)
    T, flows, result = solve_exchange(g, 353.15, 298.15, RATES)
    return dict(shape=list(g.shape), diameter_cells=6.37, shift_cells=list(SHIFTS[1]),
                radius_m=g.radius, inlet_K=[353.15, 298.15], mass_kg_s=list(RATES),
                thermal_range_K=[float(np.nanmin(T)), float(np.nanmax(T))],
                history=result['coupling_history'], streams=result['streams'],
                final=[row[3] for row in flows])


def near_vertex():
    # Centred diameter of eight cells plus an offset close to floating-point limits.
    try:
        compare(8.00000001, SHIFTS[0])
    except ValueError as exc:
        if 'Unresolved cut triangle' not in str(exc):
            raise
        return dict(diameter_cells=8.00000001, shift_cells=list(SHIFTS[0]), rejected=str(exc))
    raise AssertionError('Unresolved geometry accepted')


def report():
    sources = ['lica_thermal/'+f for f in
               ('water_200kPa.json', 'water_cht.py', 'gyroid_cut_cht.py', 'gyroid_exchanger.py',
                'component_geometry.py', 'gyroid_cut.py', 'thermal_linear.py', 'water_bore.py')]
    sources.extend(['tools/species_checks/'+f for f in
                    ('water_duct.py', 'water_bore.py', 'test_water_bore.py')])
    return dict(scope='Fully developed flow in straight round passages with cut walls',
                density_kg_m3=WATER['rho_kg_m3'], flow_kg_s=RATE, mu_Pa_s=MU,
                constant=[compare(n, shift) for n in (8.37, 16.37, 32.37) for shift in SHIFTS],
                fixed_spacing=[compare(n, SHIFTS[1], n*.0000625) for n in (12.8, 16., 19.2)],
                radial=[compare(n, SHIFTS[1], variable=True) for n in (8.37, 16.37, 32.37)],
                vertex=[compare(n, SHIFTS[0]) for n in (8., 8.000001)],
                unresolved=near_vertex(), feedback=feedback(), source_sha256=source_hashes(sources))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    results = report()
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open('x', encoding='utf8', newline='\n') as fp:
        json.dump(results, fp, indent=2, allow_nan=False)
        fp.write('\n')
