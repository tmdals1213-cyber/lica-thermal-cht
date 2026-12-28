"""Compare clipped annular sections with radial momentum and heat integrals."""
import argparse
import json
from pathlib import Path

import numpy as np

from lica_thermal.gyroid_exchanger import MU, WATER
from lica_thermal.water_annulus import AnnularSection
from .water_duct import source_hashes


OUTER = .001
MASS = .0001
DELTA = 2.
RATIOS = (.5, .8)
GRIDS = (16.37, 32.37, 64.37)
SHIFTS = ((0., 0.), (.21, .37), (.5, .5))
WALLS = ('inner', 'outer')


def section(n, ratio, shift, quadratic, mass=MASS):
    return AnnularSection(inner_m=OUTER*ratio, outer_m=OUTER, spacing_m=2.*OUTER/n,
                          mass_kg_s=mass, shift_cells=shift, quadratic=quadratic)


def reference(ratio, order=48):
    """Exact developed Poiseuille profile, radial energy integral by quadrature."""
    a, b = ratio*OUTER, OUTER
    c = (b*b-a*a)/np.log(b/a)
    volume = MASS/WATER['rho_kg_m3']
    G = 8.*MU*volume/(np.pi*(b**4-a**4-c*(b*b-a*a)))
    x, w = np.polynomial.legendre.leggauss(order)
    r = a+(b-a)*.5*(1.+x)
    k = WATER['k_W_mK']

    def primitive(s):
        # Integral of r times the velocity profile with G/(4 mu) removed.
        return b*b*s*s/2.-s**4/4.-c*s*s*(.5*np.log(b/s)+.25)

    fraction = (primitive(r)-primitive(a))/(primitive(b)-primitive(a))
    walls = {}
    for name, radius, remaining, stress in (
            ('inner', a, 1.-fraction, .25*G*(c/a-2.*a)),
            ('outer', b, fraction, .25*G*(2.*b-c/b))):
        resistance = (b-a)/(4.*np.pi*k)*np.sum(w*remaining**2/r)
        h = 1./(2.*np.pi*radius*resistance)
        walls[name] = dict(shear_Pa=float(stress), resistance_mK_W=float(resistance),
                           h_W_m2K=float(h), Nu=float(h*2.*(b-a)/k),
                           flux_W_m2=float(DELTA*h), duty_W_m=float(DELTA/resistance))
    return dict(gradient_Pa_m=float(G), drop_100mm_Pa=float(.1*G), walls=walls)


def _errors(values, ds, target):
    err = values/target-1.
    return dict(bias=float(np.average(err, weights=ds)),
                rms=float(np.sqrt(np.average(err**2, weights=ds))),
                peak=float(abs(err).max()))


def compare(n, ratio, shift, quadratic):
    model = section(n, ratio, shift, quadratic)
    b, flow = model.bore, model.momentum
    ref = reference(ratio)
    walls = {}
    for name in WALLS:
        exact = ref['walls'][name]
        heat = model.solve(active=name, wall_minus_bulk_K=DELTA)
        wall = heat['walls'][name]
        insulated = heat['walls']['outer' if name == 'inner' else 'inner']
        ds = wall['segment_m']
        walls[name] = dict(
            Nu=heat['Nu'], Nu_error=heat['Nu']/exact['Nu']-1.,
            duty_W_m=heat['duty_W_m'], duty_error=heat['duty_W_m']/exact['duty_W_m']-1.,
            mean_shear_Pa=wall['mean_shear_Pa'],
            mean_shear_error=wall['mean_shear_Pa']/exact['shear_Pa']-1.,
            shear_gradient_error=_errors(wall['raw_shear_Pa'], ds, exact['shear_Pa']),
            flux_gradient_error=_errors(wall['raw_flux_W_m2'], ds, exact['flux_W_m2']),
            insulated_leak_rel=abs(insulated['heat_W_m']/heat['duty_W_m']),
            thermal_defects=heat['defects'])
    return dict(diameter_cells=n, gap_cells=n*(1.-ratio)/2., shift_cells=shift,
                order=2 if quadratic else 1, unknowns_including_walls=len(model.u),
                triangles=len(b.tri), min_area_over_h2=float(b.weight.min()/b.g.h**2),
                area_error=float(b.area.sum()/(np.pi*OUTER**2*(1.-ratio**2))-1.),
                gradient_Pa_m=flow['gradient_Pa_m'], drop_100mm_Pa=.1*flow['gradient_Pa_m'],
                pressure_error=flow['gradient_Pa_m']/ref['gradient_Pa_m']-1.,
                momentum_defects=flow['defects'], walls=walls)


def slivers():
    results = []
    for ratio, n in ((.8, 12.), (.5, 16.00000001), (.5, 16.000001), (.5, 16.00001),
                     (.5, 16.001)):
        d = dict(radius_ratio=ratio, diameter_cells=n, shift_cells=SHIFTS[0], order=2)
        try:
            sample = compare(n, ratio, SHIFTS[0], True)
        except (ValueError, RuntimeError) as exc:
            d['rejected'] = str(exc)
        else:
            d['accepted'] = sample
        results.append(d)
    return results


def report():
    cases = []
    for ratio in RATIOS:
        exact = reference(ratio)
        other = reference(ratio, 24)
        cases.append(dict(radius_ratio=ratio, reference=exact,
                          quadrature_change_Nu_rel={w: other['walls'][w]['Nu'] /
                                                    exact['walls'][w]['Nu']-1. for w in WALLS},
                          samples=[compare(n, ratio, shift, order) for n in GRIDS
                                   for shift in SHIFTS for order in (False, True)]))
    sources = ['lica_thermal/'+f for f in ('component_geometry.py', 'gyroid_cut.py',
               'gyroid_exchanger.py', 'water_bore.py', 'water_annulus.py')]
    sources.extend(['tools/species_checks/'+f for f in
                    ('water_duct.py', 'water_annulus.py', 'test_water_annulus.py')])
    return dict(scope='Fully developed laminar annulus, fixed properties, one active wall at a time',
                outer_m=OUTER, mass_kg_s=MASS, wall_minus_bulk_K=DELTA, mu_Pa_s=MU,
                rho_kg_m3=WATER['rho_kg_m3'], k_W_mK=WATER['k_W_mK'], cp_J_kgK=WATER['cp_J_kgK'],
                cases=cases, sliver_probes=slivers(), source_sha256=source_hashes(sources))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    path = parser.parse_args().out
    data = report()
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open('x', encoding='utf8', newline='\n') as f:
        json.dump(data, f, allow_nan=False, indent=2)
        f.write('\n')
