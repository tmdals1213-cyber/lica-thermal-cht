"""Two isothermal concentric walls, variable viscosity and fixed mass flow."""
import argparse
import json
from pathlib import Path

import numpy as np

from lica_thermal.gyroid_exchanger import WATER
from lica_thermal.water_annular_mu import solve
from lica_thermal.water_cht import WaterLaw
from .water_annulus import MASS, OUTER, RATIOS, GRIDS, SHIFTS, section
from .water_duct import source_hashes

CASES = dict(hot_inside=(353.15, 293.15, None), hot_outside=(293.15, 353.15, None),
             fixed_midpoint=(353.15, 293.15, 323.15))


def reference(ratio, inner_K, outer_K, freeze_K=None, order=12):
    """Integrate the radial stress with no slip at both radii.

    The shared property interpolation is the only empirical input.
    Independent variable x = log(r/a) / log(b/a), split at table knots.
    """
    law = WaterLaw()
    a, b = ratio*OUTER, OUTER
    L = np.log(b/a)
    cuts = np.array([0., 1.])
    if inner_K != outer_K and freeze_K is None:
        nodes = np.asarray(json.loads(Path('lica_thermal/water_200kPa.json').read_bytes())['HEOS'])
        knots = (nodes[:, 0]-inner_K)/(outer_K-inner_K)
        cuts = np.sort(np.r_[cuts, knots[(knots > 0.) & (knots < 1.)]])
    q, w = np.polynomial.legendre.leggauss(order)
    x = cuts[:-1, None]+np.diff(cuts)[:, None]*(1.+q)/2.
    r = a*np.exp(x*L)
    T = inner_K+x*(outer_K-inner_K) if freeze_K is None else freeze_K
    weights = w*np.diff(cuts)[:, None]*L/(2.*law.properties(T)['mu_Pa_s'])
    c = np.sum(weights*r**2)/np.sum(weights)
    rate = MASS/WATER['rho_kg_m3']
    G = 2.*rate/(np.pi*np.sum(weights*(c-r**2)**2))
    return dict(drop_100mm_Pa=float(.1*G), heat_inner_W_m=float(
                    2.*np.pi*WATER['k_W_mK']*(inner_K-outer_K)/L),
                inner_shear_Pa=float(.5*G*(c/a-a)), outer_shear_Pa=float(.5*G*(b-c/b)),
                inner_drag_fraction=float((c-a*a)/(b*b-a*a)))


def compare(s, ratio, condition, exact):
    Ti, To, frozen = condition
    r = solve(s, Ti, To, freeze_K=frozen)
    walls = r['walls']
    values = dict(drop_100mm_Pa=.1*r['gradient_Pa_m'],
                  heat_inner_W_m=walls['inner']['heat_W_m'],
                  inner_shear_Pa=walls['inner']['mean_shear_Pa'],
                  outer_shear_Pa=walls['outer']['mean_shear_Pa'],
                  inner_drag_fraction=walls['inner']['drag_fraction'])
    radius = np.linalg.norm(s.points-s.bore.g.origin, axis=1)
    # Deliberately include the boundary mismatch of the straight chords.
    temp = Ti+(To-Ti)*np.log(radius/(ratio*OUTER))/np.log(1./ratio)
    return dict(values=values, errors={k: v/exact[k]-1. for k, v in values.items()},
                max_node_error_K=float(abs(temp-r['temperature_K']).max()), defects=r['defects'])


def report():
    cases = []
    for ratio in RATIOS:
        refs = {k: reference(ratio, *t) for k, t in CASES.items()}
        alt = {k: reference(ratio, *t, order=6) for k, t in CASES.items()}
        change = max(abs(alt[k][p]/ref[p]-1.) for k, ref in refs.items() for p in ref)
        samples = []
        for n in GRIDS:
            for shift in SHIFTS:
                record = dict(diameter_cells=n, gap_cells=n*(1.-ratio)/2., shift_cells=shift)
                samples.append(record)
                try:
                    s = section(n, ratio, shift, True)
                    record['responses'] = {k: compare(s, ratio, t, refs[k])
                                           for k, t in CASES.items()}
                except (RuntimeError, ValueError) as exc:
                    record['rejected'] = str(exc)
        cases.append(dict(radius_ratio=ratio, reference=refs,
                          relative_quadrature_change=change, samples=samples))
    stress = []
    for ratio, n in ((.8, 12.), (.5, 16.00000001), (.5, 16.000001), (.5, 16.001)):
        row = dict(radius_ratio=ratio, diameter_cells=n, shift_cells=SHIFTS[0])
        try:
            s = section(n, ratio, SHIFTS[0], True)
            row['accepted'] = compare(s, ratio, CASES['hot_inside'],
                                      reference(ratio, *CASES['hot_inside']))
        except (ValueError, RuntimeError) as exc:
            row['rejected'] = str(exc)
        stress.append(row)
    files = ['lica_thermal/'+p for p in ('component_geometry.py', 'gyroid_cut.py',
             'gyroid_exchanger.py', 'water_200kPa.json', 'water_cht.py', 'water_bore.py',
             'water_annulus.py', 'water_annular_mu.py')]
    files.extend('tools/species_checks/'+p for p in ('water_duct.py', 'water_annulus.py',
                 'water_annular_mu.py', 'test_water_annular_mu.py'))
    return dict(scope='Steady transverse conduction and axial laminar flow, fixed density',
                outer_m=OUTER, mass_kg_s=MASS, rho_kg_m3=WATER['rho_kg_m3'],
                k_W_mK=WATER['k_W_mK'], inner_outer_frozen_K=CASES, cases=cases,
                stress_probes=stress, source_sha256=source_hashes(files))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    path = parser.parse_args().out
    result = report()
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open('x', encoding='utf8', newline='\n') as f:
        json.dump(result, f, allow_nan=False, indent=2)
        f.write('\n')
