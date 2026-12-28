"""Temperature-space reference and discrete operating points for one water tube."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import brentq, minimize_scalar

from lica_thermal.water_cht import WaterLaw
from lica_thermal.water_operating import pressure_line, UnbracketedPressure
from lica_thermal.transient_mass import TransientMassProjection
from .water_duct import source_hashes

L, D = .1, .0005
A = np.pi*D**2/4.
GRIDS = (8, 16, 32, 64, 128)
# inlet K, heat W, pressure drop Pa, trial mg/s, reference outlet C, frozen density
CASES = {
    'heat': (293.15, 1., 155., (3.1, 5.), (40., 95.), None),
    'cool': (353.15, -1., 155., (3.6, 5.), (14., 45.), None),
    'heat_fixed': (293.15, 1., 155., (3.1, 5.), (40., 95.), 995.7),
    'cool_fixed': (353.15, -1., 155., (3.6, 5.), (14., 45.), 995.7),
    'cool_lower': (353.15, -1., 149.7, (3.19, 3.325), (5., 8.), None),
    'cool_upper': (353.15, -1., 149.7, (3.325, 3.7), (8.5, 18.), None),
}


def inputs(case):
    ti, watts, dp, interval, _, rho = CASES[case]
    return dict(length_m=L, diameter_m=D, inlet_K=ti, heat_W=watts,
                pressure_drop_Pa=dp, bracket_kg_s=np.array(interval)*1.e-6,
                fixed_rho=rho)


def thermal_reference(ti, watts, fixed_rho=None, order=16):
    """Use outlet temperature as the unknown. Integrate across each property knot."""
    law = WaterLaw()
    knots = np.asarray(json.loads(Path('lica_thermal/water_200kPa.json').read_bytes())['HEOS'])[:, 0]
    x, w = np.polynomial.legendre.leggauss(order)

    def evaluate(to):
        lo, hi = sorted((ti, to))
        edges = np.r_[lo, knots[(lo < knots) & (knots < hi)], hi]
        half = np.diff(edges)[:, None]/2.
        T = edges[:-1, None] + half*(1.+x)
        prop = law.properties(T)
        rho = prop['rho_kg_m3'] if fixed_rho is None else fixed_rho
        end = law.properties([ti, to])['rho_kg_m3']
        if fixed_rho is not None:
            end.fill(fixed_rho)
        cp_weights = np.sign(to-ti)*half*w*prop['cp_J_kgK']
        delta_h = cp_weights.sum()
        m = watts/delta_h
        nu_mean = np.sum(cp_weights*prop['mu_Pa_s']/rho)/delta_h
        friction = 32.*L*m*nu_mean/(D**2*A)
        accel = 4./3.*(m/A)**2*(1./end[-1]-1./end[0])
        return dict(outlet_K=float(to), flow_kg_s=float(m), pressure_Pa=float(friction+accel),
                    friction_Pa=float(friction), acceleration_Pa=float(accel),
                    in_m3_s=float(m/end[0]), out_m3_s=float(m/end[1]))
    return evaluate


def independent(case, order=16):
    ti, q, dp, _, limits, const = CASES[case]
    ref = thermal_reference(ti, q, const, order)
    out = brentq(lambda t: ref(t)['pressure_Pa']-dp, *np.add(273.15, limits), xtol=1.e-12)
    return ref(out)


def turning_point():
    ref = thermal_reference(353.15, -1.)
    result = minimize_scalar(lambda t: ref(t)['pressure_Pa'], method='bounded',
                             bounds=(278.15, 293.15), options={'xatol': 1.e-9})
    if not result.success:
        raise RuntimeError('Unresolved pressure minimum')
    return ref(result.x)


def analytic(op):
    # Constant cp and rho, linear viscosity. Mean viscosity is affine in 1/m.
    rho, cp, slope = 1000., 4000., -8.e-6
    table = [[t, rho, .001+slope*(t-300.), .6, cp] for t in (290., 360.)]
    watts, dp = .4, 120.
    prefactor = 32.*L/(A*D**2*rho)
    exact = (dp/prefactor-slope*watts/(2.*cp))/.001
    frozen = dp/(prefactor*.001)
    r = pressure_line(op, cells=16, diameter_m=D, length_m=L, pressure_drop_Pa=dp,
                      bracket_kg_s=(2.e-6, 6.e-6), law=WaterLaw(table), inlet_K=300., heat_W=watts)
    return dict(exact_kg_s=float(exact), flow_kg_s=r['flow_kg_s'],
                relative_error=float(r['flow_kg_s']/exact-1.), frozen_mu_kg_s=float(frozen))


def scan(op, case, n, dp=None):
    kw = inputs(case)
    if dp is not None:
        kw['pressure_drop_Pa'] = dp
    try:
        r = pressure_line(op, cells=n, **kw)
    except UnbracketedPressure as error:
        return dict(cells=n, rejected=str(error))
    return dict(cells=n, flow_kg_s=r['flow_kg_s'], outlet_K=float(r['temperature_K'][-1]),
                in_m3_s=float(r['volume_m3_s'][0]), out_m3_s=float(r['volume_m3_s'][-1]),
                mass_error=r['mass_residual'], max_cell_W=r['max_cell_W'],
                power_error_W=float(r['energy_W'][-1]-kw['heat_W']),
                momentum_error=r['momentum_residual'], pressure_error_Pa=r['pressure_error_Pa'],
                max_Re=float(max(r['Re'])), evaluations=r['evaluations'])


def report():
    op = TransientMassProjection('build/transient_mass_001')
    cases = {}
    for key, (ti, q, dp, interval, limits, fixed) in CASES.items():
        ref = independent(key)
        data = [scan(op, key, n) for n in GRIDS]
        for r in data:
            if 'rejected' not in r:
                r['flow_error_rel'] = r['flow_kg_s']/ref['flow_kg_s']-1.
                r['temperature_error_K'] = r['outlet_K']-ref['outlet_K']
        cases[key] = dict(inlet_K=ti, heat_W=q, drop_Pa=dp, fixed_rho=fixed,
                          bracket_mg_s=interval, reference_bracket_C=limits, reference=ref,
                          quadrature_change_rel=independent(key, 8)['flow_kg_s']/ref['flow_kg_s']-1.,
                          grids=data)
    failed = {}
    for key, change in (('mass_limit', dict(bracket_kg_s=(3.e-6, 6.e-6))),
                        ('paired_roots', dict(bracket_kg_s=(3.19e-6, 5.e-6))),
                        ('one_pressure_iteration', dict(max_iter=1)),
                        ('one_momentum_pass', dict(max_passes=1))):
        try:
            pressure_line(op, cells=64, **{**inputs('cool_lower'), **change})
        except (ValueError, RuntimeError) as error:
            failed[key] = str(error)
        else:
            raise AssertionError(key)
    sources = ['lica_thermal/'+f for f in ('water_operating.py', 'water_massline.py',
               'water_cht.py', 'transient_mass.py', 'water_200kPa.json')]
    sources += ['src/pressure_projection.f90', 'src/transient_mass_bridge.f90',
                'tools/build_transient_mass.py', 'tools/species_checks/water_operating.py',
                'tools/species_checks/water_duct.py', 'tools/species_checks/test_water_operating.py']
    return dict(scope='Pressure-controlled steady bulk tube, no stability or radial solution',
                length_m=L, diameter_m=D, property_pressure_Pa=WaterLaw().pressure_Pa,
                pseudo_s=.001, cases=cases, analytic=analytic(op), rejected=failed,
                near_minimum=turning_point(),
                below_minimum=dict(drop_Pa=149.55, scans={key: [scan(op, key, n, 149.55)
                                   for n in GRIDS] for key in ('cool_lower', 'cool_upper')}),
                source_sha256=source_hashes(sources))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    path = parser.parse_args().out
    data = report()
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open('x', encoding='utf8', newline='\n') as f:
        json.dump(data, f, allow_nan=False, indent=2)
        f.write('\n')
