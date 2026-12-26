"""Thermodynamic comparisons and small prescribed-flow water CHT fixtures."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import root

from lica_thermal.component_geometry import ComponentCut
from lica_thermal.gyroid_cut_cht import solve
from lica_thermal.gyroid_exchanger import WATER, STEEL
from lica_thermal.water_cht import WaterLaw

HOT = 363.15
COLD = 303.15


class CrossSection(ComponentCut):
    """Extruded analytic bores, using the production tetrahedron/patch builder."""

    def __init__(self, shape, h, circular):
        self.h, self.shape = h, shape
        self.family, self.kind = 'gyroid', 'exchanger'
        self.warp = False
        self.level = None
        self.pitch = .008
        self.edges = [np.arange(n+1)*h for n in shape]
        self.centres = [.5*(e[:-1]+e[1:]) for e in self.edges]
        self.cell_centres = np.stack(np.meshgrid(*self.centres, indexing='ij'), axis=-1)
        _, y, z = np.meshgrid(*self.edges, indexing='ij')
        if circular:
            self.node_field = np.stack([2.31*h-np.hypot(y-s*h, z-5*h) for s in (3.5, 10.5)])
        else:
            self.node_field = np.stack([.7*h-y, y-2.3*h])
        self.build()


def fixture(circular=False):
    g = CrossSection((10, 14, 10), .001, True) if circular else CrossSection((1, 3, 1), .002, False)
    rates = []
    for phase in (1, 2):
        flux = [np.zeros_like(a[phase]) for a in g.faces]
        area = g.faces[0][phase, 0]
        mass = (1.2e-5 if circular else 2.e-6)*(1. if phase == 1 else .8)
        flux[0][:] = mass/WATER['rho_kg_m3']*area/area.sum()
        rates.append(flux)
    return g, *rates


def constant():
    row = [WATER['rho_kg_m3'], .0007972, WATER['k_W_mK'], WATER['cp_J_kgK']]
    return WaterLaw([[275., *row], [375., *row]])


def properties():
    table = json.loads(Path('lica_thermal/water_200kPa.json').read_bytes())
    law = WaterLaw()
    output = {}
    for label, records in table['checks'].items():
        ref = np.array(records)
        T = ref[:, 0]
        result = law.properties(T)
        errors = {name: float(abs(result[name]/ref[:, i]-1.).max())
                  for i, name in enumerate(table['columns'][1:5], 1)}
        delta = ref[1:, 5]-ref[0, 5]
        errors['enthalpy_difference'] = float(abs(law.enthalpy(T[1:], T[0])/delta-1.).max())
        output[label] = errors
    return output


def linear_properties():
    samples = [[t, 990., .0006, .5+.002*(t-300.), 3900.+8.*(t-300.)]
               for t in (275., 300., 345., 375.)]
    return WaterLaw(samples)


def series_reference():
    """One axial cell, two partly wet cells. Solve the scalar balances separately."""
    g, hot, cold = fixture()
    area = g.h**2
    rate = np.array([2.e-6, 1.6e-6])

    def h(T):
        return 3900.*(T-300.)+4.*(T-300.)**2

    def balance(T):
        k = .5+.002*(T-300.)
        resistance = g.h/area*(1.6/STEEL['k_W_mK']+.35*np.sum(1./k))
        duty = (T[0]-T[1])/resistance
        return rate*(h(T)-h(np.array([HOT, COLD])))+[duty, -duty]

    ref = root(balance, [350., 315.], tol=1.e-12)
    if not ref.success or max(abs(balance(ref.x))) > 1.e-12:
        raise RuntimeError('Scalar reference failed')
    _, report = solve(g, hot, cold, HOT, COLD, water_law=linear_properties())
    observed = [report['streams'][k]['outlet_K'] for k in ('hot', 'cold')]
    return dict(reference_K=ref.x.tolist(), calculated_K=observed,
                max_error_K=float(abs(ref.x-observed).max()), heat_W=report['heat_transfer_W'],
                energy_defect=report['relative_heat_balance'],
                interface_defect=report['relative_interface_balance'])


def channels():
    g, hot, cold = fixture(True)
    old, baseline = solve(g, hot, cold, HOT, COLD)
    same, repeat = solve(g, hot, cold, HOT, COLD, water_law=constant())
    T, report = solve(g, hot, cold, HOT, COLD, water_law=WaterLaw())
    iterative, alt = solve(g, hot, cold, HOT, COLD, solver='ilu_lgmres', water_law=WaterLaw())
    return dict(cells=int(np.prod(g.shape)), reference_W=baseline['heat_transfer_W'],
                constant_replay_W=repeat['heat_transfer_W'],
                replay_max_K=float(np.nanmax(abs(old-same))),
                variable_W=report['heat_transfer_W'], iterative_W=alt['heat_transfer_W'],
                variable_iterations=report['water_iterations'], energy_defect=report['relative_heat_balance'],
                interface_defect=report['relative_interface_balance'], streams=report['streams'],
                direct_iterative_max_K=float(np.nanmax(abs(T-iterative))),
                history=report['residual_history'], property_ranges=report['water_property_ranges'])


def failures():
    from lica_thermal.water_cht import solve as variable
    g, hot, cold = fixture()
    cases = {}
    for name, kwargs in [('limit', dict(maxiter=1)), ('outside', dict(hot_K=399.))]:
        config = dict(law=WaterLaw(), hot_K=HOT, cold_K=COLD)
        try:
            variable(g, hot, cold, **{**config, **kwargs})
        except (ValueError, RuntimeError) as exc:
            cases[name] = str(exc)
        else:
            raise AssertionError('Expected rejection')
    return cases


def report():
    sources = ['lica_thermal/'+f for f in
               ('water_200kPa.json', 'water_cht.py', 'gyroid_cut_cht.py', 'gyroid_exchanger.py',
                'component_geometry.py', 'gyroid_cut.py', 'thermal_linear.py')]
    sources += ['tools/species_checks/'+f for f in
                ('water_table.py', 'water_energy.py', 'test_water_energy.py')]
    return dict(scope='Prescribed mass flux, no momentum feedback. Numerical checks only.',
                table_max_relative_errors=properties(), scalar=series_reference(),
                bores=channels(), rejections=failures(),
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
