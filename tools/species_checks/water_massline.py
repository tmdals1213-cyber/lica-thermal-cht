"""Independent bulk-water quadrature, analytic tube and native mass checks."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq

from lica_thermal.water_cht import WaterLaw
from lica_thermal.water_massline import heated_line
from lica_thermal.transient_mass import TransientMassProjection
from .water_duct import source_hashes

L = .1
D = .0005
A = np.pi*D**2/4.
M = 4.e-6
V = 4.e-9
COUNT = (8, 16, 32, 64)
CASES = dict(heat_mass=(293.15, 1., M, None, None),
             cool_mass=(353.15, -1., M, None, None),
             heat_volume=(293.15, 1., None, V, None),
             cool_volume=(353.15, -1., None, V, None),
             heat_fixed=(293.15, 1., M, None, 995.7),
             cool_fixed=(353.15, -1., M, None, 995.7))


def inputs(case):
    tin, watts, m, v, rho = CASES[case]
    return dict(length_m=L, diameter_m=D, inlet_K=tin, heat_W=watts,
                mass_kg_s=m, inlet_m3_s=v, fixed_rho=rho)


def independent(case):
    # Integrate in temperature, not in x. No use of the solver's primitive,
    # inversion, pressure correction, loss routine or spatial discretisation.
    law = WaterLaw()
    ti, q, m, v, const = CASES[case]
    def density(t):
        return float(law.properties(t)['rho_kg_m3']) if const is None else const

    def cp(t):
        return float(law.properties(t)['cp_J_kgK'])

    def weighted(t):
        props = law.properties(t)
        return float(props['cp_J_kgK']*props['mu_Pa_s'])/density(t)

    def integral(fn, t):
        a, b = sorted((ti, t))
        knots = np.arange(278.15, 374., 5.)
        return quad(fn, ti, t, points=knots[(knots > a) & (knots < b)],
                    epsabs=1.e-14, epsrel=2.e-12)[0]

    if m is None:
        m = v*density(ti)
    g = m/A
    to = brentq(lambda t: integral(cp, t)*m-q, *law.bounds, xtol=1.e-12)
    drag = 32.*L*g/D**2*(m/q)*integral(weighted, to)
    acc = (4./3.)*g**2*(1./density(to)-1./density(ti))
    return dict(inlet_K=ti, outlet_K=to, heat_W=q, flow_kg_s=m,
                volumetric_in_m3_s=m/density(ti), volumetric_out_m3_s=m/density(to),
                mass_error_if_volume_locked=density(to)/density(ti)-1.,
                drag_Pa=drag, acceleration_Pa=acc, pressure_Pa=drag+acc,
                frozen_density_kg_m3=const)


def synthetic(n, op):
    # Linear density and constant cp, mu: the drag integral is logarithmic.
    table = [[290., 1000., .001, .6, 4000.], [350., 900., .001, .6, 4000.]]
    model = heated_line(op, cells=n, length_m=L, diameter_m=D, inlet_K=290.,
                        mass_kg_s=M, heat_W=M*4000.*54., law=WaterLaw(table))
    g = M/A
    drag = 32.*.001*L*g/D**2*np.log(1000./910.)/90.
    accel = (4./3.)*g*g*(1./910.-1./1000.)
    return dict(n=n, exact_Pa=float(drag+accel), pressure_Pa=model['inlet_Pa'],
                relative_error=float(model['inlet_Pa']/(drag+accel)-1.),
                delta_acceleration_Pa=float(model['acceleration_Pa']-accel))


def rejection(op):
    errors = {}
    for key, change in [('lagged', dict(max_passes=1)), ('table_bounds', dict(heat_W=2.)),
                        ('two_controls', dict(inlet_m3_s=V))]:
        try:
            heated_line(op, cells=32, **{**inputs('heat_mass'), **change})
        except (ValueError, RuntimeError) as error:
            errors[key] = str(error)
        else:
            raise AssertionError(key)
    return errors


def report():
    op = TransientMassProjection('build/transient_mass_001')
    refs = {case: independent(case) for case in CASES}
    grids = {}
    for case, ref in refs.items():
        values = []
        for n in COUNT:
            r = heated_line(op, cells=n, **inputs(case))
            values.append(dict(n=n, pressure_Pa=r['inlet_Pa'], passes=r['passes'],
                               in_kg_s=float(r['mass_kg_s'][0]),
                               out_kg_s=float(r['mass_kg_s'][-1]),
                               in_m3_s=float(r['volume_m3_s'][0]),
                               out_m3_s=float(r['volume_m3_s'][-1]),
                               energy_W=float(r['energy_W'][-1]),
                               pressure_error_rel=r['inlet_Pa']/ref['pressure_Pa']-1.,
                               outlet_error_K=float(r['temperature_K'][-1]-ref['outlet_K']),
                               max_Re=float(max(r['Re'])), mass_error_rel=r['mass_residual'],
                               cell_energy_error_W=r['max_cell_W'],
                               momentum_error_rel=r['momentum_residual']))
        grids[case] = values
    sources = ['lica_thermal/'+f for f in ('water_massline.py', 'water_cht.py',
               'transient_mass.py', 'water_200kPa.json')]
    sources += ['src/pressure_projection.f90', 'src/transient_mass_bridge.f90',
                'tools/build_transient_mass.py', 'tools/species_checks/water_massline.py',
                'tools/species_checks/water_duct.py',
                'tools/species_checks/test_water_massline.py']
    return dict(scope='Steady bulk line, prescribed heating or cooling, no radial resolution',
                length_m=L, diameter_m=D, law_pressure_Pa=WaterLaw().pressure_Pa,
                pseudo_s=.001, reference=refs, resolved=grids,
                log_reference=[synthetic(n, op) for n in COUNT],
                rejected=rejection(op), source_sha256=source_hashes(sources))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    dest = parser.parse_args().out
    payload = report()
    dest.parent.mkdir(exist_ok=True, parents=True)
    with dest.open('x', encoding='utf8', newline='\n') as f:
        json.dump(payload, f, indent=2, allow_nan=False)
        f.write('\n')
