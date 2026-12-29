"""Reference comparisons for two laminar streams and a conducting cylinder."""
import argparse
import json
from pathlib import Path

import numpy as np

from lica_thermal.gyroid_exchanger import WATER
from lica_thermal.water_cylwall import solve
from .water_annular_mu import reference as radial
from .water_annulus import MASS, OUTER, SHIFTS
from .water_duct import source_hashes

R = np.array([.4, .75, 1.05, 1.4])*1.e-3
RATES = (.0001, .00015)
GRIDS = (28.37, 44.37, 64.37)
CASES = dict(hot_inside=(353.15, 293.15, 5., None),
             hot_outside=(293.15, 353.15, 5., None),
             resistive=(353.15, 293.15, .3, None),
             frozen=(353.15, 293.15, 5., 323.15))


def inputs(n, shift=SHIFTS[0], case=CASES['hot_inside']):
    Ti, To, k, freeze = case
    return dict(radii_m=R.copy(), spacing_m=2.*R[-1]/n, mass_kg_s=RATES,
                inner_K=Ti, outer_K=To, solid_k_W_mK=k, shift_cells=shift,
                freeze_K=freeze)


def reference(case, order=12):
    Ti, To, k, freeze = case
    kw = WATER['k_W_mK']
    resistance = np.log(R[1:]/R[:-1])/(2.*np.pi*np.array([kw, k, kw]))
    heat = (Ti-To)/resistance.sum()
    T = np.r_[Ti, Ti-heat*np.cumsum(resistance)]
    T[-1] = To
    data = dict(heat_W_m=float(heat), interface_K=T[1:3].tolist(),
                flux_W_m2=(heat/(2.*np.pi*R[1:3])).tolist(),
                drop_100mm_Pa=[], shear_Pa=[])
    for i, mass in zip((0, 2), RATES):
        # At fixed radius ratio the normalized solution is unchanged.
        # Pressure gradient scales as volume/radius^4 and stress as volume/radius^3.
        s = radial(R[i]/R[i+1], T[i], T[i+1], freeze, order)
        scale = OUTER/R[i+1]
        data['drop_100mm_Pa'].append(float(s['drop_100mm_Pa']*(mass/MASS)*scale**4))
        for wall in ('inner', 'outer'):
            data['shear_Pa'].append(float(s[wall+'_shear_Pa']*(mass/MASS)*scale**3))
    return data


def compare(state, exact):
    walls, flows = state['interfaces'], state['flows']
    data = dict(heat_W_m=state['heat_W_m'], interface_K=[x['temperature_K'] for x in walls],
                flux_W_m2=[x['flux_W_m2'] for x in walls],
                drop_100mm_Pa=[.1*f['gradient_Pa_m'] for f in flows],
                shear_Pa=[f['shear_Pa'][side] for f in flows for side in ('inner', 'outer')])
    errors = {}
    for key, value in data.items():
        diff = np.asarray(value)-exact[key]
        errors[key] = (diff if key == 'interface_K' else diff/exact[key]).tolist()
    jump, local = [], []
    for wall, ref in zip(walls, exact['flux_W_m2']):
        q = wall['midpoint_radial_flux_W_m2']/ref
        length = wall['chord_m']
        jump.append(float(np.sqrt(np.average((q[0]-q[1])**2, weights=length))))
        local.append(np.sqrt(np.average((q-1.)**2, weights=length, axis=1)).tolist())
    return dict(values=data, relative_errors_except_K=errors,
                relative_rms_jump=jump, relative_rms_one_sided=local,
                balance=state['defects'], flow_balance=[s['defects'] for s in flows])


def sample(n, shift, case, exact):
    record = dict(diameter_cells=n, shift_cells=shift)
    try:
        record.update(compare(solve(**inputs(n, shift, case)), exact))
    except (ValueError, RuntimeError) as exc:
        record['rejected'] = str(exc)
    return record


def report():
    cases = {}
    for name, case in CASES.items():
        ref, alt = reference(case), reference(case, order=6)
        change = max(np.max(abs(np.asarray(alt[k])/ref[k]-1.))
                     for k in ('drop_100mm_Pa', 'shear_Pa'))
        cases[name] = dict(inner_outer_K_solid_k_freeze_K=case, reference=ref,
                           relative_quadrature_change=float(change),
                           samples=[sample(n, s, case, ref) for n in GRIDS for s in SHIFTS])
    probes = [sample(n, SHIFTS[0], CASES['hot_inside'], cases['hot_inside']['reference'])
              for n in (12., 20., 28.00000001, 28.000001, 28.001)]
    files = ['lica_thermal/'+p for p in ('component_geometry.py', 'gyroid_cut.py',
             'gyroid_exchanger.py', 'water_200kPa.json', 'water_cht.py', 'water_bore.py',
             'water_annulus.py', 'water_annular_mu.py', 'water_cylwall.py')]
    files.extend('tools/species_checks/'+p for p in ('water_duct.py', 'water_annulus.py',
                 'water_annular_mu.py', 'water_cylwall.py', 'test_water_cylwall.py'))
    return dict(scope='Axially invariant, fixed-density laminar flow and radial conduction',
                radii_m=R.tolist(), mass_kg_s=RATES, rho_kg_m3=WATER['rho_kg_m3'],
                water_k_W_mK=WATER['k_W_mK'], cases=cases,
                stress_probes=probes, source_sha256=source_hashes(files))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    path = parser.parse_args().out
    if path.exists():
        parser.error('Choose a new evidence path')
    result = report()
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open('x', encoding='utf8', newline='\n') as f:
        json.dump(result, f, allow_nan=False, indent=2)
        f.write('\n')
