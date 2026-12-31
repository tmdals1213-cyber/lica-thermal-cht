"""Separate changes of the physical inlet wall profile from mesh effects."""
import argparse
import json
from pathlib import Path
import numpy as np

from lica_thermal.gyroid_exchanger import WATER
from lica_thermal.water_crossbound import BoundedMu
from lica_thermal.water_crossmarch import MarchFailure
from lica_thermal.water_crossramp import march, slab_walls
from .water_annulus import GRIDS, MASS, OUTER, RATIOS, SHIFTS, section
from .water_crossmarch import DX, TIN, VOLUME, WALL, radial
from .water_duct import source_hashes


def inputs(kind):
    x = np.linspace(0., DX, 17)
    if kind == 'split':
        x = np.insert(x, 1, x[1]/2.)
    if kind == 'step':
        return x, [0., DX], [WALL, WALL]
    if kind not in ('ramp', 'split'):
        raise ValueError('Unknown entrance')
    return x, [0., DX/4., DX], [(TIN, TIN), WALL, WALL]


def wall_reference(x, kind):
    """Independent antiderivative for a single ramp ending at L/4."""
    end = DX/4.
    primitive = np.where(x < end, x*x/(2.*end), x-.5*end)
    scale = np.ones(len(x)-1) if kind == 'step' else np.diff(primitive)/np.diff(x)
    return np.column_stack([TIN+(WALL[0]-TIN)*scale, np.full_like(scale, TIN)])


def sample(n, ratio, shift, kind, ref, *, first=False, limit=50):
    m = BoundedMu(section(n, ratio, shift, True))
    x, knots, pairs = inputs(kind)
    if first:
        x = x[:2]
    calls = []
    base = m.heat.advance

    def track(*args, **kwargs):
        e = base(*args, **kwargs)
        correction = e['correction']
        seed = correction['passes'][0]
        lo, hi = correction['limits_K']
        calls.append(dict(raw_outside=seed['outside'],
                          raw_excursion_K=max(0., lo-seed['min_K'], seed['max_K']-hi),
                          retries=len(correction['passes'])-1,
                          area=correction['area_fraction'],
                          volume_flow=correction['volume_fraction']))
        return e

    m.heat.advance = track
    row = dict(diameter_cells=n, shift=shift, first_only=first)
    try:
        a = march(m, x, np.full(m.flow.n, TIN), knots, pairs, max_iter=limit)
    except MarchFailure as exc:
        return dict(**row, rejected=str(exc), slab=exc.slab, diagnostics=exc.diagnostics)
    slabs = a['slabs']
    peak = {k: max(abs(r[k]) for r in slabs) for k in
            ('interface_W', 'max_mass', 'max_heat', 'coupled_force', 'relative_mu')}
    peak.update({k: max(c[k] for c in calls) for k in calls[0]})
    return dict(**row, peak=peak, solves=len(calls),
                corrected_calls=sum(c['retries'] > 0 for c in calls),
                bulk_error_K=a['outlet_bulk_K']-ref['bulk_K'],
                inner_error_W=a['wall_W']['inner']-ref['inner_W'],
                outer_error_W=a['wall_W']['outer']-ref['outer_W'],
                drop_relative=a['drop_Pa']/ref['drop_Pa']-1.,
                imbalance_W=a['imbalance_W'], gain_W=a['gain_W'])


def report():
    paths = ['lica_thermal/'+f for f in ('component_geometry.py', 'gyroid_cut.py',
             'gyroid_exchanger.py', 'water_200kPa.json', 'water_cht.py', 'water_bore.py',
             'water_annulus.py', 'water_annular_mu.py', 'water_crossflux.py', 'water_crossheat.py',
             'water_crossmu.py', 'water_crossmarch.py', 'water_crossbound.py', 'water_crossramp.py')]
    paths += ['tools/species_checks/'+f for f in ('water_duct.py', 'water_annulus.py',
              'water_crossmu.py', 'water_crossmarch.py', 'water_crossramp.py',
              'test_water_crossramp.py')]
    rows = []
    for ratio in RATIOS:
        for kind in ('step', 'ramp', 'split'):
            x, knots, pairs = inputs(kind)
            wall = wall_reference(x, kind)
            if np.max(abs(wall-slab_walls(x, knots, pairs))) > 1.e-10:
                raise ArithmeticError('Wall average mismatch')
            item = dict(ratio=ratio, kind=kind, steps=len(wall), first_dx_m=float(x[1]),
                        first_inner_K=float(wall[0, 0]))
            for first, mode in [(True, 'entrance'), (False, 'full')]:
                s = 1 if first else len(wall)
                ref = radial(ratio, x[:s+1], wall[:s])
                fine = radial(ratio, x[:s+1], wall[:s], rings=1024)
                shift = SHIFTS if first else [SHIFTS[1]]
                results = [sample(n, ratio, offset, kind, ref, first=first)
                           for n in GRIDS[:2] for offset in shift]
                item[mode] = dict(reference=ref, finer_reference=fine, cut=results)
            rows.append(item)
            print(ratio, kind, 'complete', flush=True)
    return dict(scope='Fixed density, temperature-dependent viscosity, two-wall schedules',
                source_sha256=source_hashes(paths), length_m=DX, outer_m=OUTER,
                mass_kg_s=MASS, volume_m3_s=VOLUME, rho_kg_m3=WATER['rho_kg_m3'],
                cp_J_kgK=WATER['cp_J_kgK'], k_W_mK=WATER['k_W_mK'],
                inlet_K=TIN, hot_K=WALL[0], ramp_end_m=DX/4., cases=rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    dest = parser.parse_args().out
    if dest.exists():
        parser.error('Choose a new path')
    result = report()
    with dest.open('x', encoding='utf8', newline='\n') as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write('\n')
