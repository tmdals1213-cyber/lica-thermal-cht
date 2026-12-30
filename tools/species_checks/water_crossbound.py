"""Track the entrance failure, frozen operator signs and conservative retries."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.sparse.linalg import splu

from lica_thermal.gyroid_exchanger import WATER
from lica_thermal.water_crossbound import BoundedMu
from .water_annulus import GRIDS, MASS, OUTER, RATIOS, SHIFTS, section
from .water_crossmarch import CAP, DX, TIN, VOLUME, WALL, inputs, radial, sample
from .water_duct import source_hashes


FIRST = DX/32.


def frozen(model, dx=FIRST, wall=WALL):
    t = np.full(model.flow.n, TIN)
    u = model.profile(t, freeze_K=TIN)['velocity_m_s']
    q = model.flow.axial(u)[0]
    args = (u, u, dx, t, wall, np.zeros_like(t))
    raw = model.heat.base.advance(*args)
    out = model.heat.advance(*args)
    return q, raw, out


def condensed(model, q, *, diagonal=False, dx=FIRST):
    """Eliminate fluxes only on tiny meshes. Return three unit responses."""
    h = model.heat.base
    n = h.flow.n
    if n > 700:
        raise ValueError('Dense diagnostic only for tiny sections')
    gram = model.heat.mixed_gram(np.ones(n, bool)) if diagonal else h.gram
    wall = np.zeros((gram.shape[0], 2))
    for j, name in enumerate(('inner', 'outer')):
        wall[h.boundary[name], j] = 1.
    # M j = B^T theta - E wall, B j + D theta = D theta_in.
    # The mass diagonal D is strictly positive without transverse flow.
    D = CAP*q/(WATER['k_W_mK']*dx)
    lu = splu(gram.tocsc())
    response = h.div @ lu.solve(np.column_stack([h.div.T.toarray(), wall]))
    S, W = response[:, :n], response[:, n:]
    a = S+np.diag(D)
    unit = np.linalg.solve(a, np.column_stack([W, D]))
    off = S.copy()
    np.fill_diagonal(off, 0.)
    scaled = off/np.diag(a)[:, None]
    return unit, dict(positive_offdiagonal_rows=int((scaled.max(axis=1)>1.e-12).sum()),
                      largest_scaled_positive=float(max(0., scaled.max())),
                      min_wall_rhs=float(W.min()), inlet_diagonal_min=float(D.min()),
                      min_inner_unit=float(unit[:, 0].min()),
                      min_outer_unit=float(unit[:, 1].min()),
                      min_inlet_unit=float(unit[:, 2].min()),
                      partition_error=float(abs(unit.sum(axis=1)-1.).max()))


def geometry(model, bad):
    b = model.section.bore
    p = b.points[b.tri]
    v = np.roll(p, 1, axis=1)-p
    w = np.roll(p, -1, axis=1)-p
    dot = (v*w).sum(axis=2)
    cosine = dot/(np.linalg.norm(v, axis=2)*np.linalg.norm(w, axis=2))
    obtuse = cosine.min(axis=1) < -1.e-10
    small = b.weight < (.5-1.e-10)*b.g.h**2
    return dict(triangles=len(bad), obtuse=int(obtuse.sum()), sub_half_square=int(small.sum()),
                outside_obtuse=int((bad & obtuse).sum()),
                outside_sub_half_square=int((bad & small).sum()))


def first_case(n, ratio, shift, ref):
    model = BoundedMu(section(n, ratio, shift, True))
    q, raw, out = frozen(model)
    def metrics(e):
        t = e['outlet_K']
        return dict(min_K=float(t.min()), max_K=float(t.max()),
                    inner_W=e['wall_W']['inner'], outer_W=e['wall_W']['outer'],
                    inner_error_W=e['wall_W']['inner']-ref['inner_W'],
                    outer_error_W=e['wall_W']['outer']-ref['outer_W'],
                    bulk_error_K=float(q @ t/VOLUME-ref['bulk_K']),
                    max_energy_check=max(e['energy_checks'].values()),
                    imbalance_W=e['imbalance_W'])
    bad = (raw['outlet_K'] < TIN-1.e-9) | (raw['outlet_K'] > WALL[0]+1.e-9)
    corr = out['correction']
    row = dict(diameter_cells=n, shift=shift, geometry=geometry(model, bad),
               outside=int(bad.sum()), outside_volume=float(q[bad].sum()/VOLUME),
               raw=metrics(raw), corrected=metrics(out), changed=int(corr['mask'].sum()),
               changed_volume=corr['volume_fraction'], changed_area=corr['area_fraction'],
               retries=len(corr['passes'])-1)
    if n==GRIDS[0]:
        unit, row['rt0'] = condensed(model, q)
        _, row['diagonal'] = condensed(model, q, diagonal=True)
        predicted = TIN+(WALL[0]-TIN)*unit[:, 0]
        row['condensed_error_K'] = float(abs(predicted-raw['outlet_K']).max())
    return row


def retry(n, ratio, steps):
    model = BoundedMu(section(n, ratio, SHIFTS[1], True))
    observed = []
    original = model.heat.advance
    def tracked(*args, **kwargs):
        e = original(*args, **kwargs)
        corr = e['correction']
        observed.append((len(corr['passes'])-1, int(corr['mask'].sum())))
        return e
    model.heat.advance = tracked
    result = sample(model, steps)
    result.update(diameter_cells=n, heat_calls=len(observed),
                  corrected_calls=sum(p>0 for p, _ in observed),
                  max_retries=max(p for p, _ in observed),
                  full_fallback_calls=sum(k==model.flow.n for _, k in observed))
    if 'rejected' not in result:
        ref = radial(ratio, *inputs(steps))
        result['radial'] = ref
        result['relative_drive_error'] = result['drop_Pa']/ref['drop_Pa']-1.
        result['bulk_error_K'] = result['bulk_K']-ref['bulk_K']
        for side in ('inner', 'outer'):
            result[side+'_error_W'] = result[side+'_W']-ref[side+'_W']
    return result


def report():
    files = ['lica_thermal/'+f for f in ('component_geometry.py', 'gyroid_cut.py',
             'gyroid_exchanger.py', 'water_200kPa.json', 'water_cht.py', 'water_bore.py',
             'water_annulus.py', 'water_annular_mu.py', 'water_crossflux.py', 'water_crossheat.py',
             'water_crossmu.py', 'water_crossmarch.py', 'water_crossbound.py')]
    files.extend('tools/species_checks/'+p for p in ('water_duct.py', 'water_annulus.py',
                 'water_crossmu.py', 'water_crossmarch.py', 'water_crossbound.py',
                 'test_water_crossbound.py'))
    baseline = 'evidence/water_crossmarch.json'
    prior = json.loads(Path(baseline).read_bytes())
    cases = []
    for ratio in RATIOS:
        ref = radial(ratio, np.array([0., FIRST]), np.array([WALL]), frozen=True)
        old = next(c for c in prior['cases'] if c['ratio']==ratio)
        failed = [v for v in old['cut'] if 'rejected' in v]
        if any('temperature bound' not in v['rejected'] for v in failed):
            raise ValueError('Unexpected historical failure')
        cases.append(dict(ratio=ratio, frozen_reference=ref,
                          first=[first_case(n, ratio, shift, ref)
                                 for n in GRIDS for shift in SHIFTS],
                          retest=[retry(v['diameter_cells'], ratio, v['steps']) for v in failed]))
    return dict(scope='Frozen first slab and retries of previously rejected local viscosity cases',
                source_sha256=source_hashes(files+[baseline]), length_m=DX, first_dx_m=FIRST,
                outer_m=OUTER, mass_kg_s=MASS, volume_m3_s=VOLUME, rho_kg_m3=WATER['rho_kg_m3'],
                cp_J_kgK=WATER['cp_J_kgK'], k_W_mK=WATER['k_W_mK'], inlet_K=TIN,
                wall_K=WALL, retest_shift=SHIFTS[1], cases=cases)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    dest = parser.parse_args().out
    if dest.exists():
        parser.error('Choose a new evidence path')
    result = report()
    dest.parent.mkdir(exist_ok=True, parents=True)
    with dest.open('x', encoding='utf8', newline='\n') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')
