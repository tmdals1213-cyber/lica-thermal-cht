"""Independent circular, single-step reference for local annular feedback."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.linalg import solve_banded

from lica_thermal.gyroid_exchanger import WATER
from lica_thermal.water_cht import WaterLaw
from lica_thermal.water_crossmu import CrossMu, FeedbackFailure
from .water_annulus import GRIDS, MASS, OUTER, RATIOS, SHIFTS, section
from .water_duct import source_hashes

DX = .01
TIN = 303.15
WALL = (353.15, TIN)
VOLUME = MASS/WATER['rho_kg_m3']
CAP = WATER['rho_kg_m3']*WATER['cp_J_kgK']


def isothermal(ratio, temperature=TIN):
    a, b = ratio*OUTER, OUTER
    mu = WaterLaw().properties(temperature)['mu_Pa_s']
    return float(8.*mu*VOLUME/(np.pi*(b**4-a**4-(b*b-a*a)**2/np.log(b/a))))


def circular_flow(edges, mu):
    """Integrate the no-slip radial stress first, then the layer volume fluxes."""
    left, right = edges[:-1], edges[1:]
    dlog = np.log(right/left)
    delta = .5*(right**2-left**2)
    pivot = np.sum(delta/mu)/np.sum(dlog/mu)
    du = (pivot*dlog-delta)/(2.*mu)
    start = np.r_[0., np.cumsum(du)[:-1]]
    mid = .5*(right+left)
    h = .5*(right-left)
    q = np.zeros_like(mid)
    for r in (mid-h/np.sqrt(3.), mid+h/np.sqrt(3.)):
        u = start+(pivot*np.log(r/left)-.5*(r**2-left**2))/(2.*mu)
        q += 2.*np.pi*r*u*h
    if np.any(q <= 0.) or abs(du.sum()) > 1.e-10*abs(start).max():
        raise RuntimeError('Invalid radial profile')
    drive = VOLUME/q.sum()
    return float(drive), q*drive


def reference(ratio, n=1024, *, frozen=False, wall=WALL):
    """Radial control volumes, same backward axial step as the triangular solve."""
    edges = np.linspace(ratio*OUTER, OUTER, n+1)
    mid = .5*(edges[:-1]+edges[1:])
    g = 2.*np.pi*DX*WATER['k_W_mK']/np.diff(np.log(np.r_[edges[0], mid, edges[-1]]))
    law = WaterLaw()
    mu0 = np.full(n, law.properties(TIN)['mu_Pa_s'])
    _, q0 = circular_flow(edges, mu0)
    raw = np.zeros(n)
    rhs = np.zeros(n)
    rhs[[0, -1]] = g[[0, -1]]*(np.array(wall)-TIN)
    for _ in range(30):
        mu = mu0 if frozen else law.properties(TIN+raw)['mu_Pa_s']
        drive, q1 = circular_flow(edges, mu)
        # Internal radial flux is positive outwards. Both wall fluxes vanish.
        face = CAP*np.cumsum(q0-q1)[:-1]
        pos, neg = np.maximum(face, 0.), np.minimum(face, 0.)
        ab = np.zeros((3, n))
        ab[0, 1:] = -g[1:-1]+neg
        ab[2, :-1] = -g[1:-1]-pos
        ab[1] = CAP*q1+g[:-1]+g[1:]+np.r_[pos, 0.]-np.r_[0., neg]
        solution = solve_banded((1, 1), ab, rhs)
        if frozen or abs(solution-raw).max() < 1.e-9:
            break
        raw = solution
    else:
        raise RuntimeError('Circular iteration limit')
    watts = g[[0, -1]]*(np.array(wall)-TIN-solution[[0, -1]])
    gain = float(CAP*(q1 @ solution))
    if abs(gain-watts.sum()) > 1.e-8:
        raise RuntimeError('Circular energy imbalance')
    return dict(rings=n, gradient_Pa_m=drive, bulk_K=float(TIN+gain/(CAP*VOLUME)),
                inner_W=float(watts[0]), outer_W=float(watts[1]), gain_W=gain,
                imbalance_W=float(gain-watts.sum()))


def metrics(model, result, *, trace=False):
    entry, out, e, rows = (result[name] for name in ('inlet', 'outlet', 'energy', 'history'))
    q = model.flow.axial(out['velocity_m_s'])[0]
    data = dict(gradient_Pa_m=out['gradient_Pa_m'], inlet_Pa_m=entry['gradient_Pa_m'],
                bulk_K=float(q @ e['outlet_K']/VOLUME), gain_W=e['outlet_W']-e['inlet_W'],
                inner_W=e['wall_W']['inner'], outer_W=e['wall_W']['outer'],
                iterations=len(rows), raw_step_K=rows[-1]['raw_step_K'],
                coupled_force=rows[-1]['coupled_force'], relative_mu=rows[-1]['relative_mu'],
                max_mass=max(max(r['mass'].values()) for r in rows),
                max_heat=max(max(r['heat'].values()) for r in rows),
                max_momentum=max(r['momentum'] for r in rows),
                max_imbalance_W=max(abs(r['imbalance_W']) for r in rows))
    if trace:
        data['trace'] = rows
    return data


def sample(n, ratio, shift, *, trace=False, relax=1., limit=50):
    row = dict(diameter_cells=n, radius_ratio=ratio, shift=shift, relaxation=relax)
    try:
        model = CrossMu(section(n, ratio, shift, True))
        inlet = np.full(model.flow.n, TIN)
        row.update(triangles=len(inlet))
        ctrl = model.advance(DX, inlet, WALL, freeze_K=TIN)
        row['frozen'] = metrics(model, ctrl)
        sol = model.advance(DX, inlet, WALL, relax=relax, max_iter=limit)
        row['local'] = metrics(model, sol, trace=trace)
        row['relative_drive_change'] = row['local']['gradient_Pa_m']/row['frozen']['gradient_Pa_m']-1.
    except (ValueError, RuntimeError) as exc:
        row['rejected'] = str(exc)
        if isinstance(exc, FeedbackFailure):
            row['iterations_before_failure'] = len(exc.history)
            if exc.history:
                row['last'] = exc.history[-1]
    return row


def report():
    cases = []
    for ratio in RATIOS:
        cases.append(dict(radius_ratio=ratio, isothermal_Pa_m=isothermal(ratio),
                          radial=[reference(ratio, n) for n in (256, 512, 1024, 2048)],
                          frozen_radial=reference(ratio, 2048, frozen=True),
                          samples=[sample(n, ratio, shift, trace=n==32.37 and shift==SHIFTS[1])
                                   for n in GRIDS for shift in SHIFTS],
                          damped=sample(32.37, ratio, SHIFTS[1], relax=.5)))
    files = ['lica_thermal/'+f for f in ('component_geometry.py', 'gyroid_cut.py',
             'gyroid_exchanger.py', 'water_200kPa.json', 'water_cht.py', 'water_bore.py',
             'water_annulus.py', 'water_annular_mu.py', 'water_crossflux.py', 'water_crossheat.py',
             'water_crossmu.py')]
    files.extend('tools/species_checks/'+p for p in ('water_duct.py', 'water_annulus.py',
                 'water_crossmu.py', 'test_water_crossmu.py'))
    return dict(scope='One backward slab with local viscosity feedback and fixed mass',
                source_sha256=source_hashes(files), dx_m=DX, outer_m=OUTER, mass_kg_s=MASS,
                volume_m3_s=VOLUME, rho_kg_m3=WATER['rho_kg_m3'], cp_J_kgK=WATER['cp_J_kgK'],
                k_W_mK=WATER['k_W_mK'], inlet_K=TIN, wall_K=WALL, cases=cases,
                stress=[sample(n, ratio, SHIFTS[0]) for n, ratio in
                        ((12., .8), (16.00000001, .5), (16.000001, .5))],
                iteration_cap_one=sample(16.37, .5, SHIFTS[1], limit=1))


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
