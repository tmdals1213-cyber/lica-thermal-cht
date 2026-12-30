"""Separate concentric-ring march and bounded cut-grid comparisons."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.linalg import solve_banded

from lica_thermal.gyroid_exchanger import WATER
from lica_thermal.water_cht import WaterLaw
from lica_thermal.water_crossmarch import CrossMu, MarchFailure, solve
from .water_annulus import GRIDS, MASS, OUTER, RATIOS, SHIFTS, section
from .water_crossmu import CAP, DX, TIN, VOLUME, WALL, circular_flow
from .water_duct import source_hashes


def inputs(count):
    return np.linspace(0., DX, count+1), np.tile(WALL, (count, 1))


def radial(ratio, edges, walls, *, rings=512, frozen=False):
    """One-dimensional FV in r. No P2, triangle flux or cut geometry data."""
    r = np.linspace(ratio*OUTER, OUTER, rings+1)
    mid = (r[1:]+r[:-1])*.5
    conductance = 2.*np.pi*WATER['k_W_mK']/np.diff(np.log(np.r_[r[0], mid, r[-1]]))
    law = WaterLaw()
    temperature = np.zeros(rings)
    mu0 = law.properties(temperature+TIN)['mu_Pa_s']
    initial, flow = circular_flow(r, mu0)
    pressure = [initial]
    rates = []
    worst = 0.
    for dx, pair in zip(np.diff(edges), walls, strict=True):
        g = conductance*dx
        rhs = CAP*flow*temperature
        rhs[[0, -1]] += g[[0, -1]]*(pair-TIN)
        trial = temperature
        for _ in range(40):
            mu = mu0 if frozen else law.properties(TIN+trial)['mu_Pa_s']
            drive, new = circular_flow(r, mu)
            face = CAP*np.cumsum(flow-new)[:-1]
            left, right = np.maximum(face, 0.), np.minimum(face, 0.)
            bands = np.zeros((3, rings))
            bands[2, :-1] = -g[1:-1]-left
            bands[0, 1:] = -g[1:-1]+right
            bands[1] = CAP*new+g[1:]+g[:-1]+np.r_[left, 0.]-np.r_[0., right]
            solution = solve_banded((1, 1), bands, rhs)
            if frozen or abs(solution-trial).max() < 1.e-9:
                break
            trial = solution
        else:
            raise RuntimeError('Ring iteration did not close')
        if (solution.min() < min(temperature.min(), pair.min()-TIN)-1.e-8
                or solution.max() > max(temperature.max(), pair.max()-TIN)+1.e-8):
            raise RuntimeError('Unbounded ring temperatures')
        watts = g[[0, -1]]*(pair-TIN-solution[[0, -1]])
        residual = CAP*(new @ solution-flow @ temperature)-watts.sum()
        worst = max(worst, abs(float(residual)))
        rates.append(watts)
        pressure.append(drive)
        flow, temperature = new, solution
    duty = np.sum(rates, axis=0)
    gain = float(CAP*(flow @ temperature))
    mismatch = gain-float(duty.sum())
    if (not np.isfinite([gain, worst, mismatch]).all() or abs(mismatch) > 1.e-8
            or worst > 1.e-8):
        raise RuntimeError('Ring energy mismatch')
    p = np.asarray(pressure)
    return dict(steps=len(rates), rings=rings, frozen=frozen, gain_W=gain,
                bulk_K=float(TIN+gain/(CAP*VOLUME)), imbalance_W=mismatch,
                inner_W=float(duty[0]), outer_W=float(duty[1]), max_local_W=worst,
                drop_Pa=float(np.trapezoid(p, edges)),
                right_Pa=float(np.sum(p[1:]*np.diff(edges))),
                end_gradient_Pa=float(p[-1]*(edges[-1]-edges[0])))


def sample(model, count, *, frozen=False, limit=50, trace=False):
    x, walls = inputs(count)
    meta = dict(steps=count, frozen=frozen)
    try:
        a = solve(model, x, np.full(model.flow.n, TIN), walls,
                  freeze_K=TIN if frozen else None, max_iter=limit)
    except MarchFailure as exc:
        return dict(**meta, rejected=str(exc), slab=exc.slab, diagnostics=exc.diagnostics)
    slabs = a['slabs']
    peak = {key:max(abs(r[key]) for r in slabs) for key in
            ('max_mass', 'max_heat', 'interface_W', 'rebuilt_flux_L1', 'replay_K',
             'relative_mu', 'coupled_force', 'iterations')}
    out = dict(**meta, bulk_K=a['outlet_bulk_K'], gain_W=a['gain_W'],
               inner_W=a['wall_W']['inner'], outer_W=a['wall_W']['outer'],
               imbalance_W=a['imbalance_W'], drop_Pa=a['drop_Pa'], right_Pa=a['right_Pa'],
               end_gradient_Pa=a['end_gradient_Pa'], peak=peak)
    if trace:
        out['slabs'] = slabs
    return out


def entrance(model, *, frozen):
    """Inspect one raw slab only. Never carry an inadmissible field forward."""
    step = model.advance(DX/32., np.full(model.flow.n, TIN), WALL,
                         freeze_K=TIN if frozen else None)
    q = model.flow.axial(step['outlet']['velocity_m_s'])[0]
    energy = step['energy']
    t = energy['outlet_K']
    outside = (t < TIN-1.e-8) | (t > WALL[0]+1.e-8)
    # Hypothetical positive energy increment from raising cold spots to TIN.
    # Do not change the simulated temperatures or include this in the duty.
    return dict(frozen=frozen, dx_m=DX/32., triangles=len(t),
                minimum_K=float(t.min()), maximum_K=float(t.max()),
                outside_count=int(outside.sum()),
                outside_flow_fraction=float(q[outside].sum()/VOLUME),
                cold_deficit_W=float(CAP*(q @ np.maximum(TIN-t, 0.))),
                imbalance_W=energy['imbalance_W'])


def evidence(ratio):
    ref = [radial(ratio, *inputs(k)) for k in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512)]
    check = radial(ratio, *inputs(512), rings=1024)
    cuts, first = [], []
    for n, counts in zip(GRIDS, ((1, 2, 4, 8, 16, 32), (1, 2, 4, 8, 16, 32, 64), (4, 8))):
        model = CrossMu(section(n, ratio, SHIFTS[1], True))
        first.append(dict(diameter_cells=n, local=entrance(model, frozen=False),
                          frozen=entrance(model, frozen=True)))
        for k in counts:
            row = sample(model, k, trace=n==32.37 and k==4)
            row.update(diameter_cells=n, triangles=model.flow.n)
            if 'rejected' not in row:
                matched = next(b for b in ref if b['steps']==k)
                row['section_error_Pa'] = row['drop_Pa']-matched['drop_Pa']
                row['section_error_K'] = row['bulk_K']-matched['bulk_K']
                row['axial_indicator_Pa'] = matched['drop_Pa']-check['drop_Pa']
                row['axial_indicator_K'] = matched['bulk_K']-check['bulk_K']
            cuts.append(row)
        if n==32.37:
            frozen = sample(model, 8, frozen=True)
            rejected = sample(model, 2, limit=1)
    return dict(ratio=ratio, radial=ref, refined=check, cut=cuts, entrance_only=first,
                frozen_cut_32=frozen, frozen_reference=radial(ratio, *inputs(8), frozen=True),
                iteration_cap_one=rejected)


def report():
    files = ['lica_thermal/'+f for f in ('component_geometry.py', 'gyroid_cut.py',
             'gyroid_exchanger.py', 'water_200kPa.json', 'water_cht.py', 'water_bore.py',
             'water_annulus.py', 'water_annular_mu.py', 'water_crossflux.py', 'water_crossheat.py',
             'water_crossmu.py', 'water_crossmarch.py')]
    files.extend('tools/species_checks/'+p for p in ('water_duct.py', 'water_annulus.py',
                 'water_crossmu.py', 'water_crossmarch.py', 'test_water_crossmarch.py'))
    return dict(scope='Annular fixed-flow axial integration with conservative thermal handoff',
                source_sha256=source_hashes(files), length_m=DX, outer_m=OUTER,
                mass_kg_s=MASS, volume_m3_s=VOLUME, rho_kg_m3=WATER['rho_kg_m3'],
                cp_J_kgK=WATER['cp_J_kgK'], k_W_mK=WATER['k_W_mK'], inlet_K=TIN,
                wall_K=WALL, shift_cells=SHIFTS[1], cases=[evidence(r) for r in RATIOS])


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
