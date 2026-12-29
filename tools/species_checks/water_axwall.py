"""Independent circular finite volumes and axial refinement for water_axwall."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.linalg import eigh_tridiagonal

from lica_thermal.gyroid_exchanger import WATER
from lica_thermal.water_axwall import AxialWall
from lica_thermal.water_cht import WaterLaw
from .water_cylwall import R, RATES, GRIDS, SHIFTS
from .water_duct import source_hashes

LENGTH = .04
INLET = (353.15, 293.15)
STEPS = (24, 48, 96, 192)
SOLID = 5.
FREEZE = 323.15


def make(n=GRIDS[0], shift=SHIFTS[1], solid=SOLID):
    return AxialWall(radii_m=R, spacing_m=2.*R[-1]/n, solid_k_W_mK=solid, shift_cells=shift)


def solve(s, steps, *, target=None, freeze=None, inlet=INLET, limit=30):
    return s.solve(length_m=LENGTH, steps=steps, inlet_K=inlet,
                   mass_kg_s=RATES if target is None else None,
                   drop_Pa=target, freeze_K=freeze, max_iterations=limit)


def _annulus(a, b, count):
    """Circular Poiseuille velocity integrated over equal radial widths."""
    edge = np.linspace(a, b, count+1)
    r = .5*(edge[1:]+edge[:-1])
    width = (b-a)/count
    x, w = np.polynomial.legendre.leggauss(6)
    pos = r[:, None]+.5*width*x
    u = ((b*b-pos**2)-(b*b-a*a)*np.log(b/pos)/np.log(b/a))/4.
    integral = np.pi*width*((pos*u) @ w)
    exact = np.pi/8.*(b**4-a**4-(b*b-a*a)**2/np.log(b/a))
    if abs(integral.sum()/exact-1.) > 1.e-12:
        raise ArithmeticError('Annular integration error')
    return r, integral/exact, 1./(WATER['rho_kg_m3']*exact)


def reference(*, count=160, order=128, steps=None, solid=SOLID, inlet=INLET,
              freeze=None, target=None):
    """Continuous axial eigenmodes or the same backward Euler march as the cuts.

    Use the exact cylindrical resistance of the solid. target is available
    only with frozen viscosity, when the flow rates are known analytically.
    """
    a, b, c, d = R
    r1, w1, g1 = _annulus(a, b, count)
    r2, w2, g2 = _annulus(c, d, count)
    law = WaterLaw()
    drive = LENGTH*np.array([g1, g2])
    mu = None if freeze is None else float(law.properties(freeze)['mu_Pa_s'])
    if target is not None and mu is None:
        raise ValueError('Use the radial forward solution to set the pressure targets')
    rates = np.asarray(RATES) if target is None else np.asarray(target)/(drive*mu)
    kw = WATER['k_W_mK']
    # Fluid half-rings and the sleeve are three series resistances.
    gap = np.log(b/r1[-1])/kw + np.log(c/b)/solid + np.log(r2[0]/c)/kw
    conductance = 2.*np.pi/np.r_[np.diff(np.log(r1))/kw, gap, np.diff(np.log(r2))/kw]
    cap = np.r_[rates[0]*w1, rates[1]*w2]*WATER['cp_J_kgK']
    diag = (np.r_[conductance, 0.]+np.r_[0., conductance])/cap
    off = -conductance/np.sqrt(cap[1:]*cap[:-1])
    eig, v = eigh_tridiagonal(diag, off, lapack_driver='stev')
    if abs(eig[0])*LENGTH > 1.e-7 or eig[1] <= 0.:
        raise ArithmeticError('Missing insulated uniform mode')
    eig[0] = 0.
    # Project the unit inner inlet and integrate both mixed temperatures.
    amplitude = np.sqrt(cap[:count]) @ v[:count]
    projection = np.array([amplitude, np.sqrt(cap[count:]) @ v[count:]])
    weight = (projection*amplitude)/(rates[:, None]*WATER['cp_J_kgK'])
    if steps is None:
        x, w = np.polynomial.legendre.leggauss(order)
        z = .5*(x+1.)
        # More points near the entrance for the viscosity integral.
        factors = np.exp(-LENGTH*np.outer(np.r_[z**3, 1.], eig))
        weights = np.r_[1.5*w*z*z, 0.]
    else:
        factors = (1.+LENGTH*eig/steps)**(-np.arange(steps+1, dtype=float)[:, None])
        weights = np.ones(steps+1)/steps
        weights[[0, -1]] *= .5
    bulk = inlet[1]+(inlet[0]-inlet[1])*(factors @ weight.T)
    if steps is not None:
        bulk[0] = inlet
    loss = drive*rates*(weights @ law.properties(bulk)['mu_Pa_s'] if mu is None else mu)
    power = (np.asarray(inlet)-bulk[-1])*rates*WATER['cp_J_kgK']
    if abs(power.sum()) > 1.e-7:
        raise ArithmeticError('Radial energy inconsistency')
    return dict(outlet_K=bulk[-1].tolist(), heat_W=float(power[0]),
                drop_Pa=loss.tolist(), mass_kg_s=rates.tolist())


def difference(data, ref):
    return {key: (np.asarray(data[key])-v).tolist() if key == 'outlet_K'
            else (np.asarray(data[key])/v-1.).tolist() for key, v in ref.items()}


def summary(result, ref):
    data = dict(outlet_K=result['bulk_K'][-1].tolist(), heat_W=result['heat_W'],
                drop_Pa=result['drop_Pa'].tolist(), mass_kg_s=result['mass_kg_s'].tolist())
    history = result['history']
    return dict(values=data, relative_errors_except_K=difference(data, ref),
                defects=result['defects'], iterations=len(history),
                worst_balance_defect=max(x['max_balance_defect'] for x in history),
                pressure_residual=history[-1]['relative_pressure_error'],
                nodal_excursion_K=result['nodal_excursion_K'])


def report():
    base = reference()
    target = base['drop_Pa']
    frozen = reference(freeze=FREEZE, target=target)
    checks = dict(radial_half=difference(reference(count=80), base),
                  axial_quadrature_half=difference(reference(order=64), base))
    matched = {n: reference(steps=n) for n in STEPS}
    fixed, pressure, stress = [], [], []
    for n in GRIDS:
        for shift in SHIFTS:
            s = make(n, shift)
            grid = dict(diameter_cells=n, shift_cells=shift)
            for steps in (STEPS if shift == SHIFTS[1] else STEPS[-2:]):
                row = dict(grid, steps=steps)
                fixed.append(row)
                try:
                    row.update(summary(solve(s, steps), base))
                    row['errors_vs_matched_steps'] = difference(row['values'], matched[steps])
                except (RuntimeError, ValueError) as err:
                    row['rejected'] = str(err)
            if shift == SHIFTS[1]:
                for freeze, ref in ((None, base), (FREEZE, frozen)):
                    steps = STEPS[-2] if n == GRIDS[0] else STEPS[-1]
                    row = dict(grid, steps=steps, freeze_K=freeze)
                    pressure.append(row)
                    try:
                        run = solve(s, steps, target=target, freeze=freeze)
                        row.update(summary(run, ref))
                    except (RuntimeError, ValueError) as err:
                        row['rejected'] = str(err)
    for n, limit in ((12., 30), (20., 30), (28.000001, 30), (GRIDS[0], 1)):
        row = dict(diameter_cells=n, shift_cells=SHIFTS[0], iteration_limit=limit, steps=48)
        stress.append(row)
        try:
            row.update(summary(solve(make(n, SHIFTS[0]), 48, target=target, limit=limit), base))
        except (RuntimeError, ValueError) as err:
            row['rejected'] = str(err)
    row = dict(diameter_cells=GRIDS[0], shift_cells=SHIFTS[1], steps=600)
    stress.append(row)
    try:
        row.update(summary(solve(make(), 600), base))
    except (RuntimeError, ValueError) as err:
        row['rejected'] = str(err)
    files = ['lica_thermal/'+p for p in ('component_geometry.py', 'gyroid_cut.py',
             'gyroid_exchanger.py', 'water_200kPa.json', 'water_cht.py', 'water_bore.py',
             'water_annulus.py', 'water_annular_mu.py', 'water_cylwall.py', 'water_axwall.py')]
    files.extend('tools/species_checks/'+p for p in ('water_duct.py', 'water_annulus.py',
                 'water_cylwall.py', 'water_axwall.py', 'test_water_axwall.py'))
    return dict(scope='Steady co-current, bulk viscosity, insulated external boundaries',
                inlet_K=INLET, length_m=LENGTH, radii_m=R.tolist(), solid_k_W_mK=SOLID,
                rho_kg_m3=WATER['rho_kg_m3'], cp_J_kgK=WATER['cp_J_kgK'],
                water_k_W_mK=WATER['k_W_mK'], reference=base,
                reference_frozen_same_drops=frozen, reference_checks=checks,
                matched_steps=matched, fixed_mass=fixed, fixed_pressure=pressure,
                stress_probes=stress, source_sha256=source_hashes(files))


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
