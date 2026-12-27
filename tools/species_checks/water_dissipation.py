"""Independent radial shooting checks for pressure work and viscous heating."""
import argparse
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import root

from lica_thermal.gyroid_exchanger import STEEL, WATER
from lica_thermal.water_cht import WaterLaw
from lica_thermal.water_dissipation import DissipativeBore
from .water_bore import Bores, SHIFTS
from .water_duct import source_hashes
from .water_radial import COUNTS

TW = 303.15
RHO = WATER['rho_kg_m3']
K = WATER['k_W_mK']
KS = STEEL['k_W_mK']
MW = float(WaterLaw().properties(TW)['mu_Pa_s'])
# Radius, prescribed mass rate, extra heating expressed as centre rise at rest.
CASES = {'tube': (.001, 4.e-5, 0.),
         'heated': (.001, 4.e-5, 25.),
         'micro': (5.e-6, RHO*np.pi*(5.e-6)**2*30., 0.)}


def constant():
    return WaterLaw([[t, RHO, MW, K, WATER['cp_J_kgK']] for t in (278.15, 373.15)])


@lru_cache(None)
def radial(case, fixed=False, step=.05):
    """Shoot for wall temperature and area-mean speed using x = (r/R)^2."""
    R, mass, D = CASES[case]
    law = constant() if fixed else WaterLaw()
    U = mass/(RHO*np.pi*R**2)
    C = MW*U**2/K
    scale = D+C

    def shoot(unknown, profile=False):
        centre, g = unknown

        def rhs(x, state):
            theta, moment, _ = state
            T = TW+theta*scale
            ratio = MW/float(law.properties(T)['mu_Pa_s'])
            viscous = 4.*C*g*g*moment/x if x > 0. else 0.
            return [-(D+viscous)/scale, x*ratio, -2.*g*ratio]

        sol = solve_ivp(rhs, (0., 1.), [centre, 0., 0.], method='DOP853',
                        atol=1.e-13, rtol=1.e-12, dense_output=profile, max_step=step)
        if not sol.success:
            raise RuntimeError('Radial integration failed')
        if profile:
            return sol.sol
        return np.array([sol.y[0, -1], 2.*g*sol.y[1, -1]-1.])

    result = root(shoot, [1., 1.], tol=1.e-11)
    if not result.success or abs(shoot(result.x)).max() > 1.e-10 or np.any(result.x <= 0.):
        raise RuntimeError('Radial reference shooting failed')
    centre, g = result.x
    solution = shoot(result.x, profile=True)
    G = 8.*MW*U*g/R**2
    excess = D+2.*C*g
    q = 2.*K*excess/R
    power = G*mass/RHO
    prescribed = 4.*K*np.pi*D
    if abs(2.*np.pi*R*q/(power+prescribed)-1.) > 1.e-12:
        raise RuntimeError('Reference thermal balance failed')
    nodes, weights = np.polynomial.legendre.leggauss(128)
    theta, _, v = solution((nodes+1.)/2.)
    velocity = v-solution(1.)[2]
    if abs(weights @ velocity/2.-1.) > 1.e-9:
        raise RuntimeError('Reference mean velocity mismatch')
    bulk = TW+scale*np.average(theta, weights=weights*velocity)
    bulk_mu = float(law.properties(bulk)['mu_Pa_s'])
    return dict(bulk_K=float(bulk), bulk_mu_pressure_bias=float(bulk_mu/(MW*g)-1.),
                effective_mu_Pa_s=float(MW*g), radius_m=R, mean_m_s=float(U), mass_kg_s=float(mass), Re_wall=float(2.*R*RHO*U/MW),
                uniform_W_m3=4.*K*D/R**2, rise_K=float(centre*scale), q_W_m2=float(q),
                gradient_Pa_m=float(G), work_W_m=float(power), added_W_m=float(prescribed),
                ratio_to_isothermal_pressure=float(g), wall_K=TW), solution


def fixture(case, n, shift, fixed=False):
    ref, _ = radial(case, fixed)
    R = ref['radius_m']
    g = Bores(n, shift, radius=R)
    solver = DissipativeBore(g, ref['mass_kg_s'], law=constant() if fixed else WaterLaw())
    radius2 = np.sum(((solver.energy.exterior_yz-g.origin)/R)**2, axis=1)
    outer = TW-ref['q_W_m2']*R/(2.*KS)*np.log(radius2)
    return solver, outer


def compare(case, n, shift, fixed=False):
    ref, sol = radial(case, fixed)
    op, outer = fixture(case, n, shift, fixed)
    T, wall, q, flow, visc, history = op.solve(outer, heating_W_m3=ref['uniform_W_m3'], start_K=TW)
    u, _, _, m = flow
    b = op.flow
    g, area = b.g, op.energy.area
    R, _, D = CASES[case]
    U = ref['mean_m_s']
    x = np.sum(((b.points[b.free]-g.origin)/R)**2, axis=1)
    u_ref = U*(sol(x)[2]-sol(1.)[2])
    vol = g.volume[1, 0][op.wet]
    x = np.sum(((g.phase_centroids[1, 0][op.wet, 1:]-g.origin)/R)**2, axis=1)
    theta = sol(x)[0]*(D+MW*U**2/K)
    dT = T[1, 0][op.wet]-TW
    mu = (constant() if fixed else WaterLaw()).properties(TW+theta)['mu_Pa_s']
    exact = ref['gradient_Pa_m']**2*R**2*x/(4.*mu)
    density = visc[op.wet]/vol
    last = history[-1]
    bulk_K = float(np.average(T[1, 0][op.wet], weights=flow[1][0][0][op.wet]))
    bulk_mu = float(op.law.properties(bulk_K)['mu_Pa_s'])
    ratio = last['gradient_Pa_m']/history[0]['gradient_Pa_m']
    errors = dict(gradient=float(m['gradient_Pa_m']/ref['gradient_Pa_m']-1.),
                  speed_max_over_bulk=float(abs(u[b.free]-u_ref).max()/U),
                  water_rms_over_rise=float(np.sqrt(np.average((dT-theta)**2, weights=vol))/ref['rise_K']),
                  wall_rms_over_rise=float(np.sqrt(np.average((wall-TW)**2, weights=area))/ref['rise_K']),
                  flux_rms=float(np.sqrt(np.average((q/ref['q_W_m2']-1.)**2, weights=area))),
                  heating_L1=float(abs(density-exact) @ vol/(exact @ vol)),
                  viscous=float(last['viscous_W']/(g.h*ref['work_W_m'])-1.))
    if (q <= 0.).any():
        raise RuntimeError('Unexpected local heat reversal in circular benchmark')
    return dict(diameter_cells=n, shift_cells=list(shift), h_m=g.h, iterations=len(history),
                first_gradient_Pa_m=history[0]['gradient_Pa_m'],
                ratio_to_frozen_pressure=ratio, bulk_K=bulk_K, bulk_mu_pressure_bias=bulk_mu/(MW*ratio)-1.,
                peak_cell_rise_K=float(dT.max()), relative_errors=errors,
                worst_work_defect=max(d['work_defect'] for d in history),
                worst_mass_defect=max(d['mass_defect'] for d in history),
                worst_heat_defect=max(d['heat_defect'] for d in history), final=last)


def rejected():
    op, outer = fixture('micro', COUNTS[0], SHIFTS[1])
    try:
        op.solve(outer, start_K=TW, maxiter=1)
    except RuntimeError as exc:
        if 'Thermoviscous iteration limit' in str(exc):
            return str(exc)
        raise
    raise AssertionError('A single pass was accepted at the initial wall viscosity')


def report():
    sources = ['lica_thermal/'+f for f in
               ('water_200kPa.json', 'water_cht.py', 'gyroid_cut_cht.py', 'gyroid_exchanger.py',
                'component_geometry.py', 'gyroid_cut.py', 'thermal_linear.py', 'water_bore.py',
                'water_radial.py', 'water_dissipation.py')]
    sources.extend(['tools/species_checks/'+f for f in
                    ('water_duct.py', 'water_bore.py', 'water_radial.py',
                     'water_dissipation.py', 'test_water_dissipation.py')])
    return dict(scope='Single-layer steady developed flow. No axial temperature change.',
                density_kg_m3=RHO, k_W_mK=K, solid_k_W_mK=KS, wall_mu_Pa_s=MW,
                pressure_for_table_Pa=WaterLaw().pressure_Pa,
                references={key: radial(key)[0] for key in CASES},
                fixed_micro_reference=radial('micro', True)[0],
                fixed_micro=[compare('micro', n, SHIFTS[1], True) for n in COUNTS],
                variable={key: [compare(key, n, shift) for n in COUNTS for shift in SHIFTS]
                          for key in CASES},
                near_vertex=compare('micro', 8.000001, SHIFTS[0]),
                rejected_single_pass=rejected(), source_sha256=source_hashes(sources))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    results = report()
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open('x', encoding='utf8', newline='\n') as fp:
        json.dump(results, fp, indent=2, allow_nan=False)
        fp.write('\n')
