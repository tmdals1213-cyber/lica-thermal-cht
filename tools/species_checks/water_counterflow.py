"""Independent temperature BVP and pressure-driven counterflow evidence."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.integrate import solve_bvp

from lica_thermal.transient_mass import TransientMassProjection
from lica_thermal.water_cht import WaterLaw
from lica_thermal.water_counterflow import pressure_pair
from .water_duct import source_hashes

L, D = .1, .0005
INLET = np.array([353.15, 293.15])
DP = np.array([135., 155.])
GRIDS = (8, 16, 32, 64, 128)
CASES = {'low': (.035, None), 'mid': (.12, None), 'high': (.20, None),
         'mid_fixed': (.12, 995.7), 'high_fixed': (.20, 995.7)}


def inputs(case):
    ua, rho = CASES[case]
    return dict(length_m=L, diameter_m=D, inlet_K=INLET, pressure_drop_Pa=DP,
                UA_W_K=ua, fixed_rho=rho)


def reference(case, tol=2.e-9, prescribed=None, freeze_mu=False):
    """Collocate T and integrated drag in hot coordinates with two unknown rates.

    For prescribed rates the two pressure differences are outputs. No native
    projection, cp primitive, axial enthalpy inversion or FV friction stencil.
    """
    ua, fixed = CASES[case]
    law = WaterLaw()
    area = np.pi*D**2/4.
    prop_in = law.properties(INLET)
    mu_in = prop_in['mu_Pa_s']
    # Unknowns in mg/s. Drag states are scaled by their target pressures.
    def ode(x, y, m):
        prop = law.properties(y[:2])
        rho = prop['rho_kg_m3'] if fixed is None else fixed
        mu = mu_in[:, None] if freeze_mu else prop['mu_Pa_s']
        rates = m[:, None]*1.e-6
        dtemp = -ua*(y[0]-y[1])/(rates*prop['cp_J_kgK'])
        drag = 128.*L/(np.pi*D**4)*rates*mu/rho
        return np.vstack([dtemp, np.broadcast_to(drag/DP[:, None], dtemp.shape)])

    def acceleration(outlet, m):
        if fixed is not None:
            return np.zeros(2)
        vin = 1./law.properties(INLET)['rho_kg_m3']
        vout = 1./law.properties(outlet)['rho_kg_m3']
        return (4./3.)*(m*1.e-6/area)**2*(vout-vin)

    def bc(left, right, m):
        if prescribed is None:
            accel = acceleration([right[0], left[1]], m)
            diff = right[2:]+accel/DP-1.
        else:
            diff = m-np.asarray(prescribed)*1.e6
        return np.r_[left[0]-INLET[0], right[1]-INLET[1], left[2:], diff]

    x = np.linspace(0., 1., 33)
    base = np.array([4., 4.])
    if freeze_mu:
        # Start near the uncoupled rates to keep the first Newton trial in range.
        rho_in = prop_in['rho_kg_m3'] if fixed is None else fixed
        base = 1.e6*DP*np.pi*D**4*rho_in/(128.*L*mu_in)
    guess = np.vstack([INLET[0]-48.*x, INLET[1]+48.*(1.-x), x, x])
    bvp = solve_bvp(ode, bc, x, guess, p=base, tol=tol, max_nodes=5000)
    if not bvp.success or not np.isfinite(bvp.y).all() or np.min(bvp.p) <= 0.:
        raise RuntimeError('Independent collocation failed: '+bvp.message)
    outlet = np.array([bvp.y[0, -1], bvp.y[1, 0]])
    pressure = bvp.y[2:, -1]*DP+acceleration(outlet, bvp.p)
    # Integrate the piecewise cubic temperature difference exactly per interval.
    primitive = bvp.sol.antiderivative()
    integral = primitive(1.)-primitive(0.)
    heat = ua*(integral[0]-integral[1])
    gap = bvp.y[0]-bvp.y[1]
    if gap.min() < 0. or heat <= 0.:
        raise RuntimeError('Invalid reference temperature difference')
    return dict(flow_kg_s=(bvp.p*1.e-6).tolist(), outlet_K=outlet.tolist(),
                heat_W=float(heat), min_gap_K=float(gap.min()), pressure_Pa=pressure.tolist(),
                nodes=int(bvp.x.size), max_rms_residual=float(bvp.rms_residuals.max()))


def analytic(op, equal=False, cells=128):
    """Constant-property Poiseuille and counterflow effectiveness, both limits."""
    cp, mu, rho, ua = 4200., .0007, 1000., .026
    law = WaterLaw([[t, rho, mu, .6, cp] for t in (278., 375.)])
    dp = np.array([140., 140. if equal else 220.])
    flow = np.pi*D**4*dp*rho/(128.*mu*L)
    ntu = ua/(cp*flow.min())
    ratio = flow.min()/flow.max()
    z = np.exp(-ntu*(1.-ratio))
    eps = ntu/(1.+ntu) if equal else (1.-z)/(1.-ratio*z)
    exact = eps*cp*flow.min()*(INLET[0]-INLET[1])
    r = pressure_pair(op, cells=cells, length_m=L, diameter_m=D, law=law, inlet_K=INLET,
                      pressure_drop_Pa=dp, UA_W_K=ua)
    return dict(cells=cells, cp_J_kgK=cp, mu_Pa_s=mu, rho_kg_m3=rho, UA_W_K=ua,
                pressure_Pa=dp.tolist(), exact_flow_kg_s=flow.tolist(),
                flow_kg_s=[r[s]['flow_kg_s'] for s in ('hot', 'cold')],
                exact_heat_W=float(exact), heat_W=r['heat_W'],
                heat_error_rel=float(r['heat_W']/exact-1.))


def grid(op, case, n, ref, *, pressure=None):
    args = inputs(case)
    if pressure is not None:
        args['pressure_drop_Pa'] = pressure
    r = pressure_pair(op, cells=n, **args)
    sides = r['hot'], r['cold']
    flow = np.array([s['flow_kg_s'] for s in sides])
    out = np.array([s['temperature_K'][-1] for s in sides])
    return dict(cells=n, heat_W=r['heat_W'], heat_error_rel=r['heat_W']/ref['heat_W']-1.,
                flow_kg_s=flow.tolist(), flow_error_rel=(flow/ref['flow_kg_s']-1.).tolist(),
                outlet_K=out.tolist(), outlet_error_K=(out-ref['outlet_K']).tolist(),
                min_gap_K=float(r['gap_K'].min()), max_Re=[float(max(s['Re'])) for s in sides],
                ports_m3_s=[s['volume_m3_s'][[0, -1]].tolist() for s in sides],
                pressure_error_rel=r['pressure_residual'], evaluations=len(r['trials']),
                thermal_steps=r['thermal_steps'], max_cell_W=r['max_cell_W'],
                total_error_W=r['total_error_W'],
                mass_error_rel=max(s['mass_residual'] for s in sides),
                momentum_error_rel=max(s['momentum_residual'] for s in sides))


def report():
    op = TransientMassProjection('build/transient_mass_001')
    cases = {}
    for case, (ua, rho) in CASES.items():
        ref = reference(case)
        coarser = reference(case, tol=2.e-8)
        cases[case] = dict(UA_W_K=ua, fixed_rho=rho, reference=ref,
                           reference_heat_change_rel=coarser['heat_W']/ref['heat_W']-1.,
                           reference_flow_change_rel=(np.array(coarser['flow_kg_s']) /
                                                      ref['flow_kg_s']-1.).tolist(),
                           grids=[grid(op, case, n, ref) for n in GRIDS])
    failed = {}
    for label, options in [('coarse', dict(cells=4)), ('table', dict(cells=2)),
                           ('one_heat_update', dict(max_thermal=1)),
                           ('one_pressure_trial', dict(max_evaluations=1))]:
        try:
            pressure_pair(op, **{**inputs('high'), 'cells': 32, **options})
        except (RuntimeError, ValueError) as e:
            failed[label] = str(e)
        else:
            raise AssertionError(label)
    src = ['lica_thermal/'+f for f in ('water_counterflow.py', 'water_massline.py',
           'transient_mass.py', 'water_cht.py', 'water_200kPa.json')]
    src += ['src/thermal_core.f90', 'src/pressure_projection.f90', 'src/transient_mass_bridge.f90',
            'tools/build_transient_mass.py', 'tools/species_checks/water_duct.py',
            'tools/species_checks/water_counterflow.py',
            'tools/species_checks/test_water_counterflow.py']
    same = reference('high', prescribed=cases['mid']['reference']['flow_kg_s'])
    return dict(scope='Steady pressure-driven bulk counterflow. Supplied UA, no wall solution.',
                order=['hot', 'cold'], diameter_m=D, length_m=L, inlet_K=INLET.tolist(),
                pressure_drop_Pa=DP.tolist(), property_pressure_Pa=WaterLaw().pressure_Pa,
                pseudo_s=.001, cases=cases, constant=[analytic(op, eq) for eq in (False, True)],
                high_at_mid_rates=dict(reference=same, replay_at_inferred_pressures=grid(
                    op, 'high', 128, same, pressure=same['pressure_Pa'])),
                inlet_viscosity={k: reference(k, freeze_mu=True) for k in CASES if k != 'low'},
                rejected=failed, source_sha256=source_hashes(src))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    path = parser.parse_args().out
    data = report()
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open('x', encoding='utf8', newline='\n') as f:
        json.dump(data, f, allow_nan=False, indent=2)
        f.write('\n')
