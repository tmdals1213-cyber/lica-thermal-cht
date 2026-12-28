"""Steady, opt-in, two-pressure counterflow model with specified conductance."""
import numpy as np
from scipy.optimize import root
from scipy.sparse import diags, csc_matrix
from scipy.sparse.linalg import spsolve

from .water_cht import WaterLaw
from .water_massline import _inverse, _loss


def _exchange(law, inlet, flow, cells, ua, limit):
    """Solve for cumulative transfer F along the hot direction, F(0)=0."""
    f = np.zeros(cells+1)
    k = ua/(2.*cells)
    for iteration in range(limit+1):
        hot = _inverse(law, -f/flow[0], inlet[0])
        cold = _inverse(law, (f[-1]-f)/flow[1], inlet[1])
        gap = hot-cold
        r = np.diff(f)-k*(gap[:-1]+gap[1:])
        if np.max(abs(r)) <= 1.e-13+1.e-11*abs(f[-1])/cells:
            if np.min(gap) < -1.e-9 or np.min(np.diff(f)) < -1.e-12:
                raise RuntimeError('Local temperature reversal, refine axial grid')
            return f, iteration
        if iteration == limit:
            raise RuntimeError(f'Heat exchange residual {np.max(abs(r)):.5g} W at limit')
        a = 1./(flow[0]*law.properties(hot)['cp_J_kgK'])
        b = 1./(flow[1]*law.properties(cold)['cp_J_kgK'])
        # d(gap_i) = (b_i-a_i) dF_i - b_i dF_N. Keep the cold inlet fixed.
        d = k*(a-b)
        jac = diags([1.+d[1:], -1.+d[1:-1]], [0, -1], format='csc')
        col = csc_matrix((k*(b[:-1]+b[1:]), (np.arange(cells),
                          np.full(cells, cells-1))), shape=(cells, cells))
        f[1:] -= spsolve(jac+col, r)


def _stream(projection, law, inlet, rate, energy, length, diameter, density, pseudo):
    """All arrays here are in the local flow direction, with zero outlet gauge."""
    n = len(energy)-1
    area = np.pi*diameter**2/4.
    dx = length/n
    g = rate/area
    drag, accel, ds, rho = _loss(law, inlet, energy/rate, g, dx, diameter, density)
    side = np.array([0., np.sqrt(area)])
    pred = g-pseudo*(drag+accel)/ds
    pred[0] = g
    faces = [pred[:, None, None], np.zeros((n, 2, 1)), np.zeros((n, 1, 2))]
    rho = rho[:, None, None]
    mass, p, info = projection.project(
        [np.linspace(0., length, n+1), side, side], faces, pseudo, rho, rho,
        fluid=np.ones_like(rho, bool), bc_kind=(0, 1, 0, 0, 0, 0), tolerance=1.e-12)
    mdot = area*mass[0][:, 0, 0]
    p = p[:, 0, 0]
    continuity = max(abs(np.diff(mdot)).max(), abs(mdot-rate).max())/rate
    if (not np.isfinite(mdot).all() or continuity > 1.e-10
            or any(np.any(m != 0.) for m in mass[1:])):
        raise RuntimeError('Projected mass imbalance or side leakage')

    # Reconstruct temperatures and re-evaluate all loads using corrected rates.
    h = energy/mdot
    temp = _inverse(law, h, inlet)
    power = mdot*law.enthalpy(temp, inlet)
    force, inertia, _, _ = _loss(law, inlet, h, mdot/area, dx, diameter, density)
    dp = np.r_[drag[0]+accel[0], -np.diff(np.r_[p, 0.])]
    expected = force+inertia
    momentum = np.max(abs(dp-expected))/np.max(abs(expected))
    if not np.isfinite(momentum) or momentum > 1.e-9:
        raise RuntimeError('Refreshed momentum mismatch')
    prop = law.properties(temp)
    rho_face = prop['rho_kg_m3']
    if density is not None:
        rho_face.fill(density)
    return dict(flow_kg_s=float(rate), mass_kg_s=mdot, temperature_K=temp,
                pressure_Pa=p, inlet_Pa=float(p[0]+dp[0]), energy_W=power,
                friction_Pa=float(force.sum()), acceleration_Pa=float(inertia.sum()),
                volume_m3_s=mdot/rho_face, Re=mdot*diameter/(area*prop['mu_Pa_s']),
                mass_residual=float(continuity), momentum_residual=float(momentum),
                projection=info)


def pressure_pair(projection, *, cells, length_m, diameter_m, inlet_K, pressure_drop_Pa,
                  UA_W_K, law=None, fixed_rho=None, pseudo_s=.001,
                  max_thermal=12, max_evaluations=60):
    """Two identical circular tubes, inputs ordered (hot, cold). Use SI units.

    Each side has a positive static pressure drop, specified inlet temperature
    and an independent mass projection. UA is uniform in length. Return the
    local solution reached from isothermal inlet friction, with no claims of
    uniqueness or stability. Only the cold stream's own arrays run opposite
    to the hot x direction. No spatial wall model or radial temperature field.
    """
    law = WaterLaw() if law is None else law
    inlet = np.asarray(inlet_K, dtype=float)
    dp = np.asarray(pressure_drop_Pa, dtype=float)
    if (inlet.shape != (2,) or dp.shape != (2,) or inlet[0] < inlet[1]
            or not np.isfinite(dp).all() or np.min(dp) <= 0.):
        raise ValueError('Supply (hot, cold) inlets and two positive pressure drops')
    positive = [length_m, diameter_m, pseudo_s]
    if fixed_rho is not None:
        positive.append(fixed_rho)
    if (not np.isfinite(positive+[UA_W_K]).all() or min(positive) <= 0.
            or UA_W_K < 0. or not all(isinstance(n, (int, np.integer)) and n > 0
                                      for n in (cells, max_thermal, max_evaluations))
            or cells < 2):
        raise ValueError('Invalid geometry, grid, conductance, density or iteration limit')
    prop = law.properties(inlet)
    rho = prop['rho_kg_m3'] if fixed_rho is None else fixed_rho
    start = dp*np.pi*diameter_m**4*rho/(128.*length_m*prop['mu_Pa_s'])
    trials = []

    def evaluate(log_ratio):
        if len(trials) >= max_evaluations:
            raise RuntimeError('Pressure pair evaluation limit')
        flow = start*np.exp(log_ratio)
        if not np.isfinite(flow).all() or np.min(flow) <= 0.:
            raise RuntimeError('Invalid pressure trial')
        f, steps = _exchange(law, inlet, flow, cells, UA_W_K, max_thermal)
        # The hot energy decreases along x. Cold energy increases along -x.
        sides = [_stream(projection, law, tin, m, e, length_m, diameter_m, fixed_rho,
                         pseudo_s) for tin, m, e in zip(inlet, flow, (-f, f[-1]-f[::-1]))]
        delta = np.array([s['inlet_Pa'] for s in sides])-dp
        trials.append([*flow, f[-1], *delta])
        return delta/dp, sides, f, steps

    initial = np.zeros(2)
    residual, (hot, cold), f, steps = evaluate(initial)
    if np.max(abs(residual)) > 1.e-12:
        result = root(lambda y: evaluate(y)[0], initial, tol=1.e-10)
        if not result.success:
            raise RuntimeError('Pressure pair iteration did not converge')
        residual, (hot, cold), f, steps = evaluate(result.x)
    err = float(np.max(abs(residual)))
    if not np.isfinite(err) or err > 1.e-10:
        raise RuntimeError(f'Unresolved pressure pair, relative residual {err:.6g}')
    gap = hot['temperature_K']-cold['temperature_K'][::-1]
    q = UA_W_K/(2.*cells)*(gap[:-1]+gap[1:])
    loss, gain = -np.diff(hot['energy_W']), np.diff(cold['energy_W'])[::-1]
    mismatch = float(max(abs(loss-gain).max(), abs(loss-q).max(), abs(gain-q).max()))
    total = float(max(abs(hot['energy_W'][-1]+f[-1]), abs(cold['energy_W'][-1]-f[-1]),
                      abs(q.sum()-f[-1])))
    if (not np.isfinite([mismatch, total]).all() or gap.min() < -1.e-9
            or mismatch > 1.e-12+1.e-10*abs(f[-1])/cells
            or total > 1.e-12+1.e-10*abs(f[-1])):
        raise RuntimeError('Corrected heat exchange balance failed')
    return dict(hot=hot, cold=cold, heat_W=float(f[-1]), duty_cells_W=q, gap_K=gap,
                max_cell_W=mismatch, total_error_W=total, pressure_residual=err,
                thermal_steps=steps, trials=np.asarray(trials))
