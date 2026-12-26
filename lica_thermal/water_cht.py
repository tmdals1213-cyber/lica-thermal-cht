"""Single-phase water energy transport on a prescribed, conservative mass flux."""
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq
from scipy.sparse.linalg import spsolve

from .gyroid_exchanger import STEEL, WATER
from .thermal_linear import isolated_null_equations, solve_iterative


class WaterLaw:
    """K, kg/m3, Pa s, W/(m K), J/(kg K). No extrapolation or phase change."""

    def __init__(self, table=None):
        self.pressure_Pa = None
        if table is None:
            source = json.loads(Path(__file__).with_name('water_200kPa.json').read_bytes())
            self.pressure_Pa = source['pressure_Pa']
            table = np.asarray(source['HEOS'])[:, :5]
        x = np.array(table, dtype=float, copy=True)
        if (x.ndim != 2 or x.shape[1] != 5 or len(x) < 2 or not np.isfinite(x).all()
                or np.any(x <= 0.) or np.any(np.diff(x[:, 0]) <= 0.)):
            raise ValueError('Expected increasing T and positive finite water data')
        self.bounds = (x[0, 0], x[-1, 0])
        self._rho, self._mu, self._k, self._cp = [
            PchipInterpolator(x[:, 0], col, extrapolate=False) for col in x[:, 1:].T]
        self._h = self._cp.antiderivative()

    def check(self, T):
        x = np.asarray(T, dtype=float)
        if not np.isfinite(x).all() or np.any((x < self.bounds[0]) | (x > self.bounds[1])):
            raise ValueError('Temperature outside liquid table')
        return x

    def properties(self, T):
        x = self.check(T)
        return dict(rho_kg_m3=self._rho(x), mu_Pa_s=self._mu(x),
                    k_W_mK=self._k(x), cp_J_kgK=self._cp(x))

    def enthalpy(self, T, ref):
        """Specific enthalpy relative to ref, J/kg. Integrate the same cp spline."""
        x = self.check(T)
        ref = self.check(ref)
        if ref.ndim:
            raise ValueError('Expected one enthalpy reference temperature')
        delta = x-ref
        return np.where(abs(delta) < 1.e-5, delta*self._cp(ref+.5*delta),
                        self._h(x)-self._h(ref))

    def secant(self, T, ref):
        x = self.check(T)
        return np.divide(self.enthalpy(x, ref), x-ref, out=np.array(self._cp(x)), where=x != ref)


def _flow_check(g, jets):
    """Inputs are the original volume fluxes at the legacy reference density."""
    defects = []
    for phase, flow in enumerate(jets, 1):
        if len(flow) != 3:
            raise ValueError('Expected three staggered fluxes')
        div = np.zeros(g.shape)
        for axis, raw in enumerate(flow):
            f = np.asarray(raw)
            if f.shape != g.faces[axis].shape[1:] or not np.isfinite(f).all():
                raise ValueError('Bad volume flux shape or value')
            field = f[::-1] if phase == 2 else f
            if np.any((g.faces[axis][phase] <= 0.) & (field != 0.)):
                raise ValueError('Flux across a closed face')
            if axis and (np.any(f.take(0, axis=axis)) or np.any(f.take(-1, axis=axis))):
                raise ValueError('Flux across a side wall')
            div += np.diff(f, axis=axis)
        net = flow[0][0].sum()
        if net <= 0.:
            raise ValueError('Expected positive net flow in each local frame')
        defect = max(abs(flow[0][-1].sum()-net), abs(div).max())/net
        if defect > 1.e-8:
            raise ValueError('Nonconservative prescribed mass flux')
        defects.append(float(defect))
    return defects


def _report(g, assembly, T, law, hot, cold, reference):
    streams = {}
    for phase, name, Tin in ((1, 'hot', hot), (2, 'cold', cold)):
        mass_in = mass_out = power_out = port_mass = backflow = 0.
        for p, side, index, q, _ in assembly['boundary']:
            if phase != p:
                continue
            if side == phase-1:
                port_mass = -q.sum()
            else:
                backflow -= q[q < 0.].sum()
            positive = q > 0.
            mass_in -= q[q < 0.].sum()
            mass_out += q[positive].sum()
            power_out += q[positive] @ law.enthalpy(T[index[positive]], reference)
        if (min(mass_in, mass_out, port_mass) <= 0.
                or abs(mass_in-mass_out) > 1.e-8*mass_in):
            raise RuntimeError('Water mass imbalance')
        gain = power_out-mass_in*law.enthalpy(Tin, reference)
        target = power_out/mass_out
        Tout = brentq(lambda x: law.enthalpy(x, reference)-target, *law.bounds)
        streams[name] = dict(inlet_kg_s=float(mass_in), outlet_kg_s=float(mass_out),
                             prescribed_port_net_kg_s=float(port_mass),
                             total_boundary_reverse_inflow_kg_s=float(backflow),
                             inlet_K=float(Tin), outlet_K=float(Tout), heat_gained_W=float(gain))
    qh = -streams['hot']['heat_gained_W']
    qc = streams['cold']['heat_gained_W']
    if min(qh, qc) <= 0. or not np.isfinite([qh, qc]).all():
        raise RuntimeError('Invalid water duty')
    flux = assembly['interface_G']*(T[assembly['interface_j']]-T[assembly['interface_i']])
    transfer = {name: float(flux[g.patches['phase'] == i].sum())
                for i, name in ((1, 'hot'), (2, 'cold'))}
    balance = abs(qh-qc)/max(qh, qc)
    interface = max(abs(transfer[k]+streams[k]['heat_gained_W']) for k in streams)/max(qh, qc)
    if not np.isfinite(interface) or max(balance, interface) > 1.e-7:
        raise RuntimeError('Water global or interface heat imbalance')
    limit = min(v['inlet_kg_s'] for v in streams.values())*law.enthalpy(hot, cold)
    return dict(streams=streams, heat_transfer_W=.5*(qh+qc), effectiveness=float(.5*(qh+qc)/limit),
                relative_heat_balance=balance, relative_interface_balance=interface,
                interface_fluid_to_solid_W=transfer)


def solve(g, hot_flux, cold_local_flux, hot_K, cold_K, *, law, solver='direct',
          ordering=None, callback=None, solid_k_W_mK=None, fouling_m2K_W=None, maxiter=30,
          start_at_inlets=False):
    """Picard iteration for enthalpy and face conductivity on frozen mass flows.

    Flows are m3/s referenced to WATER['rho_kg_m3'], in each stream's local
    inlet-to-outlet frame. Temperature-dependent density and viscosity are
    evaluated for diagnostics only. All boundary backflow uses that inlet's T.
    Starting each fluid at its own inlet matches the first advective enthalpy
    secant to the imposed inlet. This can avoid a first-step overshoot.
    """
    from .gyroid_cut_cht import solve as assemble
    if (not isinstance(law, WaterLaw) or hot_K <= cold_K or type(maxiter) is not int
            or maxiter < 1 or solver not in ('direct', 'ilu_lgmres')):
        raise ValueError('Expected liquid law, ordered inlets and a positive iteration limit')
    law.check([hot_K, cold_K])
    defects = _flow_check(g, (hot_flux, cold_local_flux))
    reference = .5*(hot_K+cold_K)
    inlet = {1: law.enthalpy(hot_K, reference), 2: law.enthalpy(cold_K, reference)}
    count = int(np.prod(g.shape))
    fluid = np.flatnonzero(g.volume.ravel()[count:] > 0.)+count
    solid_k = STEEL['k_W_mK'] if solid_k_W_mK is None else float(solid_k_W_mK)
    T = np.full(3*count, reference, dtype=float)
    if type(start_at_inlets) is not bool:
        raise ValueError('Expected a boolean water initialization switch')
    if start_at_inlets:
        T[count:2*count] = hot_K
        T[2*count:] = cold_K
    history = []
    linear = {}
    for iteration in range(maxiter+1):
        k = np.full(T.shape, solid_k)
        cp = np.zeros_like(T)
        k[fluid] = law._k(law.check(T[fluid]))
        cp[fluid] = law.secant(T[fluid], reference)
        _, system = assemble(g, hot_flux, cold_local_flux, hot_K, cold_K, ordering=ordering,
                             solid_k_W_mK=solid_k, fouling_m2K_W=fouling_m2K_W, assembly_only=True,
                             _coefficients=(k, cp, inlet))
        matrix, rhs, ids = (system[key] for key in ('matrix', 'rhs', 'active_ids'))
        keep, nulls = isolated_null_equations(matrix, rhs, system['volumes'], ids//count)
        if not keep.all():
            matrix, rhs, ids = matrix[keep][:, keep], rhs[keep], ids[keep]
        # Reassemble at the actual iterate before accepting any linear solution.
        residual = float(abs(matrix @ (T[ids]-reference)-rhs).max()/max(abs(rhs).max(), 1.e-30))
        if not np.isfinite(residual):
            raise RuntimeError('Nonfinite water energy residual')
        history.append(residual)
        if callback:
            callback(dict(water_iteration=iteration, nonlinear_energy_residual=residual))
        if iteration and residual <= 1.e-10:
            report = _report(g, system, T, law, hot_K, cold_K, reference)
            result = np.full_like(T, np.nan)
            result[ids] = T[ids]
            props = law.properties(result[ids[ids >= count]])
            report.update(model='Fixed mass flux, integrated cp(T) and phase-local k(T)',
                          reference_density_kg_m3=WATER['rho_kg_m3'],
                          water_table_pressure_Pa=law.pressure_Pa, momentum_feedback=False,
                          water_property_ranges={n: [float(v.min()), float(v.max())]
                                                 for n, v in props.items()},
                          water_iterations=iteration, residual_history=history,
                          scaled_thermal_residual=residual, prescribed_flux_defects=defects,
                          thermal_unknowns=len(ids), thermal_matrix_nnz=int(matrix.nnz),
                          temperature_min_K=float(T[ids].min()), temperature_max_K=float(T[ids].max()),
                          **linear, **nulls)
            return result.reshape((3, *g.shape)), report
        if iteration == maxiter:
            break
        if solver == 'ilu_lgmres':
            x, linear = solve_iterative(matrix, rhs, callback=callback)
        else:
            x = spsolve(matrix, rhs, permc_spec=ordering, use_umfpack=False)
            linear = dict(linear_solver='Sparse direct LU')
        update = x+reference
        if (not np.isfinite(update).all() or update.min() < cold_K-1.e-7
                or update.max() > hot_K+1.e-7):
            raise RuntimeError('Water maximum principle or finite value failure')
        T[ids] = update
        del system, matrix, k, cp
    raise RuntimeError('Water energy iteration limit, residual %.8g' % history[-1])
