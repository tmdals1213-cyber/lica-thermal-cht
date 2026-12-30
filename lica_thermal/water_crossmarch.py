"""Optional conservative march of local-viscosity annular sections."""
import math

import numpy as np

from .gyroid_exchanger import WATER
from .water_crossmu import CrossMu, FeedbackFailure


class MarchFailure(RuntimeError):
    """No full solution. The slab number is one-based."""

    def __init__(self, slab, reason, diagnostics):
        super().__init__(f'Slab {slab}: {reason}')
        self.slab = slab
        self.diagnostics = diagnostics


def _replay(model, upstream, prediction, dx, inlet, wall, freeze):
    """Correct the inlet flux to exactly the field accepted one slab earlier."""
    saved = upstream['velocity_m_s']
    rebuilt = prediction['inlet']['velocity_m_s']
    out = prediction['outlet']
    u, g = out['velocity_m_s'], out['gradient_Pa_m']
    trial = prediction['energy']
    if np.array_equal(saved, rebuilt):
        energy = trial
    else:
        energy = model.heat.advance(saved, u, dx, inlet, wall, np.zeros_like(inlet))
    # Check the corrected temperature against the actual momentum iterate.
    temperature = energy['outlet_K']
    delta = float(abs(temperature-trial['outlet_K']).max())
    mu = model._viscosity(temperature, freeze)
    residual = model._matrix(mu) @ u-g*model.load
    force = float(abs(residual[model.free]).max()/(g*model.load.max()))
    relative = float(abs(mu/out['mu_Pa_s']-1.).max())
    mismatch = float(abs(model.flow.axial(saved)[0]-model.flow.axial(rebuilt)[0]).sum()
                     /model.flow.volume)
    checks = dict(rebuilt_flux_L1=mismatch, replay_K=delta, coupled_force=force,
                  relative_mu=relative)
    if (not np.isfinite(list(checks.values())).all() or mismatch > 1.e-9
            or (freeze is None and delta+prediction['history'][-1]['raw_step_K'] > 1.e-8)
            or relative > 1.e-10 or force > 1.e-9):
        raise RuntimeError(f'Inconsistent interface state {checks}')
    return energy, checks


def solve(model, x_m, inlet_K, wall_K, *, freeze_K=None, relax=1., max_iter=50):
    """Advance on one extruded P2 section with prescribed inner and outer wall K.

    Supply one wall pair per slab, one inlet temperature per fluid triangle,
    and strictly increasing axial edges. Each pressure increment integrates
    local fully developed gradients by trapezoid. The right endpoint sum
    and the final-gradient estimate are separate diagnostics.
    """
    if not isinstance(model, CrossMu):
        raise ValueError('Expected CrossMu on a quadratic annular cut')
    edges = np.asarray(x_m, dtype=float)
    wall = model.law.check(wall_K)
    temp = model.law.check(inlet_K).copy()
    if (edges.ndim != 1 or len(edges) < 2 or not np.isfinite(edges).all()
            or wall.shape != (len(edges)-1, 2) or temp.shape != (model.flow.n,)):
        raise ValueError('Specify axial edges, wall pairs and inlet triangle temperatures')
    widths = np.diff(edges)
    if not np.isfinite(widths).all() or np.any(widths <= 0.):
        raise ValueError('Axial edges must increase')
    upstream = model.profile(temp, freeze_K=freeze_K)
    volume = model.flow.volume
    cap = WATER['rho_kg_m3']*WATER['cp_J_kgK']
    q = model.flow.axial(upstream['velocity_m_s'])[0]
    # Match the CrossHeat enthalpy datum. Use the stored absolute temperature
    # and axial rates again for an independent end-to-end check.
    h0 = previous = float(cap*(q @ (temp-303.15)))
    inlet_bulk = float(q @ temp/volume)
    gradients = [upstream['gradient_Pa_m']]
    records = []
    for j, (dx, pair) in enumerate(zip(widths, wall), 1):
        try:
            step = model.advance(dx, temp, pair, freeze_K=freeze_K, relax=relax, max_iter=max_iter)
            e, checks = _replay(model, upstream, step, dx, temp, pair, freeze_K)
        except FeedbackFailure as exc:
            raise MarchFailure(j, str(exc), dict(iterations=len(exc.history),
                               last=exc.history[-1] if exc.history else None)) from exc
        except (ValueError, RuntimeError) as exc:
            raise MarchFailure(j, str(exc), {}) from exc
        current = e['outlet_K']
        low = float(min(pair.min(), temp.min()))
        high = float(max(pair.max(), temp.max()))
        # With no volumetric source the physical solution is bounded. Reject
        # entrance undershoots instead of clipping and losing heat locally.
        if current.min() < low-1.e-8 or current.max() > high+1.e-8:
            raise MarchFailure(j, 'Source-free temperature bound', dict(
                limits_K=[low, high], range_K=[float(current.min()), float(current.max())],
                undershoot_K=max(0., low-float(current.min())),
                overshoot_K=max(0., float(current.max())-high),
                imbalance_W=e['imbalance_W'], mass=max(e['mass_checks'].values())))
        state = step['outlet']
        q1 = model.flow.axial(state['velocity_m_s'])[0]
        hin = float(cap*(q @ (temp-303.15)))
        hout = float(cap*(q1 @ (current-303.15)))
        interface = max(abs(e['inlet_W']-previous), abs(e['inlet_W']-hin))
        wall_sum = math.fsum(e['wall_W'].values())
        imbalance = hout-hin-wall_sum
        scale = max(cap*volume, abs(hin)+abs(hout)+sum(map(abs, e['wall_W'].values())))
        mass = float(np.max(abs(q1-q+e['transverse_mass_kg_s'].sum(axis=1)
                                /WATER['rho_kg_m3']))/volume)
        if (not np.isfinite([interface, imbalance, mass, scale]).all() or mass > 1.e-9
                or max(interface, abs(imbalance), abs(e['outlet_W']-hout)) > 1.e-9*scale):
            raise MarchFailure(j, 'Handoff or balance failure',
                               dict(interface_W=interface, imbalance_W=imbalance, mass=mass))
        gradients.append(state['gradient_Pa_m'])
        records.append(dict(x_m=float(edges[j]), bulk_K=float(q1 @ current/volume),
                            gradient_Pa_m=gradients[-1], wall_W=e['wall_W'],
                            inlet_W=hin, outlet_W=hout, interface_W=interface,
                            imbalance_W=imbalance, iterations=len(step['history']),
                            max_mass=max(mass, *e['mass_checks'].values(),
                                         *(max(h['mass'].values()) for h in step['history'])),
                            max_heat=max(*e['energy_checks'].values(),
                                         *(max(h['heat'].values()) for h in step['history'])),
                            **checks))
        previous = e['outlet_W']
        temp, q, upstream = current, q1, state
    total = {name: math.fsum(row['wall_W'][name] for row in records)
             for name in ('inner', 'outer')}
    net = records[-1]['outlet_W']-h0
    err = net-math.fsum(total.values())
    p = np.asarray(gradients)
    drop = float(widths @ (.5*(p[1:]+p[:-1])))
    right = float(widths @ p[1:])
    end = float(p[-1]*widths.sum())
    if (not np.isfinite([drop, right, end, err]).all() or min(drop, right, end) <= 0.
            or abs(err) > 1.e-9*max(cap*volume, abs(net), sum(map(abs, total.values())))):
        raise MarchFailure(len(records), 'Invalid total balance', dict(imbalance_W=err))
    return dict(outlet_K=temp, outlet=upstream, inlet_bulk_K=inlet_bulk,
                outlet_bulk_K=records[-1]['bulk_K'], wall_W=total, gain_W=net,
                imbalance_W=err, drop_Pa=drop, right_Pa=right, end_gradient_Pa=end,
                gradients_Pa_m=p, slabs=records)
