"""Optional fully developed laminar momentum closure for planar water CHT."""
import numpy as np
from scipy.linalg import solve_banded

from .gyroid_exchanger import WATER
from .water_cht import WaterLaw, solve as energy


def _conductance(dy, mu):
    # Half-cell resistances. Wall faces have just the one fluid resistance.
    r = .5*dy/mu
    return 1./(np.r_[0., r]+np.r_[r, 0.])


def _traction(dy, mu, u, gradient):
    jump = np.diff(np.r_[0., u, 0.])
    tau = _conductance(dy, mu)*jump
    imbalance = np.diff(tau)+gradient*dy
    return tau, float(abs(imbalance).max()/(gradient*dy.sum())), float(tau @ jump)


def channel(dy_m, mu_Pa_s, *, drive_Pa_m=None, flow_m2_s=None):
    """Stationary plates. Specify positive -dp/dx or volume rate per unit span.

    Row widths are physical fluid thicknesses. Velocity is in each stream's
    local axial direction. The signed stress is mu du/dy, with increasing y.
    """
    dy, mu = (np.asarray(a, dtype=float) for a in (dy_m, mu_Pa_s))
    if (dy.ndim != 1 or dy.size < 2 or dy.shape != mu.shape
            or not np.isfinite([dy, mu]).all() or dy.min() <= 0. or mu.min() <= 0.):
        raise ValueError('Expected at least two widths and matching positive viscosities')
    if (drive_Pa_m is None) == (flow_m2_s is None):
        raise ValueError('Specify exactly one positive channel control')
    value = drive_Pa_m if flow_m2_s is None else flow_m2_s
    if np.ndim(value) or not np.isfinite(value) or value <= 0.:
        raise ValueError('Expected a positive pressure drive or flow')
    a = _conductance(dy, mu)
    band = np.vstack((np.r_[0., -a[1:-1]], a[:-1]+a[1:], np.r_[-a[1:-1], 0.]))
    unit = solve_banded((1, 1), band, dy)
    G = float(drive_Pa_m if flow_m2_s is None else flow_m2_s/(dy @ unit))
    u = G*unit
    flow = float(dy @ u)
    tau, defect, loss = _traction(dy, mu, u, G)
    work = G*flow
    if (not np.isfinite([defect, work, loss, G, flow]).all() or u.min() <= 0.
            or work <= 0. or defect > 1.e-10 or abs(loss-work) > 1.e-10*work
            or (flow_m2_s is not None and abs(flow-flow_m2_s) > 1.e-12*flow_m2_s)):
        raise RuntimeError('Channel momentum, work or flow balance failed')
    return u, tau, dict(drive_Pa_m=G, flow_m2_s=flow, wall_shear_Pa=[float(tau[0]), float(tau[-1])],
                        momentum_defect=defect, dissipation_W_m2=loss, work_defect=abs(loss-work)/work)


def _layers(g):
    """Only parallel slabs abutting opposite outside walls are supported."""
    h = g.h
    if (not np.isfinite(h) or h <= 0. or g.node_field.shape != (2, *(s+1 for s in g.shape))
            or not np.array_equal(g.node_field, np.broadcast_to(
                g.node_field[:, :1, :, :1], g.node_field.shape))):
        raise ValueError('Require two planar channels uniform along x and z')
    layers = []
    for p in (1, 2):
        area = g.faces[0][p]/h**2
        f = area[0, :, 0]
        rows = np.flatnonzero(f > 0.)
        outside = 0 if p == 1 else g.shape[1]-1
        full = rows[:-1] if p == 1 else rows[1:]
        if (len(rows) < 2 or outside not in rows or not np.all(np.diff(rows) == 1)
                or not np.allclose(f[full], 1., rtol=0., atol=1.e-11)
                or np.any(f > 1.+1.e-11) or np.any(f < 0.)
                or not np.allclose(area, f[:, None], rtol=0., atol=1.e-11)
                or not np.allclose(g.volume[p]/h**3, f[:, None], rtol=0., atol=1.e-11)):
            raise ValueError('Require a continuous planar layer with one inner wall')
        layers.append((rows, f[rows]*h))
    if layers[0][0][-1] >= layers[1][0][0]:
        raise ValueError('Separate the two water layers by a solid sheet')
    return layers


def solve_plates(g, hot_K, cold_K, *, drive_Pa_m=None, mass_kg_s=None, law=None, maxiter=40):
    """Couple row-averaged dynamic viscosity to the two-stream cut-cell energy solve.

    Pass one pair (hot, cold) of pressure gradients or of mass rates. The span
    represents a slice of wide plates. No transverse flow or entry loss.
    """
    if (drive_Pa_m is None) == (mass_kg_s is None):
        raise ValueError('Specify either two pressure drives or two mass rates')
    controls = np.array(drive_Pa_m if mass_kg_s is None else mass_kg_s, dtype=float)
    law = WaterLaw() if law is None else law
    if (controls.shape != (2,) or not np.isfinite(controls).all() or controls.min() <= 0.
            or not isinstance(law, WaterLaw) or type(maxiter) is not int or maxiter < 1
            or not hot_K > cold_K):
        raise ValueError('Expected two positive controls, ordered inlets and a water law')
    layers = _layers(g)
    rho = WATER['rho_kg_m3']
    length, span = g.shape[0]*g.h, g.shape[2]*g.h
    viscosity = [np.full_like(dy, law.properties(T)['mu_Pa_s'])
                 for T, (_, dy) in zip((hot_K, cold_K), layers)]
    history = []
    for iteration in range(1, maxiter+1):
        fluxes, velocities, hydraulics = [], [], {}
        for p, name in enumerate(('hot', 'cold'), 1):
            rows, dy = layers[p-1]
            control = controls[p-1]
            option = (dict(drive_Pa_m=control) if mass_kg_s is None else
                      dict(flow_m2_s=control/(rho*span)))
            u, _, state = channel(dy, viscosity[p-1], **option)
            profile = np.zeros(g.shape[1])
            profile[rows] = u
            flux = [np.zeros_like(a[p]) for a in g.faces]
            # Use the identical face flux along x, in the local frame of each port.
            flux[0][:] = g.faces[0][p, 0]*profile[:, None]
            fluxes.append(flux)
            velocities.append(u)
            state.update(drop_Pa=state['drive_Pa_m']*length, velocity_m_s=u.tolist(),
                         mu_Pa_s=viscosity[p-1].tolist(), mass_kg_s=state['flow_m2_s']*rho*span)
            hydraulics[name] = state
        T, result = energy(g, *fluxes, hot_K, cold_K, law=law, start_at_inlets=True)
        updated = []
        defect = mu_change = mass_error = 0.
        for p, name in enumerate(('hot', 'cold'), 1):
            rows, dy = layers[p-1]
            stream, state = result['streams'][name], hydraulics[name]
            expected = state['mass_kg_s']
            mass_error = max(mass_error, abs(stream['inlet_kg_s']/expected-1.),
                             abs(stream['outlet_kg_s']/expected-1.))
            # Average local mu(T), retaining the transverse profile in each fluid.
            mu = law.properties(T[p][:, rows, :])['mu_Pa_s'].mean(axis=(0, 2))
            updated.append(mu)
            mu_change = max(mu_change, float(abs(mu/viscosity[p-1]-1.).max()))
            _, res, _ = _traction(dy, mu, velocities[p-1], state['drive_Pa_m'])
            defect = max(defect, res)
        if mass_error > 1.e-10:
            raise RuntimeError('Momentum and energy mass flow differ')
        history.append(dict(iteration=iteration, heat_W=result['heat_transfer_W'],
                            mass_kg_s=[state['mass_kg_s'] for state in hydraulics.values()],
                            drive_Pa_m=[state['drive_Pa_m'] for state in hydraulics.values()],
                            mass_defect=mass_error, mu_change=mu_change,
                            refreshed_momentum_defect=defect,
                            energy_residual=result['scaled_thermal_residual'],
                            heat_defect=result['relative_heat_balance'],
                            interface_defect=result['relative_interface_balance']))
        if max(mu_change, defect) <= 1.e-9:
            result.update(model='Fully developed plate momentum with row-mean mu(T) and cut-cell energy',
                          control='pressure gradient' if mass_kg_s is None else 'mass flow',
                          momentum_feedback=True, density_feedback=False,
                          hydraulics=hydraulics, coupling_history=history)
            return T, fluxes, result
        viscosity = updated
    raise RuntimeError('Plate iteration limit, mu change %.6g, momentum defect %.6g' %
                       (mu_change, defect))
