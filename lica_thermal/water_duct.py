"""Small projected Stokes reference for two straight, aligned water ducts."""
from types import SimpleNamespace

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import LinearOperator, gmres

from .gyroid_exchanger import WATER
from .gyroid_ibm import StreamGeometry, SurfaceProjection
from .vof_flow import ViscousStress
from .water_cht import WaterLaw, solve as energy


def _box(stream):
    h, v = stream.h, stream.volume
    active = v > 0.
    if (min(v.shape) < 3 or not np.isfinite(h) or h <= 0. or not active.any()
            or not np.isfinite(v).all() or (v < 0.).any()
            or not np.allclose(v[active]/h**3, 1., rtol=0., atol=1.e-10)):
        raise ValueError('Expected full Cartesian fluid cells')
    idx = np.argwhere(active)
    lo, hi = idx.min(axis=0), idx.max(axis=0)+1
    if (lo[0] or hi[0] != v.shape[0] or min(lo[1:]) < 1
            or min(np.array(v.shape[1:])-hi[1:]) < 1 or min(hi-lo) < 2
            or int(np.prod(hi-lo)) != len(idx)):
        raise ValueError('Expected one extruded rectangular duct with a solid border')
    for d, area in enumerate(stream.areas):
        # Both adjacent cells must be wet except at the two axial ports.
        pad = [(0, 0)]*3
        pad[d] = (1, 1)
        wet = np.pad(active, pad, mode='edge' if d == 0 else 'constant')
        opened = np.take(wet, range(area.shape[d]), d) & np.take(wet, range(1, area.shape[d]+1), d)
        if not np.allclose(area/h**2, opened.astype(float), rtol=0., atol=1.e-10):
            raise ValueError('Apertures do not match the duct')
    return tuple(slice(a, b) for a, b in zip(lo, hi))


class ProjectedDuct:
    """Fixed mass rate, no-slip sides, zero tangential velocity at the ports.

    The original ghost and pressure map is applied at every Krylov evaluation.
    The predictor contains symmetric viscous forces only. Limit to small grids.
    """

    def __init__(self, geometry, phase, mass_kg_s):
        if phase not in (1, 2) or not np.isfinite(mass_kg_s) or mass_kg_s <= 0.:
            raise ValueError('Expected a water phase and a positive mass rate')
        stream = StreamGeometry(geometry, phase)
        self.box = _box(stream)
        shape = stream.volume[self.box].shape
        if np.prod(shape) > 12000 or np.prod(stream.shape) > 64000:
            raise ValueError('Reference duct grid exceeds limits')
        self.op = op = SurfaceProjection(stream, WATER['rho_kg_m3'], mass_kg_s)
        if op.factor is None or op.audit['null_mass_rows']:
            raise ValueError('Reference duct requires full-rank pressure constraints')
        # Match the existing projection's Fortran ordering to ViscousStress.
        # One zero-volume row outside each port gives half-volume edge shear
        # and half wall area there. Odd transverse reflection sets v=w=0 at
        # the port plane. Axial velocity at the port is an independent DOF.
        ids = np.full(op.ndof, -1, dtype=int)
        ids[op.free] = np.arange(len(op.free))
        indices, signs, masks = [], [], []
        for d, grid in enumerate(op.unpack(ids)):
            block = list(self.box)
            block[d] = slice(block[d].start, block[d].stop+1)
            raw = grid[tuple(block)]
            if not np.array_equal(raw >= 0, stream.areas[d][tuple(block)] > 0.):
                raise ValueError('Duct velocity mask and projection disagree')
            ext = np.pad(raw, ((1, 1), (0, 0), (0, 0)), mode='edge')
            sign = np.ones_like(ext, dtype=float)
            if d == 0:
                ext[[0, -1]] = -1
            else:
                sign[[0, -1]] = -1.
            masks.append(ext >= 0)
            indices.append(ext[ext >= 0])
            signs.append(sign[ext >= 0])
        target = np.concatenate(indices)
        if not np.array_equal(np.unique(target), np.arange(len(op.free))):
            raise ValueError('Incomplete staggered stress map')
        self.extend = coo_matrix((np.concatenate(signs), (np.arange(len(target)), target)),
                                 shape=(len(target), len(op.free))).tocsr()
        vol = np.pad(np.full(shape, stream.h**3), ((1, 1), (0, 0), (0, 0)))
        self.stress = ViscousStress(SimpleNamespace(vol=vol, dx=(stream.h,)*3),
                                    masks, slip_axes=(0,))
        self.shape = shape

    def local(self, field):
        """Map a physical cell array to the fluid box in the inlet frame."""
        if np.shape(field) != self.op.g.shape:
            raise ValueError('Expected a full physical cell field')
        return (field[::-1] if self.op.g.reflect else field)[self.box]

    def stiffness(self, mu):
        mu = np.asarray(mu, dtype=float)
        if mu.shape != self.shape or not np.isfinite(mu).all() or mu.min() <= 0.:
            raise ValueError('Expected positive cell viscosities in the local duct')
        padded = np.pad(mu, ((1, 1), (0, 0), (0, 0)), mode='edge')
        return (self.extend.T @ self.stress.stiffness(padded) @ self.extend).tocsr()

    def _drag(self, mu, axial):
        # Half-cell wall distance, integrated with half axial area at each port.
        pad = np.pad(mu, ((1, 1), (0, 0), (0, 0)))
        force = self.op.g.h*(pad[1:]+pad[:-1])*axial
        return [float(force.take(k, axis=d).sum()) for d in (1, 2) for k in (0, -1)]

    def solve(self, mu_Pa_s, *, scale=.2, max_cycles=20):
        """Supply cell viscosities in the local frame. Return local u, flux, p and checks."""
        mu = np.asarray(mu_Pa_s, dtype=float)
        K = self.stiffness(mu)
        if not np.isfinite(scale) or scale <= 0. or type(max_cycles) is not int or max_cycles < 1:
            raise ValueError('Invalid Stokes iteration controls')
        op = self.op
        speed, h = op.inlet_speed, op.g.h
        dt = float(scale*op.rho*h*h/mu.max())
        if not np.isfinite(dt) or dt <= 0.:
            raise ValueError('Invalid projection increment')

        def step(x):
            u = x*speed
            pred = op.E @ u
            # Inject integrated physical forces once, leaving constrained ghost
            # velocities unforced. The host eliminates them in its own metric.
            pred[op.free] -= (dt/(op.rho*h**3))*(K @ u)
            return op.project(op.unpack(pred), dt)

        def restrict(state):
            return op.pack(state[0])[op.free]/speed

        m = len(op.free)
        lift = restrict(step(np.zeros(m)))

        def action(x):
            return x-(restrict(step(x))-lift)

        history = []
        matrix = LinearOperator((m, m), matvec=action, dtype=float)
        x, flag = gmres(matrix, lift, x0=lift, restart=50, maxiter=max_cycles,
                        rtol=2.e-12, atol=0., callback=history.append, callback_type='pr_norm')
        state = step(x)
        vel, flux, p, audit = state
        u = op.pack(vel)[op.free]
        defect = float(abs(u/speed-x).max())
        if flag or not np.isfinite(defect) or defect > 1.e-10:
            raise RuntimeError('Stokes iteration failed, flag %d, fixed point %.6g' % (flag, defect))
        dp = audit['inlet_constraint_pressure_Pa']
        pressure = np.r_[p.ravel(order='F')[op.pressure_active], dp]
        force = K @ u
        imbalance = force-op.B.T @ pressure
        dissipation = float(u @ force)
        work = float(dp*op.mass_flow/op.rho)
        drag = self._drag(mu, vel[0][:, self.box[1], self.box[2]])
        area = float(op.g.areas[0][0].sum())
        out = float(flux[0][-1].sum()*op.rho)
        if not np.isfinite([dp, dissipation, work, out]).all() or min(work, dissipation, out) <= 0.:
            raise RuntimeError('Nonpositive duct work or outlet flow')
        errors = dict(momentum=float(abs(imbalance).max()/abs(force).max()),
                      pressure_work=abs(1.-dissipation/work), wall_drag=abs(1.-sum(drag)/(dp*area)),
                      outlet_mass=abs(1.-out/op.mass_flow))
        if not np.isfinite(list(errors.values())).all() or max(errors.values()) > 1.e-8:
            raise RuntimeError('Duct force or mass imbalance %s' % errors)
        audit.update(model='3D steady Stokes, projected symmetric stress', density_kg_m3=op.rho,
                     iterations=len(history), fixed_point_defect=defect, defects=errors,
                     wall_drag_N=drag, dissipation_W=dissipation, outlet_kg_s=out,
                     mu_range_Pa_s=[float(mu.min()), float(mu.max())])
        return vel, flux, p, audit


class NativeDuctStage:
    """Opt-in impulse map for steady NativeGyroid stages on aligned ducts.

    Use with gyroid_steady.solve and this duct's op, with native initialized
    at reference_mu_Pa_s / op.rho. The field stays fixed during one solve.
    This is a steady correction. No RK order or transient stability claim.
    """

    def __init__(self, native, duct, reference_mu_Pa_s, mu_Pa_s=None):
        if not np.isfinite(reference_mu_Pa_s) or reference_mu_Pa_s <= 0.:
            raise ValueError('Expected positive native reference viscosity')
        self.native = native
        self.op = op = duct.op
        weights = [np.ones_like(a) for a in op.g.areas]
        weights[0][[0, -1]] = .5
        self.weight = op.pack(weights)[op.free]
        self.delta = None
        if mu_Pa_s is not None:
            ref = np.full(duct.shape, float(reference_mu_Pa_s))
            self.delta = duct.stiffness(mu_Pa_s)-duct.stiffness(ref)

    def call(self, command, *args):
        if command != 'stage':
            return self.native.call(command, *args)
        op = self.op
        base = op.pack(args[2])
        updated, step = self.native.call(command, *args)
        if not np.isfinite(step) or step <= 0.:
            raise ValueError('Invalid native stage duration')
        u = base[op.free]
        # Preserve the full constrained metric. Apply only the physical
        # increment and give the two open x faces half a dual volume each.
        change = self.weight*(op.pack(updated)[op.free]-u)
        if self.delta is not None:
            change -= step/(op.rho*op.g.h**3)*(self.delta @ u)
        base[op.free] = u+change
        return op.unpack(base), step


def solve_ducts(g, hot_K, cold_K, mass_kg_s, *, law=None, maxiter=30):
    """Counterflow energy and local 3-D Stokes feedback on two rectangular ducts."""
    law = WaterLaw() if law is None else law
    if (not isinstance(law, WaterLaw) or np.shape(mass_kg_s) != (2,) or not hot_K > cold_K
            or type(maxiter) is not int or maxiter < 1):
        raise ValueError('Expected two ordered inlets, two mass rates and a water law')
    ducts = [ProjectedDuct(g, p, rate) for p, rate in enumerate(mass_kg_s, 1)]
    mu = [np.full(duct.shape, law.properties(T)['mu_Pa_s'])
          for duct, T in zip(ducts, (hot_K, cold_K))]
    history = []
    for iteration in range(1, maxiter+1):
        flows = [duct.solve(a) for duct, a in zip(ducts, mu)]
        T, report = energy(g, flows[0][1], flows[1][1], hot_K, cold_K,
                           law=law, start_at_inlets=True)
        refreshed, change, force_error, mass_error = [], 0., 0., 0.
        for p, (duct, side) in enumerate(zip(ducts, ('hot', 'cold')), 1):
            new = law.properties(duct.local(T[p]))['mu_Pa_s']
            refreshed.append(new)
            change = max(change, float(abs(new/mu[p-1]-1.).max()))
            vel, _, pressure, audit = flows[p-1]
            op = duct.op
            stress = duct.stiffness(new) @ op.pack(vel)[op.free]
            drive = np.r_[pressure.ravel(order='F')[op.pressure_active],
                          audit['inlet_constraint_pressure_Pa']]
            force_error = max(force_error, float(abs(stress-op.B.T @ drive).max()/abs(stress).max()))
            stream = report['streams'][side]
            mass_error = max(mass_error, abs(stream['inlet_kg_s']/op.mass_flow-1.),
                             abs(stream['outlet_kg_s']/op.mass_flow-1.))
        if mass_error > 1.e-9:
            raise RuntimeError('Flow and energy port masses differ')
        history.append(dict(iteration=iteration, duty_W=report['heat_transfer_W'],
                            drops_Pa=[f[3]['inlet_constraint_pressure_Pa'] for f in flows],
                            mu_change=change, refreshed_momentum=force_error,
                            mass_defect=mass_error, heat_defect=report['relative_heat_balance'],
                            interface_defect=report['relative_interface_balance'],
                            thermal_residual=report['scaled_thermal_residual']))
        if max(change, force_error) <= 1.e-8:
            report.update(model='Fixed-density projected Stokes and two-stream energy',
                          momentum_feedback=True, density_feedback=False, coupling_history=history)
            return T, flows, report
        mu = refreshed
    raise RuntimeError('Duct coupling limit, mu change %.6g, momentum defect %.6g' %
                       (change, force_error))
