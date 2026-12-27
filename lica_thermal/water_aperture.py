"""Conservative axial aperture integration for fully developed rectangular ducts."""
import numpy as np
from scipy.sparse import coo_matrix, diags, eye, hstack, kron, vstack
from scipy.sparse.linalg import spsolve

from .gyroid_exchanger import WATER
from .gyroid_ibm import StreamGeometry
from .water_cht import WaterLaw, solve as energy


class _Axis:
    """Linear hats on internal Cartesian samples and true no-slip endpoints."""

    def __init__(self, edges, lo, hi, h):
        centre = .5*(edges[1:]+edges[:-1])
        self.inside = np.flatnonzero((centre > lo+1.e-10*h) & (centre < hi-1.e-10*h))
        if len(self.inside) < 2:
            raise ValueError('Duct needs at least two velocity samples per direction')
        self.nodes = np.r_[lo, centre[self.inside], hi]
        # Split at both grid edges and hat nodes. Two Gauss samples suffice
        # for products of linear basis functions on each overlap interval.
        breaks = np.unique(np.r_[self.nodes, edges[(edges > lo) & (edges < hi)]])
        length = np.diff(breaks)
        mid = .5*(breaks[:-1]+breaks[1:])
        keep = length > 1.e-12*h
        s = (mid[keep, None]+length[keep, None]*np.array([-.5, .5])/np.sqrt(3.)).ravel()
        self.weight = np.repeat(.5*length[keep], 2)
        self.cell = np.searchsorted(edges, s)-1
        j = np.searchsorted(self.nodes, s)-1
        interval = self.nodes[j+1]-self.nodes[j]
        frac = (s-self.nodes[j])/interval
        row = np.repeat(np.arange(len(s)), 2)
        col = np.column_stack([j, j+1]).ravel()
        shape = (len(s), len(self.nodes))
        self.phi = coo_matrix((np.column_stack([1.-frac, frac]).ravel(), (row, col)), shape).tocsr()
        self.deriv = coo_matrix((np.column_stack([-1./interval, 1./interval]).ravel(),
                                 (row, col)), shape).tocsr()
        integrate = coo_matrix((self.weight, (self.cell, np.arange(len(s)))),
                               (len(centre), len(s))).tocsr()
        self.integral = integrate @ self.phi
        self.pick = coo_matrix((np.ones(len(self.inside)), (np.arange(len(self.inside)), self.inside)),
                               (len(self.inside), len(centre))).tocsr()


class RectangularSection:
    """Exact extrusions along x only. All arrays are in the stream's local frame."""

    def __init__(self, stream):
        self.stream = stream
        h = stream.h
        a = stream.areas[0][0]
        if (not np.isfinite(h) or h <= 0. or np.prod(stream.shape) > 100000
                or min(stream.shape) < 2 or not np.isfinite(a).all() or not (a > 0.).any()
                or any(not np.allclose(np.diff(e)/h, 1., atol=1.e-11, rtol=0.)
                       for e in stream.edges)):
            raise ValueError('Expected a small uniform Cartesian duct')
        bounds, width, middle = [], [], []
        # Select one complete stripe in the other direction to infer the
        # endpoints. Verify the entire geometry before exposing any weights.
        i, j = np.unravel_index(a.argmax(), a.shape)
        if abs(a[i, j]/h**2-1.) > 1.e-10:
            raise ValueError('Expected at least one fully open axial face')
        for d, line, pos in ((1, a[:, j], (slice(None), j)), (2, a[i], (i, slice(None)))):
            centres = stream.face_centres[0][0][pos][..., d]
            wet = np.flatnonzero(line > 0.)
            lo = centres[wet[0]]-.5*line[wet[0]]/h
            hi = centres[wet[-1]]+.5*line[wet[-1]]/h
            e = stream.edges[d]
            if lo < e[1]-1.e-10*h or hi > e[-2]+1.e-10*h:
                raise ValueError('Expected a solid border')
            bounds.append((lo, hi))
            left, right = np.maximum(lo, e[:-1]), np.minimum(hi, e[1:])
            width.append(np.maximum(0., right-left))
            middle.append(.5*(right+left))
        y, z = width
        sy, sz = bounds
        ey, ez = stream.edges[1:]
        open_y = (ey > sy[0]+1.e-10*h) & (ey < sy[1]-1.e-10*h)
        open_z = (ez > sz[0]+1.e-10*h) & (ez < sz[1]-1.e-10*h)
        areas = [y[:, None]*z, h*open_y[:, None]*z, h*y[:, None]*open_z]
        for d, expected in enumerate(areas):
            if not np.allclose(stream.areas[d]/h**2, expected/h**2, rtol=0., atol=1.e-10):
                raise ValueError('Requires rectangular apertures extruded along x')
        if not np.allclose(stream.volume/h**3, areas[0]/h**2, rtol=0., atol=1.e-10):
            raise ValueError('Duct volume differs from axial aperture')
        for d, target in ((1, middle[0][:, None]), (2, middle[1])):
            diff = stream.face_centres[0][..., d]-target
            if not np.allclose(diff[:, a > 0.]/h, 0., rtol=0., atol=1.e-10):
                raise ValueError('Axial aperture centroid is inconsistent')
        self.area = a.copy()
        self.y, self.z = (_Axis(e, *bound, h) for e, bound in zip((ey, ez), bounds))
        self.interior = np.ix_(self.y.inside, self.z.inside)
        # Flatten y,z with y moving fastest to match SurfaceProjection.
        self.M = kron(self.z.integral, self.y.integral, format='csr')
        ny, nz = len(self.y.nodes), len(self.z.nodes)
        self.free = np.arange(ny*nz).reshape((ny, nz), order='F')[1:-1, 1:-1].ravel(order='F')
        self.pick = kron(self.z.pick, self.y.pick, format='csr')
        self.loaded = self.M[:, self.free]
        load = np.asarray(self.loaded.sum(axis=1)).ravel()
        if (np.any((load > 0.) != (a.ravel(order='F') > 0.))
                or self.loaded.data.min() < 0. or np.any(load > a.ravel(order='F')+1.e-10*h*h)):
            raise ValueError('Unresolved axial aperture or invalid interpolation weight')

    def axial_average(self):
        """One area-average row per axial aperture in full native face ordering."""
        area = self.area.ravel(order='F')
        inv = np.divide(1., area, out=np.zeros_like(area), where=area > 0.)
        avg = diags(inv) @ self.loaded @ self.pick
        return kron(avg, eye(self.stream.shape[0]+1), format='csr')

    def stiffness(self, mu_Pa_s):
        """Bilinear weak form for -div_cross(mu grad_cross u)."""
        mu = np.asarray(mu_Pa_s, dtype=float)
        wet = self.area > 0.
        if mu.shape != wet.shape or not np.isfinite(mu[wet]).all() or mu[wet].min() <= 0.:
            raise ValueError('Require positive viscosity on every wetted area')
        y, z = self.y, self.z
        weight = np.outer(y.weight, z.weight)*mu[np.ix_(y.cell, z.cell)]
        W = diags(weight.ravel(order='F'))
        dy = kron(z.phi, y.deriv, format='csr')
        dz = kron(z.deriv, y.phi, format='csr')
        return (dy.T @ W @ dy+dz.T @ W @ dz).tocsr()

    def _balance(self, mu_Pa_s, mass_kg_s):
        """Physical cell viscosity in the section. Solve for one constant drive."""
        if not np.isfinite(mass_kg_s) or mass_kg_s <= 0.:
            raise ValueError('Require a positive mass rate')
        rho = WATER['rho_kg_m3']
        K = self.stiffness(mu_Pa_s)
        load = np.asarray(self.M.sum(axis=0)).ravel()
        velocity = np.zeros(len(load))
        velocity[self.free] = spsolve(K[self.free][:, self.free].tocsc(), load[self.free])
        drive = float(mass_kg_s/(rho*(load @ velocity)))
        velocity *= drive
        flux = (self.M @ velocity).reshape(self.area.shape, order='F')
        force = K @ velocity
        reaction = drive*load-force
        momentum = float(abs(reaction[self.free]).max()/(drive*load[self.free].max()))
        reaction[self.free] = 0.
        drag = float(reaction.sum())
        work = float(velocity @ force)
        errors = dict(flow=abs(float(flux.sum())*rho/mass_kg_s-1.), momentum=momentum,
                      pressure_work=abs(work*rho/(drive*mass_kg_s)-1.),
                      reaction=abs(drag/(self.area.sum()*drive)-1.))
        if (min(velocity[self.free]) <= 0. or np.any(flux[self.area > 0.] <= 0.)
                or np.any(flux[self.area == 0.]) or not np.isfinite(list(errors.values())).all()
                or drive <= 0. or max(errors.values()) > 1.e-8):
            raise RuntimeError('Invalid pressure, aperture flow or wall reaction')
        nodal = np.zeros_like(self.area)
        nodal[self.interior] = velocity[self.free].reshape(
            (len(self.y.inside), len(self.z.inside)), order='F')
        faces = [np.zeros_like(a) for a in self.stream.areas]
        faces[0][:] = flux
        length = self.stream.edges[0][-1]-self.stream.edges[0][0]
        audit = dict(gradient_Pa_m=drive, drop_Pa=float(drive*length),
                     wall_reaction_N_m=drag, dissipation_W_m=work,
                     density_kg_m3=rho, mass_kg_s=float(mass_kg_s), defects=errors)
        return nodal, faces, audit, force[self.free]


def rectangular_interpolation(stream, original, n_axial, free):
    """Replace only the axial average before F and the pressure constraints form."""
    section = RectangularSection(stream)
    expected = np.zeros_like(section.area, dtype=bool)
    expected[section.interior] = True
    actual = np.zeros(n_axial, dtype=bool)
    actual[free[free < n_axial]] = True
    if not np.all(actual.reshape(stream.areas[0].shape, order='F') == expected):
        raise ValueError('Solid intercept and axial velocity masks disagree')
    matrix = section.axial_average()
    if matrix.shape != (n_axial, n_axial):
        raise ValueError('Axial shape differs from the projected velocity')
    zeros = coo_matrix((n_axial, original.shape[1]-n_axial))
    return vstack((hstack((matrix, zeros)), original[n_axial:]), format='csr')


class DevelopedDuct:
    """Straight fully developed water passage with integrated aperture fluxes."""

    def __init__(self, geometry, phase, mass_kg_s):
        from .gyroid_ibm import SurfaceProjection
        if phase not in (1, 2) or not np.isfinite(mass_kg_s) or mass_kg_s <= 0.:
            raise ValueError('Require a water passage and positive mass rate')
        stream = StreamGeometry(geometry, phase)
        self.section = RectangularSection(stream)
        self.op = SurfaceProjection(stream, WATER['rho_kg_m3'], mass_kg_s,
                                    developed_rectangular=True)

    def solve(self, mu_Pa_s):
        """Return one accepted projected state and audit the original cell balances."""
        section, op = self.section, self.op
        h = op.g.h
        nodal, expected, report, force = section._balance(mu_Pa_s, op.mass_flow)
        shape = nodal[section.interior].shape
        # Axial stress integrated over the actual basis supports. No force
        # on ghost velocities. Port supports end at the opening plane.
        impulse = np.zeros_like(nodal)
        impulse[section.interior] = force.reshape(shape, order='F')
        dt = .1*op.rho*h*h/float(np.max(np.asarray(mu_Pa_s)[section.area > 0.]))
        base = [np.zeros_like(a) for a in op.g.areas]
        base[0][:] = nodal
        original = op.E @ op.pack(base)[op.free]
        pred = op.unpack(original)
        change = dt/(op.rho*h*h)*impulse
        pred[0] -= change
        pred[0][[0, -1]] += .5*change
        vel, flux, p, audit = op.project(pred, dt)
        reference = report['gradient_Pa_m']*(op.g.edges[0][-1]-op.g.centres[0])[:, None, None]
        drop = report['drop_Pa']
        errors = dict(velocity=float(abs(op.pack(vel)-original).max()/op.inlet_speed),
                      pressure=float(abs(p-reference)[op.pressure_defined].max()/drop),
                      drive=abs(audit['inlet_constraint_pressure_Pa']/drop-1.),
                      flux=float(abs(op.pack(flux)-op.pack(expected)).max()*op.rho/op.mass_flow),
                      mass=float(abs(flux[0].sum(axis=(1, 2))*op.rho/op.mass_flow-1.).max()))
        if (max(errors.values()) > 1.e-8 or not np.isfinite(list(errors.values())).all()
                or np.any(flux[0][:, section.area > 0.] <= 0.)):
            raise RuntimeError('Projected state disagrees with developed section')
        report.update(projection_defects=errors, local_mass_defect=audit['relative_local_mass_defect'],
                      wall_residual_m_s=audit['max_wall_interpolation_residual_m_s'])
        return vel, flux, p, report


def solve_exchange(g, hot_K, cold_K, mass_kg_s, *, law=None, maxiter=40):
    """Fully developed momentum at axial mean local viscosity, local water energy."""
    law = WaterLaw() if law is None else law
    if (not isinstance(law, WaterLaw) or np.shape(mass_kg_s) != (2,) or not hot_K > cold_K
            or type(maxiter) is not int or maxiter < 1):
        raise ValueError('Require ordered inlets, two rates and a water law')
    ducts = [DevelopedDuct(g, p, rate) for p, rate in enumerate(mass_kg_s, 1)]
    mu = [np.full_like(d.section.area, law.properties(T)['mu_Pa_s'])
          for d, T in zip(ducts, (hot_K, cold_K))]
    history = []
    for iteration in range(1, maxiter+1):
        flows = [d.solve(m) for d, m in zip(ducts, mu)]
        T, result = energy(g, flows[0][1], flows[1][1], hot_K, cold_K, law=law,
                           start_at_inlets=True)
        change = residual = mismatch = 0.
        for p, (d, name) in enumerate(zip(ducts, ('hot', 'cold')), 1):
            s = d.section
            wet = s.area > 0.
            updated = law.properties(T[p][:, wet])['mu_Pa_s'].mean(axis=0)
            change = max(change, float(abs(updated/mu[p-1][wet]-1.).max()))
            mu[p-1][wet] = updated
            vel, _, _, state = flows[p-1]
            u = np.zeros(s.M.shape[1])
            u[s.free] = vel[0][0][s.interior].ravel(order='F')
            force = (s.stiffness(mu[p-1]) @ u)[s.free]
            load = np.asarray(s.loaded.sum(axis=0)).ravel()*state['gradient_Pa_m']
            residual = max(residual, float(abs(force-load).max()/load.max()))
            for port in ('inlet_kg_s', 'outlet_kg_s'):
                mismatch = max(mismatch, abs(result['streams'][name][port]/d.op.mass_flow-1.))
        if mismatch > 1.e-9:
            raise RuntimeError('Energy and flow port rates differ')
        history.append(dict(iteration=iteration, mu_change=change, refreshed_force=residual,
                            drops_Pa=[r[3]['drop_Pa'] for r in flows], mass_defect=mismatch,
                            heat_W=result['heat_transfer_W'], heat_defect=result['relative_heat_balance'],
                            interface_defect=result['relative_interface_balance'],
                            thermal_residual=result['scaled_thermal_residual']))
        if max(change, residual) <= 1.e-8:
            result.update(model='Developed rectangular passages with axial mean mu(T)',
                          momentum_feedback=True, density_feedback=False, coupling_history=history)
            return T, flows, result
    raise RuntimeError('Developed coupling limit, mu change %.6g, force defect %.6g' %
                       (change, residual))
