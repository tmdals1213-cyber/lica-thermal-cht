"""Optional local viscosity feedback in a backward axial annular slab."""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

from .water_annulus import _gradient
from .water_crossheat import CrossHeat


class FeedbackFailure(RuntimeError):
    """No accepted solution. Preserve diagnostics for every completed iterate."""

    def __init__(self, reason, history):
        super().__init__(reason)
        self.history = history


class CrossMu:
    """P2 axial Stokes profiles, P0 temperatures and conservative RT0 fluxes.

    Local viscosity is constant within each cut triangle. Only a local
    fully developed pressure gradient is inferred. The transverse flux
    recovery supplies continuity, not a transverse momentum solution.
    """

    def __init__(self, section):
        self.heat = CrossHeat(section)
        self.flow = self.heat.flow
        self.law = self.heat.law
        self.section = s = section
        self.free = np.ones(len(s.u), bool)
        for _, nodes in s.walls.values():
            self.free[nodes] = False
        tri, b = s.tri, s.bore
        self.load = np.bincount(tri[:, 3:].ravel(), np.repeat(b.weight/3., 3),
                                minlength=len(s.u))
        self.indices = (np.repeat(tri, 6, axis=1).ravel(), np.tile(tri, (1, 6)).ravel())
        # Identical P0 value at all three integration points, no nodal extrapolation.
        self.local = np.zeros((self.flow.n, 6, 6))
        for j in range(3):
            grad = _gradient(b.grad, np.roll([.5, .5, 0.], j))
            self.local += (b.weight/3.)[:, None, None]*(grad @ grad.transpose(0, 2, 1))

    def _viscosity(self, temperature, freeze):
        t = self.law.check(temperature)
        if t.shape != (self.flow.n,):
            raise ValueError('Expected a temperature per triangle')
        if freeze is not None:
            if self.law.check(freeze).ndim:
                raise ValueError('Expected one frozen property temperature')
            t = np.full_like(t, float(freeze))
        return self.law.properties(t)['mu_Pa_s']

    def _matrix(self, mu):
        a = self.local*mu[:, None, None]
        return coo_matrix((a.ravel(), self.indices), shape=self.section.K.shape).tocsr()

    def profile(self, temperature_K, *, freeze_K=None):
        """Normalize no-slip velocity to the prescribed positive mass flow."""
        mu = self._viscosity(temperature_K, freeze_K)
        A = self._matrix(mu)
        free, load = self.free, self.load
        u = np.zeros(len(load))
        u[free] = spsolve(A[free][:, free], load[free])
        if not np.isfinite(u).all() or np.any(u[free] <= 0.):
            raise RuntimeError('Nonpositive free velocity')
        drive = self.flow.volume/(load @ u)
        u *= drive
        q = self.flow.axial(u)[0]
        force = drive*load-A @ u
        total = drive*self.section.bore.area.sum()
        drag = {name: float(force[nodes].sum()/total)
                for name, (_, nodes) in self.section.walls.items()}
        checks = dict(force=float(abs(force[free]).max()/(drive*load.max())),
                      work=float(abs(u @ (A @ u)/(drive*self.flow.volume)-1.)),
                      mass=float(abs(q.sum()/self.flow.volume-1.)),
                      drag=abs(sum(drag.values())-1.))
        if (not np.isfinite([drive, *checks.values(), *drag.values()]).all()
                or drive <= 0. or min(drag.values()) <= 0. or max(checks.values()) > 1.e-9):
            raise RuntimeError(f'Local momentum imbalance {checks}')
        return dict(velocity_m_s=u, gradient_Pa_m=float(drive), mu_Pa_s=mu,
                    drag_fraction=drag, defects=checks)

    def advance(self, dx_m, inlet_K, wall_K, *, freeze_K=None, relax=1., max_iter=50):
        """One slab, two prescribed wall temperatures (inner, outer), no source.

        Input temperatures are triangle means. Freeze both end profiles at
        one viscosity for a control. Return the heat solution and the actual
        matching velocity iterate. Relaxation never scales acceptance tests.
        """
        if (np.ndim(relax) or not np.isfinite(relax) or not 0. < relax <= 1.
                or type(max_iter) is not int or max_iter < 1):
            raise ValueError('Invalid feedback controls')
        inlet = self.law.check(inlet_K)
        upstream = self.profile(inlet, freeze_K=freeze_K)
        trial = inlet.copy()
        zero = np.zeros_like(inlet)
        history = []
        for i in range(max_iter):
            try:
                state = self.profile(trial, freeze_K=freeze_K) if i else upstream
                u, g = state['velocity_m_s'], state['gradient_Pa_m']
                energy = self.heat.advance(upstream['velocity_m_s'], u, dx_m, inlet, wall_K,
                                           zero, scheme='backward')
                outlet = energy['outlet_K']
                change = outlet-trial
                mu = self._viscosity(outlet, freeze_K)
                # Test the actual velocity in the operator at the returned heat solution.
                residual = self._matrix(mu) @ u-g*self.load
                force = float(abs(residual[self.free]).max()/(g*self.load.max()))
                defect = float(abs(mu/state['mu_Pa_s']-1.).max())
                error = float(abs(change).max())
                if not np.isfinite([error, force, defect]).all():
                    raise RuntimeError('Nonfinite fixed point')
            except RuntimeError as exc:
                raise FeedbackFailure(str(exc), history) from exc
            history.append(dict(iteration=i+1, gradient_Pa_m=g, raw_step_K=error,
                                relative_mu=defect, coupled_force=force,
                                momentum=max(state['defects'].values()),
                                mass=energy['mass_checks'], heat=energy['energy_checks'],
                                imbalance_W=energy['imbalance_W']))
            if force <= 1.e-9 and defect <= 1.e-10 and (freeze_K is not None or error <= 1.e-8):
                return dict(inlet=upstream, outlet=state, energy=energy, history=history)
            trial += float(relax)*change
        raise FeedbackFailure('Local viscosity iteration limit', history)
