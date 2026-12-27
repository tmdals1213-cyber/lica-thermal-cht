"""Thermoviscous feedback in an axially invariant, single water bore."""
import numpy as np

from .gyroid_exchanger import STEEL, WATER
from .water_bore import DevelopedBore
from .water_cht import WaterLaw
from .water_radial import BoreSection


def dissipation_W(bore, u, mu):
    """Deposit symmetric viscous work on the parent transverse water cells."""
    u = np.asarray(u, float)
    if u.shape != bore.free.shape or not np.isfinite(u).all() or np.any(u[~bore.free] != 0.):
        raise ValueError('Expected finite nodal speeds with zero wall trace')
    viscosity = np.broadcast_to(np.asarray(mu, float), bore.area.shape).ravel()[bore.cell]
    if not np.isfinite(viscosity).all() or np.any(viscosity <= 0.):
        raise ValueError('Positive finite viscosity required in each wet cell')
    gradient = np.einsum('ij,ijk->ik', u[bore.tri], bore.grad)
    # For u = (u(y,z),0,0), 2 mu S:S = mu [(du/dy)^2 + (du/dz)^2].
    power = viscosity*np.sum(gradient**2, axis=1)*bore.weight*bore.length
    if not np.isfinite(power).all():
        raise RuntimeError('Nonfinite viscous heating')
    return np.bincount(bore.cell, weights=power, minlength=bore.area.size).reshape(bore.area.shape)


class DissipativeBore:
    """Steady fixed-mass flow and transverse CHT. Only viscosity depends on T."""

    def __init__(self, g, mass_kg_s, *, law=None, solid_k=STEEL['k_W_mK']):
        self.law = WaterLaw() if law is None else law
        if not isinstance(self.law, WaterLaw):
            raise ValueError('A water property law is required')
        self.energy = BoreSection(g, quadratic=True, solid_k=solid_k)
        self.flow = DevelopedBore(g, 1, mass_kg_s)
        self.wet = self.flow.area > 0.
        if not np.array_equal(self.wet, g.volume[1, 0] > 0.):
            raise ValueError('Inconsistent energy and momentum volumes')

    def _mu(self, T):
        values = np.full_like(self.flow.area, np.nan)
        values[self.wet] = self.law.properties(T)['mu_Pa_s']
        return values

    def solve(self, outer_K, *, heating_W_m3=0., start_K=None, maxiter=30):
        """Return temperature, wall, heat flux, flow, viscous power and iteration audit.

        Exterior temperatures are ordered as in energy.exterior_yz. Added heating
        is uniform per actual liquid volume. Axial enthalpy change is zero.
        """
        if (type(maxiter) is not int or maxiter < 1 or np.ndim(heating_W_m3) != 0
                or not np.isfinite(heating_W_m3) or heating_W_m3 < 0.):
            raise ValueError('Expected a positive iteration limit and finite nonnegative heating')
        outer = np.broadcast_to(np.asarray(outer_K, float), self.energy.exterior_ids.shape)
        if not np.isfinite(outer).all() or np.any(outer <= 0.):
            raise ValueError('Positive exterior temperatures required')
        if start_K is None:
            start_K = float(outer.mean())
        if np.ndim(start_K) != 0:
            raise ValueError('Use a single initial water temperature')
        mu = self._mu(start_K)
        b = self.flow
        volume = b.g.volume[1, 0]
        external = heating_W_m3*volume
        prescribed = float(external.sum())
        Q = b.mass/WATER['rho_kg_m3']
        history = []
        for iteration in range(1, maxiter+1):
            state = b.solve(mu)
            u, flux, _, momentum = state
            viscous = dissipation_W(b, u, mu)
            pressure = momentum['drop_Pa']*Q
            diss = float(viscous.sum())
            if not np.isfinite(pressure) or pressure <= 0. or abs(diss-pressure) > 1.e-9*pressure:
                raise RuntimeError('Pressure work does not balance element dissipation')
            T, wall, q, thermal = self.energy.solve(viscous+external, outer)
            self.law.check(wall)
            updated = self._mu(T[1, 0][self.wet])
            change = float(abs(updated[self.wet]/mu[self.wet]-1.).max())
            force = (b.stiffness(updated) @ u)[b.free]
            load = momentum['gradient_Pa_m']*b.load[b.free]
            residual = float(abs(force-load).max()/load.max())
            updated_power = dissipation_W(b, u, updated)
            refresh = float(abs(updated_power-viscous).sum()/diss)
            mass = np.sum(flux[0], axis=(1, 2))*WATER['rho_kg_m3']
            defect = float(abs(mass/b.mass-1.).max())
            removed = thermal['wall_W']
            expected = pressure+prescribed
            balance = max(abs(removed-expected), abs(thermal['exterior_W']-expected))/expected
            if (not np.isfinite([change, residual, refresh, defect, balance]).all()
                    or defect > 1.e-9 or balance > 1.e-8):
                raise RuntimeError('Invalid mass, heat or nonlinear residual')
            history.append(dict(iteration=iteration, gradient_Pa_m=momentum['gradient_Pa_m'],
                                pressure_work_W=pressure, viscous_W=diss, extra_W=prescribed,
                                wall_W=removed, exterior_W=thermal['exterior_W'],
                                work_defect=abs(diss/pressure-1.), heat_defect=balance,
                                port_mass_kg_s=mass.tolist(), mass_defect=defect,
                                flow_defects=momentum['defects'], energy_defects=thermal['defects'],
                                mu_change=change, refreshed_force=residual, refreshed_heat=refresh))
            if max(change, residual, refresh) <= 1.e-9:
                return T, wall, q, state, viscous, history
            mu = updated
        raise RuntimeError('Thermoviscous iteration limit at step %d, mu %.6g, force %.6g, heat %.6g'
                           % (maxiter, change, residual, refresh))
