"""One nonvolatile liquid component on LICA's vented cut-cell VOF path.

Constant solution density and thermal properties. Only solvent changes
phase. Liquid diffusion uses shared minimum fill by default. An optional
vertical operator supports flat films. The code stops at the wet-solution limit.
"""
from copy import copy
from dataclasses import dataclass, field
import numpy as np

from .vof import axis_slice as sl, div
from .vof_flow import interior
from .vof_phase import (ThermoState, VentedPhaseChange, PhaseStepLimit,
                        implicit_scalar, links)


@dataclass(frozen=True)
class SolutionLaw:
    diffusivity_m2_s: float
    log_viscosity_slope: float
    max_mass_fraction: float
    reference_mass_fraction: float = 0.
    solute_to_solvent_molar_mass_ratio: float | None = None
    flat_film_diffusion: bool = field(default=False, kw_only=True)

    def __post_init__(self):
        if not isinstance(self.flat_film_diffusion, bool):
            raise ValueError("flat_film_diffusion must be a boolean")
        values = np.asarray([self.diffusivity_m2_s, self.log_viscosity_slope,
                             self.max_mass_fraction, self.reference_mass_fraction], dtype=float)
        if (values.shape != (4,) or not np.isfinite(values).all()
                or min(values[:2]) < 0 or not 0 < self.max_mass_fraction <= 1
                or not 0 <= self.reference_mass_fraction <= self.max_mass_fraction
                or self.log_viscosity_slope * self.max_mass_fraction > 700):
            raise ValueError("Invalid wet solution law")
        ratio = self.solute_to_solvent_molar_mass_ratio
        if ratio is not None and (not np.isscalar(ratio) or not np.isfinite(ratio) or ratio <= 0):
            raise ValueError("Expected a positive solute/solvent molar mass ratio")

    def ideal_activity(self, fraction):
        """Solvent mole fraction for a binary, non-dissociating ideal solution."""
        w = np.asarray(fraction, dtype=float)
        if not np.isfinite(w).all() or np.any(w < 0) or np.any(w > 1):
            raise ValueError("Invalid liquid mass fraction")
        ratio = self.solute_to_solvent_molar_mass_ratio
        if ratio is None:
            return np.ones_like(w)
        solvent = (1. - w) * ratio
        return solvent / (solvent + w)


@dataclass
class SolutionState(ThermoState):
    solute_kg: np.ndarray

    @classmethod
    def from_thermal(cls, state, flow, fraction):
        w = np.asarray(fraction, dtype=float)
        a = state.alpha
        if (a.shape != flow.grid.shape or w.shape not in ((), a.shape)
                or not np.isfinite(w).all() or np.any(w < 0) or np.any(w > 1)):
            raise ValueError("Expected a liquid mass fraction in [0, 1]")
        return cls(a, state.solenoidal, state.expansion, state.temperature,
                   state.vapor, flow.grid.vol * flow.phases.rho_l * a * w)


def mass_fraction(solute_kg, liquid_kg):
    s = np.asarray(solute_kg, dtype=float)
    if (s.shape != liquid_kg.shape or not np.isfinite(s).all()
            or np.any(s < 0) or np.any(s > liquid_kg)):
        raise ValueError("Solute exceeds liquid inventory or is invalid")
    return np.divide(s, liquid_kg, out=np.zeros_like(s), where=liquid_kg > 0)


def dry_equivalent_m(solute_kg, spacing_m, dry_density_kg_m3):
    """Column inventory per footprint area divided by assumed dry density.

    This includes suspended material. It is not a deposited-solid field.
    """
    s = np.asarray(solute_kg, dtype=float)
    dx = np.asarray(spacing_m, dtype=float)
    if (dx.shape != (3,) or s.ndim != 3 or not np.isfinite(s).all()
            or not np.isfinite(dx).all() or np.any(s < 0) or np.any(dx <= 0)
            or not np.isfinite(dry_density_kg_m3) or dry_density_kg_m3 <= 0):
        raise ValueError("Invalid column mass, cell spacing or dry density")
    return s.sum(axis=1) / (dx[0] * dx[2] * dry_density_kg_m3)


def _flat_film_metric(g, alpha):
    """Return vertical area/distance, layer count and largest depth fraction.

    Only for a horizontal, fully wetted plane with an optional cut floor.
    Each interior wet pair shares the full aperture. The two unknowns are
    averages over the actual liquid segments, including the end segments.
    """
    from .vof_film import WettedFilm
    film = WettedFilm(g)
    eta, _, _, _ = film.geometry(alpha)
    if (np.any(alpha[:, -1, :] > 0) or np.ptp(film.floor) > film.roundoff
            or np.ptp(eta) > film.roundoff
            or np.any((alpha > 0) != (alpha[0, :, 0][None, :, None] > 0))):
        raise ValueError("Flat-film diffusion needs a planar floor and level liquid surface")
    upper_wet = alpha[:, 1:, :] > 0
    if np.any(upper_wet & g.active[:, :-1, :] & (alpha[:, :-1, :] < 1.-1.e-12)):
        raise ValueError("Flat-film diffusion requires a sharp liquid column")
    height = g.vol*alpha/(g.dx[0]*g.dx[2])
    distance = .5*(height[:, :-1, :]+height[:, 1:, :])
    both = (alpha[:, :-1, :] > 0) & upper_wet
    aperture = g.areas[1][:, 1:-1, :]
    if np.any(both & (abs(aperture/(g.dx[0]*g.dx[2])-1.) > 1.e-12)):
        raise ValueError("Expected a fully open internal liquid face")
    metric = np.zeros_like(g.areas[1])
    np.divide(aperture, distance, out=metric[:, 1:-1, :], where=both)
    share = height.max(axis=1)/height.sum(axis=1)
    return metric, int(np.count_nonzero(alpha[0, :, 0])), float(share.max())


def transport_solute(g, rho, a, b, solute_kg, liquid_m3, dt, law):
    """Implicit donor transport using the PLIC liquid face integrals.

    a and b are initial and final solution volume fractions. liquid_m3
    excludes the solvent-only phase-front displacement. The change in
    carrier storage therefore concentrates or dilutes the solute locally.
    No solute crosses an external face, including the gas vent.
    """
    if (not np.isfinite([rho, dt]).all() or min(rho, dt) <= 0
            or len(liquid_m3) != 3):
        raise ValueError("Positive density, duration and three fluxes required")
    for field in (a, b):
        if (field.shape != g.shape or not np.isfinite(field).all()
                or np.any(field < 0) or np.any(field > 1)
                or np.any(field[~g.active] != 0)):
            raise ValueError("Invalid liquid occupancy")
    old, new = (g.vol * rho * v for v in (a, b))
    w0 = mass_fraction(solute_kg, old)
    if np.any(w0 > law.max_mass_fraction * (1 + 1.e-12)):
        raise ValueError("Initial concentration outside the wet solution law")
    flux, diffusion = [], []
    film_log = {}
    if law.flat_film_diffusion:
        vertical, layers, share = _flat_film_metric(g, b)
        film_log = dict(film_liquid_layers=layers, film_depth_gradient_available=layers >= 2,
                        film_largest_depth_fraction=share)
    draining = (old > 0) & (new == 0) & (solute_kg > 0)
    for d, (f, support) in enumerate(zip(liquid_m3, links(g, b))):
        if (f.shape != support.shape or not np.isfinite(f).all()
                or np.any(f[sl(d, 0)]) or np.any(f[sl(d, -1)])
                or np.any(f[g.areas[d] == 0])):
            raise ValueError("Liquid flux through closed face or invalid shape")
        flux.append(rho * f)
        if draining.any():
            draining &= (f[sl(d, slice(None, -1))] >= 0) & (f[sl(d, slice(1, None))] <= 0)
        if d == 1 and law.flat_film_diffusion:
            k = dt * rho * law.diffusivity_m2_s * vertical
        else:
            k = dt * rho * law.diffusivity_m2_s * support / g.dx[d]
        k[sl(d, -1)] = 0.
        diffusion.append(k)
    if draining.any():
        raise PhaseStepLimit("Solvent exhausted in a cell retaining nonvolatile mass")

    # No gas, solid or vapor equation receives the nonvolatile component.
    zero = np.zeros_like(g.vol)
    w, escaped = implicit_scalar(w0, old, new, flux, diffusion, 0., zero, zero)
    if escaped != 0:
        raise RuntimeError("Nonvolatile mass crossed the gas vent")
    wet = new > 0
    if np.any(w < 0) or np.any(w[wet] > law.max_mass_fraction * (1 + 1.e-12)):
        raise PhaseStepLimit("Wet concentration limit reached; reduce dt or stop")
    solute = new * w
    if np.any(solute > new):
        raise PhaseStepLimit("No solvent inventory remaining")
    # Reconstruct every shared-face mass independently of the sparse solve.
    transported = []
    for d, (f, k) in enumerate(zip(flux, diffusion)):
        left, right = w[sl(d, slice(None, -1))], w[sl(d, slice(1, None))]
        face = np.zeros_like(f)
        ff = f[interior(d)]
        face[interior(d)] = (ff * np.where(ff >= 0, left, right)
                             + k[interior(d)] * (left - right))
        transported.append(face)
    local = solute - solute_kg + div(transported)
    total = float(np.sum(solute_kg))
    defect = float(solute.sum() - total)
    worst = float(np.max(np.abs(local)))
    if max(abs(defect), worst) > 1.e-10 * total:
        raise RuntimeError("Nonvolatile component balance failed")
    # An exhausted through-flow donor may still have a transported fraction.
    # It must not contribute viscosity once its carrier has left the cell.
    w[~wet] = 0.
    return solute, w, dict(solute_kg=float(solute.sum()),
                           solvent_kg=float((new - solute).sum()),
                           solute_defect_kg=defect, solute_cell_defect_kg=worst,
                           peak_solute_fraction=float(w.max()), **film_log)


class _LiquidStep:
    """Per-attempt adapter. Keep baseline flow and rejected states intact."""
    def __init__(self, base, old_solute, law):
        self.base = base
        self.old_solute = old_solute
        self.law = law

    def __getattr__(self, name):
        return getattr(self.base, name)

    def transport(self, a, q, dt, step):
        adv, self.liquid_m3, record = self.base.transport(a, q, dt, step)
        return adv, self.liquid_m3, record

    def momentum(self, a, u, b, phi, dt, record, **kwargs):
        self.solute, w, audit = transport_solute(
            self.grid, self.phases.rho_l, a, b, self.old_solute,
            self.liquid_m3, dt, self.law)
        wet = b > 0
        factor = np.ones_like(w)
        factor[wet] = np.exp(self.law.log_viscosity_slope *
                             (w[wet] - self.law.reference_mass_fraction))
        audit['peak_viscosity_multiplier'] = float(factor[wet].max()) if wet.any() else None
        audit['min_viscosity_multiplier'] = float(factor[wet].min()) if wet.any() else None
        record.update(audit)
        flow = self.base
        if np.any(factor != 1.):
            flow = copy(self.base)
            base_law = self.base.rheology
            mu = self.phases.mu_l
            def viscosity(rate):
                value = factor * (mu if base_law is None else base_law(rate))
                if not np.isfinite(value).all() or np.any(value <= 0):
                    raise ValueError("Invalid concentration-dependent viscosity")
                return value
            flow.rheology = viscosity
        if kwargs.get('surface_law') is not None:
            kwargs['solute_fraction'] = w
        return flow.momentum(a, u, b, phi, dt, record, **kwargs)


class SolutionPhaseChange(VentedPhaseChange):
    """Same native projection, thermal iteration and adaptive step contract."""
    def __init__(self, flow, thermal, law, *, surface_law=None):
        super().__init__(flow, thermal, surface_law=surface_law)
        self.law = law

    def solvent_activity(self, state, adv, liquid_m3, dt):
        """Predict composition after transport, before solvent exchange.

        Freeze activity during this thermal iteration. The final mass solve
        uses the original inventory again, never the predictor as a new step.
        """
        if self.law.solute_to_solvent_molar_mass_ratio is None:
            return None
        _, w, _ = transport_solute(self.g, self.fluid.rho_l, state.alpha, adv,
                                    state.solute_kg, liquid_m3, dt, self.law)
        return self.law.ideal_activity(w)

    def advance(self, state, dt, *, step, external_W=None, max_expansion_fraction=None):
        if not isinstance(state, SolutionState):
            raise TypeError("Expected a SolutionState with nonvolatile inventory")
        trial = _LiquidStep(self.flow, state.solute_kg, self.law)
        coupled = copy(self)
        coupled.flow = trial
        end, pressure, log = VentedPhaseChange.advance(
            coupled, state, dt, step=step, external_W=external_W,
            max_expansion_fraction=max_expansion_fraction)
        new = SolutionState(end.alpha, end.solenoidal, end.expansion,
                            end.temperature, end.vapor, trial.solute)
        before = self.g.vol * self.fluid.rho_l * state.alpha - state.solute_kg
        log['solvent_defect_kg'] = float(log['solvent_kg'] - before.sum()
                                         - log['transfer_kg'])
        if abs(log['solvent_defect_kg']) > 1.e-10 * self.fluid.rho_l * self.g.vol.sum():
            raise RuntimeError("Solvent mass balance failed")
        return new, pressure, log
