"""Optional resistance in y for flat liquid/gas layers on an immersed floor.

Each open cell stores one heat-capacity-weighted temperature. Position that
temperature in resistance coordinates using the steady constant-flux profile.
FilmResistance.interface_temperature assumes continuous heat flux.
FlatInterfaceHeat accounts for a prescribed or iterated latent heat jump.
"""
from dataclasses import dataclass
import numpy as np

from .vof_film import flat_layer_depths


@dataclass(frozen=True)
class FilmResistance:
    """Per-area resistances in m² K/W, oriented from the floor to the vent."""
    lower: np.ndarray
    upper: np.ndarray
    liquid: np.ndarray
    last_wet: int

    def conductance(self, grid, dt):
        """Integrated face coefficients in J/K, with an insulated floor."""
        area = grid.areas[1]
        face = np.zeros_like(area)
        path = self.upper[:, :-1, :] + self.lower[:, 1:, :]
        np.divide(dt*area[:, 1:-1, :], path, out=face[:, 1:-1, :], where=path > 0)
        face[:, -1, :] = dt*area[:, -1, :]/self.upper[:, -1, :]
        return face

    def interface_temperature(self, temperature):
        """Conductive estimate from the last wet node and the gas node above."""
        t = np.asarray(temperature, dtype=float)
        if t.shape != self.lower.shape or not np.isfinite(t).all():
            raise ValueError("Expected a finite cell temperature field")
        j = self.last_wet
        q = ((t[:, j, :]-t[:, j+1, :]) /
             (self.upper[:, j, :]+self.lower[:, j+1, :]))
        return t[:, j, :] + q*(self.lower[:, j, :]-self.liquid[:, j, :])


def normal_resistance(grid, alpha, prop, fluid):
    """Evaluate the two resistances on either side of the temperature node."""
    dl, dg = flat_layer_depths(grid, alpha)
    physical = [prop.k_l, prop.k_g, prop.cp_l, prop.cp_g, fluid.rho_l, fluid.rho_g]
    if not np.isfinite(physical).all() or min(physical) <= 0.:
        raise ValueError("Positive finite phase thermal properties required")
    connected = grid.active[:, 1:, :] & grid.active[:, :-1, :]
    ratio = grid.areas[1][:, 1:-1, :]/(grid.dx[0]*grid.dx[2])
    if np.any(abs(ratio-connected.astype(float)) > 1.e-12):
        raise ValueError("Expected full horizontal faces between open cells")
    rl, rg = dl/prop.k_l, dg/prop.k_g
    cl, cg = dl*fluid.rho_l*prop.cp_l, dg*fluid.rho_g*prop.cp_g
    total = cl+cg
    # Evaluate each side directly to avoid cancellation near a thin segment.
    lower = np.divide(.5*cl*rl+cg*(rl+.5*rg), total,
                      out=np.zeros_like(total), where=grid.active)
    upper = np.divide(.5*cg*rg+cl*(rg+.5*rl), total,
                      out=np.zeros_like(total), where=grid.active)
    if (not np.isfinite(lower).all() or not np.isfinite(upper).all()
            or np.any(grid.active & ((lower <= 0.) | (upper <= 0.)))):
        raise ValueError("Invalid thermal node resistance")
    return FilmResistance(lower, upper, rl, int(np.flatnonzero(alpha[0, :, 0] > 0)[-1]))


class FlatInterfaceHeat:
    """Stefan jump on one stationary horizontal interface per column.

    Positive latent energy denotes condensation and increases the heat flux
    above the liquid. The geometry comes from the advected VOF field before
    phase exchange. No volume source or gas-film coefficient is modified.
    """
    def __init__(self, grid, alpha, prop, fluid):
        law = normal_resistance(grid, alpha, prop, fluid)
        j = law.last_wet
        self.j = j
        self.shape = grid.shape
        self.area = grid.dx[0]*grid.dx[2]
        wet = alpha[:, j, :]
        height = grid.vol[:, j, :]/self.area
        cl = fluid.rho_l*prop.cp_l*wet
        cg = fluid.rho_g*prop.cp_g*(1.-wet)
        # T_j = T_i + a*q_l - b*q_g for the capacity-weighted node.
        a = .5*cl/(cl+cg)*law.liquid[:, j, :]
        rg = height*(1.-wet)/prop.k_g
        b = .5*cg/(cl+cg)*rg
        self.to_gas = rg+law.lower[:, j+1, :]
        self.path = law.upper[:, j, :]+law.lower[:, j+1, :]
        self.up = a/self.path
        self.down = np.zeros_like(a)
        if j:
            length = law.upper[:, j-1, :]+law.lower[:, j, :]
            self.down = np.divide(b, length, out=self.down, where=grid.active[:, j-1, :])
        if (not np.isfinite(self.up+self.down).all() or np.any(self.up < 0.)
                or np.any(self.down < 0.) or np.any(self.up+self.down > 1.)):
            raise ValueError('Invalid interface source weights')

    def _columns(self, energy):
        e = np.asarray(energy, dtype=float)
        if e.shape != (self.shape[0], self.shape[2]) or not np.isfinite(e).all():
            raise ValueError('One finite latent energy per column required')
        return e

    def distribute(self, joules):
        """Equivalent FV loads. Their column sum is the signed interface energy."""
        energy = self._columns(joules)
        q = np.zeros(self.shape)
        j = self.j
        q[:, j+1, :] = energy*self.up
        if j:
            q[:, j-1, :] = energy*self.down
        q[:, j, :] = energy-energy*self.up-energy*self.down
        return q

    def temperature(self, temperature, joules, dt):
        """Return T_i in each x,z column from T_j, T_(j+1) and the heat jump."""
        t = np.asarray(temperature, dtype=float)
        if t.shape != self.shape or not np.isfinite(t).all() or not np.isfinite(dt) or dt <= 0:
            raise ValueError('Finite temperatures and a positive time step required')
        j = self.j
        above = t[:, j+1, :]
        jump = self._columns(joules)/(dt*self.area)
        qg = (t[:, j, :]-above)/self.path + self.up*jump
        return above+self.to_gas*qg
