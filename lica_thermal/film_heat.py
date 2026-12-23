"""Optional resistance in y for flat liquid/gas layers on an immersed floor.

Each open cell stores one heat-capacity-weighted temperature. Position that
temperature in resistance coordinates using the steady constant-flux profile.
The interface estimate is diagnostic only. It presumes equal conductive flux
through the two portions of the cell.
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
