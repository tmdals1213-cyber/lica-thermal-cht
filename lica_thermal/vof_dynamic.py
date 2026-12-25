"""Optional local speed law for a liquid contact line on fixed cut geometry."""
from contextlib import contextmanager

import numpy as np

from .vof import axis_slice
from .vof_wetting import WallAngle


class DynamicWallAngle(WallAngle):
    """Bounded linear response in cos(theta) to wall-relative contact speed.

    Supply physical velocities in m/s in a motion context around a step.
    Positive speed points out of the wet footprint. The response scale
    and bounds are model inputs. The wall term here changes the angle
    only, with no motion of the cut geometry or wall shear forcing.
    """
    def __init__(self, grid, theta_deg, *, speed_scale, min_deg, max_deg):
        super().__init__(grid, theta_deg)
        if (not np.isfinite([speed_scale, min_deg, max_deg]).all() or speed_scale <= 0.
                or not 0. < min_deg <= theta_deg <= max_deg < 180.):
            raise ValueError("Positive speed scale and angle bounds bracketing equilibrium required")
        self.scale = float(speed_scale)
        self.bounds = np.cos(np.deg2rad([max_deg, min_deg]))
        self._relative = None
        self._speed = np.empty(len(self.tri))
        self._angle = np.empty(len(self.tri))
        self._limited = np.empty(len(self.tri), bool)

    def _vectors(self, values):
        field = np.asarray(values, dtype=float)
        if field.shape == self.grid.shape+(3,):
            field = field[self.grid.partial]
        if field.shape not in ((3,), (len(self.tri), 3)) or not np.isfinite(field).all():
            raise ValueError("Expected finite XYZ velocities, uniform or per cut cell")
        return field

    @contextmanager
    def motion(self, line_velocity, wall_velocity=(0., 0., 0.)):
        """Freeze relative velocity for all transport sweeps and curvature fits."""
        if self._relative is not None:
            raise RuntimeError("Contact motion is already set")
        relative = self._vectors(line_velocity)-self._vectors(wall_velocity)
        if not np.isfinite(relative).all():
            raise ValueError("Invalid relative velocity")
        self._relative = np.broadcast_to(relative, (len(self.tri), 3))
        try:
            yield self
        finally:
            self._relative = None

    def from_flux(self, rate, wall_velocity=(0., 0., 0.)):
        """Use area-weighted fluid velocity as an explicit contact speed proxy.

        Pass the closed flow's old solenoidal volume rates, in m³/s.
        This sampling cannot resolve microscopic slip or phase-change motion.
        """
        g = self.grid
        g.flow(rate)
        parts = []
        for d, (q, area) in enumerate(zip(rate, g.areas)):
            low, high = axis_slice(d, slice(None, -1)), axis_slice(d, slice(1, None))
            size = area[low][g.partial]+area[high][g.partial]
            if np.any(size <= 0.):
                raise ValueError("Missing paired aperture for cut-cell velocity")
            parts.append((q[low][g.partial]+q[high][g.partial])/size)
        return self.motion(np.column_stack(parts), wall_velocity)

    def _prescribed(self, near, wall, tangent):
        if self._relative is None:
            raise RuntimeError("Supply contact motion or face flux for this step")
        ids = self.cut_index[near]
        speed = np.einsum('ij,ij->i', self._relative[ids], tangent)
        raw = self.cos-speed/self.scale
        if not np.isfinite(raw).all():
            raise ValueError("Nonfinite contact angle response")
        cosine = np.clip(raw, *self.bounds)
        sine = np.sqrt(np.maximum(0., 1.-cosine*cosine))
        # Preserve the original static trigonometry at equilibrium.
        fixed = cosine == self.cos
        sine[fixed] = self.sin
        self._speed[ids] = speed
        self._angle[ids] = np.where(fixed, self.theta_deg, np.rad2deg(np.arccos(cosine)))
        self._limited[ids] = cosine != raw
        return cosine[:, None]*wall+sine[:, None]*tangent

    def _angle_stats(self, cells, measured):
        if not len(cells):
            return dict(max_angle_constraint_deg=0., limited_count=0)
        ids = self.cut_index[tuple(cells.T)]
        speed, target = self._speed[ids], self._angle[ids]
        return dict(max_angle_constraint_deg=float(np.max(abs(measured-target))),
                    min_speed_m_s=float(speed.min()), max_speed_m_s=float(speed.max()),
                    min_target_deg=float(target.min()), max_target_deg=float(target.max()),
                    limited_count=int(self._limited[ids].sum()))
