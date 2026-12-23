"""Opt-in variable surface tension on LICA's cut-cell VOF/MAC grid.

The liquid-side constitutive law is evaluated on the accepted scalar fields
for this trial. The interface is held fixed during the momentum update.
Units: N/m for sigma, Pa for surface gradients, N for integrated loads.
"""
from dataclasses import dataclass
import numpy as np

from .vof import axis_slice as sl, youngs
from .vof_flow import interior
from .vof_phase import FaceFront, PhaseStepLimit, _plic_area
from .vof_surface import capillary_limit
from .vof_wetting import unit


@dataclass(frozen=True)
class SurfaceLaw:
    """Linear sensitivity about flow.sigma. Coefficients must be supplied in SI."""
    reference_K: float
    d_sigma_dT: float
    d_sigma_dw: float = 0.
    reference_w: float = 0.

    def __post_init__(self):
        values = np.asarray([self.reference_K, self.d_sigma_dT,
                             self.d_sigma_dw, self.reference_w], dtype=float)
        if (values.shape != (4,) or not np.isfinite(values).all()
                or self.reference_K <= 0 or not 0 <= self.reference_w <= 1):
            raise ValueError("Invalid surface tension law")

    def field(self, flow, alpha, temperature_K, solute_fraction=None):
        if flow.sigma <= 0:
            raise ValueError("Positive reference surface tension required")
        g = flow.grid
        wet = (alpha > 1.e-7) & g.active
        t = np.asarray(temperature_K, dtype=float)
        if t.shape != g.shape or not np.isfinite(t[wet]).all() or np.any(t[wet] <= 0):
            raise ValueError("Expected positive liquid temperatures")
        sigma = np.full(g.shape, flow.sigma, dtype=float)
        sigma[wet] += self.d_sigma_dT * (t[wet] - self.reference_K)
        if self.d_sigma_dw:
            if solute_fraction is None:
                raise ValueError("Solutal stress requires a liquid solute fraction")
            w = np.asarray(solute_fraction, dtype=float)
            if (w.shape != g.shape or not np.isfinite(w[wet]).all()
                    or np.any(w[wet] < 0) or np.any(w[wet] > 1)):
                raise ValueError("Invalid liquid solute fraction")
            sigma[wet] += self.d_sigma_dw * (w[wet] - self.reference_w)
        if not np.isfinite(sigma).all() or sigma.min() <= 0:
            raise ValueError("Surface tension outside the positive linear-law range")
        return sigma, wet


def liquid_gradient(g, sigma, wet):
    """Centered or one-sided differences, with no dry or blocked neighbours."""
    grad = np.zeros(g.shape + (3,))
    supported = np.zeros_like(grad, dtype=bool)
    for d in range(3):
        lo, hi = sl(d, slice(None, -1)), sl(d, slice(1, None))
        keep = wet[lo] & wet[hi] & (g.areas[d][interior(d)] > 0)
        slope = np.where(keep, np.diff(sigma, axis=d) / g.dx[d], 0.)
        count = np.zeros(g.shape, dtype=np.int8)
        value = grad[..., d]
        for where in (lo, hi):
            value[where] += slope
            count[where] += keep
        value[count == 2] *= .5
        supported[..., d] = count > 0
    return grad, supported


def _spread(flow, cell):
    """Distribute an integrated component over adjacent free MAC faces.

    Renormalize by open area. A component with no free face is held by the
    wall and reported separately. Do not send it through a closed aperture.
    """
    result = flow.zeros()
    held = np.zeros(3)
    for d, f in enumerate(result):
        lo, hi = sl(d, slice(None, -1)), sl(d, slice(1, None))
        area = np.where(flow.free[d], flow.grid.areas[d], 0.)
        total = area[lo] + area[hi]
        load = cell[..., d]
        held[d] = load[total == 0].sum()
        for where in (lo, hi):
            fraction = np.divide(area[where], total, out=np.zeros_like(total), where=total > 0)
            f[where] += load * fraction
    return result, held


def _face_tension(g, sigma, wet, grad):
    """Extend from liquid centers to MAC faces, without sampling gas values."""
    values = []
    for d, h in enumerate(g.dx):
        lo, hi = sl(d, slice(None, -1)), sl(d, slice(1, None))
        left, right = sigma[lo], sigma[hi]
        face = .5 * (left + right)
        open_face = g.areas[d][interior(d)] > 0
        for inside, outside, sign in ((lo, hi, 1.), (hi, lo, -1.)):
            mask = open_face & wet[inside] & ~wet[outside]
            face[mask] = (sigma[inside][mask]
                          + sign * .5 * h * grad[..., d][inside][mask])
            if np.any(face[mask] <= 0):
                raise ValueError("Nonpositive extrapolated surface tension")
        # Dry and closed faces do not carry a capillary load.
        face[~(open_face & (wet[lo] | wet[hi]))] = 0.
        values.append(face)
    return values


@dataclass
class InterfaceLoad:
    face_sigma: list
    tangent_N: list
    stats: dict

    def pressure_jump(self, kappa):
        """Use the same staggered locations for tension and curvature."""
        return [s * k for s, k in zip(self.face_sigma, kappa)]


def resolve(flow, alpha, temperature_K, solute_fraction, law, dt):
    """Project liquid-side gradients onto PLIC planes and aligned phase faces."""
    g = flow.grid
    sigma, wet = law.field(flow, alpha, temperature_K, solute_fraction)
    high = float(sigma[wet].max()) if wet.any() else flow.sigma
    low = float(sigma[wet].min()) if wet.any() else flow.sigma
    grad, supported = liquid_gradient(g, sigma, wet)
    face_sigma = _face_tension(g, sigma, wet, grad)
    for face in face_sigma:
        if not np.isfinite(face).all() or np.any(face < 0):
            raise ValueError("Invalid extrapolated surface tension")
        high = max(high, float(face.max(initial=0.)))
        low = min(low, float(face.min(initial=low, where=face > 0)))
    if dt > capillary_limit(g, flow.phases, high):
        raise PhaseStepLimit("Variable surface tension requires a smaller capillary step")
    front = FaceFront(g, alpha)
    area = _plic_area(flow, alpha, front.owned)
    mixed = area > 0.
    cell = np.zeros_like(grad)
    active = mixed.copy()
    peak = normal_error = 0.
    if mixed.any():
        directions = youngs(alpha, g.eps)
        if flow.wetting is not None:
            flow.wetting.orient(alpha, directions, mixed)
        n = unit(directions[mixed] / g.dx)
        v = grad[mixed]
        tangent = v - n * np.sum(n * v, axis=1, keepdims=True)
        normal_error = float(np.abs(np.sum(n*tangent, axis=1)).max())
        peak = float(np.linalg.norm(tangent, axis=1).max())
        cell[mixed] = tangent * area[mixed, None]
    if front.l.size:
        # FaceFront stores gas-side phase conversion, but surface stress
        # uses the liquid owner's gradient. Each aligned face contributes once.
        v = grad.reshape(-1, 3)[front.l].copy()
        v[np.arange(len(v)), front.axis] = 0.
        np.add.at(cell.reshape(-1, 3), front.l, v * front.area[:, None])
        active.flat[front.l] = True
        peak = max(peak, float(np.linalg.norm(v, axis=1).max()))
    faces, held = _spread(flow, cell)
    total = cell.sum(axis=(0, 1, 2))
    error = np.array([f.sum() for f in faces]) + held - total
    scale = float(np.abs(cell).sum())
    if np.max(abs(error)) > 1.e-10 * scale:
        raise RuntimeError("Marangoni force transfer failed")
    stats = dict(sigma_min_N_m=low, sigma_max_N_m=high,
                 marangoni_force_N=total.tolist(), marangoni_held_N=held.tolist(),
                 marangoni_spread_error_N=float(np.max(abs(error))),
                 marangoni_tangent_peak_Pa=peak, marangoni_normal_error_Pa=normal_error,
                 marangoni_area_m2=float(area.sum()+front.area.sum()),
                 marangoni_incomplete_gradient_cells=int(np.count_nonzero(
                     active & ~supported.all(axis=-1))))
    return InterfaceLoad(face_sigma, faces, stats)
