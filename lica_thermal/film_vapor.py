"""Normal vapor diffusion in a sharp, level film under a high-y vent."""
import numpy as np

from .vof_film import flat_layer_depths


def vapor_paths(g, alpha, area, front):
    """Return mixed-cell gaps, face gaps (m) and vertical area/distance (m).

    A mixed cell stores gas mass fraction at the centroid of the gas part.
    Even a very short gas column shares the full top face with the gas above.
    Preserve face ownership in the switching band. There the receiver is
    the upper cell, so its centroid can lie beyond a residual gas strip.
    """
    _, depth = flat_layer_depths(g, alpha)
    if np.any(front.axis != 1) or np.any(front.sign != 1):
        raise ValueError("Expected upward horizontal vapor exchange faces")
    if np.any((area > 0.) & (depth <= 0.)):
        raise ValueError("Interfacial vapor exchange needs gas storage")
    # A finite denominator for zero-area cells keeps their transfer zero.
    gap = np.where(area > 0., .5*depth, .5*g.dx[1])
    face_gap = depth.flat[front.l] + .5*depth.flat[front.r]
    if np.any(face_gap <= 0.):
        raise ValueError("Invalid face-to-gas distance")
    low, high = depth[:, :-1, :], depth[:, 1:, :]
    connected = (low > 0.) & (high > 0.)
    faces = g.areas[1]
    inner = faces[:, 1:-1, :]
    if np.any(connected & (abs(inner/(g.dx[0]*g.dx[2])-1.) > 1.e-12)):
        raise ValueError("Expected full horizontal gas faces")
    normal = np.zeros_like(faces)
    np.divide(2.*inner, low+high, where=connected, out=normal[:, 1:-1, :])
    normal[:, -1, :] = 2.*faces[:, -1, :]/depth[:, -1, :]
    return gap, face_gap, normal


def transfer_weight(previous, residual):
    """A bounded scalar Aitken step for the coupled transfer residual."""
    if previous is None:
        return .25
    old, weight = previous
    delta = residual-old
    denom = np.dot(delta, delta)
    if denom == 0.:
        return weight
    trial = -weight*np.dot(old, delta)/denom
    return float(np.clip(trial if trial > 0. else .5*weight, .01, 1.))
