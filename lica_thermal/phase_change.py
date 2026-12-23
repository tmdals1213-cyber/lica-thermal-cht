"""Shared signed phase-change budget for wet walls and VOF verification.

Positive dm is gas -> liquid. Volumes here are extensive, not fractions of
the full Cartesian cell. A pressure implementation must apply either the
mixture storage change OR an equivalent divergence target, never both.
"""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Transfer:
    liquid_kg: np.ndarray
    gas_kg: np.ndarray
    liquid_m3: np.ndarray
    gas_m3: np.ndarray
    latent_J: np.ndarray

    @property
    def expansion_m3(self):
        return self.liquid_m3+self.gas_m3


def phase_transfer(to_liquid_kg_s, dt_s, rho_l, rho_g, hfg_J_kg):
    rate = np.asarray(to_liquid_kg_s, dtype=float)
    if (not np.isfinite(rate).all() or
            not np.isfinite([dt_s,rho_l,rho_g,hfg_J_kg]).all() or
            min(dt_s,rho_l,rho_g,hfg_J_kg)<=0 or rho_l<=rho_g):
        raise ValueError('Positive SI properties and liquid denser than gas required')
    dm = rate*dt_s
    return Transfer(dm,-dm,dm/rho_l,-dm/rho_g,hfg_J_kg*dm)


def advance_flat_front(z_faces_m, initial_height_m, cross_section_m2, transfer):
    """Exact geometric VOF update for one planar front in a straight duct.

    Liquid occupies z<height, has zero bulk velocity, and gas vents through
    the far end. Constant cross-section, no bulk liquid advection. Sub-cell
    clipping is geometric intersection; a domain overflow is an error.
    """
    z = np.asarray(z_faces_m, dtype=float)
    area = np.asarray(cross_section_m2, dtype=float)
    if (z.ndim!=1 or z.size<2 or not np.isfinite(z).all() or np.any(np.diff(z)<=0)
        or area.ndim!=2 or not np.isfinite(area).all() or np.any(area<0) or area.sum()<=0):
        raise ValueError('Invalid z-faces or available aperture')
    h = float(initial_height_m)
    h1 = h+float(np.sum(transfer.liquid_m3))/area.sum()
    if not (z[0]<h<z[-1] and z[0]<h1<z[-1]):
        raise ValueError('Front left the duct or exhausted its liquid')
    occupied = area[...,None]*np.diff(z)
    def alpha(level):
        overlap = np.maximum(0., np.minimum(level,z[1:])-z[:-1])
        return np.where(occupied>0,overlap/np.diff(z),0.)
    return h1, occupied, alpha(h), alpha(h1)
