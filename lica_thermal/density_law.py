"""Prescribed single-phase density at a specified thermodynamic pressure."""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class DensityTable:
    """Piecewise linear rho(T) in SI units. Extrapolation is forbidden.

    Provide one isobar for one fluid. Density need not be monotone.
    Viscosity, thermal conductivity and specific heat are separate inputs.
    """
    temperature_K: tuple
    density_kg_m3: tuple
    pressure_Pa: float

    def __post_init__(self):
        t=np.asarray(self.temperature_K,dtype=float)
        d=np.asarray(self.density_kg_m3,dtype=float)
        p=float(self.pressure_Pa)
        if (t.ndim!=1 or t.size<2 or t.shape!=d.shape or not np.isfinite(p) or p<=0.
                or not np.isfinite([t,d]).all() or np.any(t<=0.) or np.any(d<=0.)
                or np.any(np.diff(t)<=0.)):
            raise ValueError('Expected positive isobaric density data in ascending temperature order')
        object.__setattr__(self,'temperature_K',tuple(t.tolist()))
        object.__setattr__(self,'density_kg_m3',tuple(d.tolist()))
        object.__setattr__(self,'pressure_Pa',p)

    def __call__(self,temperature_K):
        t=np.asarray(temperature_K,dtype=float)
        lo,hi=self.temperature_K[0],self.temperature_K[-1]
        if not np.isfinite(t).all() or np.any(t<lo) or np.any(t>hi):
            raise ValueError(f'Fluid temperature outside density table [{lo}, {hi}] K')
        return np.interp(t,self.temperature_K,self.density_kg_m3)
