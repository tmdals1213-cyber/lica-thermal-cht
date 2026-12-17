"""SST-2003m closure API. Not yet a RANS flow solver or native LICA hook."""
from pathlib import Path
import ctypes as ct
import json
import os
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FIELDS = ('nu_t', 'F1', 'F2', 'sigma_k', 'sigma_omega', 'beta', 'gamma',
          'production_k', 'production_omega', 'destruction_k', 'destruction_omega',
          'cross_omega', 'alpha_t', 'strain')


class SST2003m:
    def __init__(self):
        receipt = json.loads((ROOT/'build/sst2003m_build.json').read_text())
        if os.name == 'nt':
            self.runtime = os.add_dll_directory(receipt['runtime_dir'])
        path = ROOT/'build'/('sst2003m_core.dll' if os.name == 'nt' else 'libsst2003m_core.so')
        self.library = ct.CDLL(str(path))
        fp = np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags='C_CONTIGUOUS')
        self.library.sst2003m_evaluate.argtypes = [ct.c_int] + [fp]*9 + [ct.POINTER(ct.c_int)]
        self.library.sst2003m_evaluate.restype = None

    def evaluate(self, k, omega, distance, grad_u, *, rho=1., nu=1e-5, gradk_dot_gradw=0., pr_t=.9):
        gradients = np.asarray(grad_u, dtype=np.float64)
        if gradients.ndim == 2:
            gradients = gradients[None, :, :]
        if gradients.ndim != 3 or gradients.shape[1:] != (3, 3) or not len(gradients):
            raise ValueError('grad_u requires (n,3,3) velocity gradients in 1/s')
        n = len(gradients)
        def vector(value):
            return np.array(np.broadcast_to(value, (n,)), dtype=np.float64, order='C')
        packed_gradient = np.asfortranarray(np.moveaxis(gradients, 0, 2)).ravel(order='F')
        output = np.empty((n, len(FIELDS)), dtype=np.float64)
        info = ct.c_int()
        self.library.sst2003m_evaluate(n, vector(rho), vector(nu), vector(k), vector(omega),
            vector(distance), packed_gradient, vector(gradk_dot_gradw), vector(pr_t),
            output.ravel(), ct.byref(info))
        if info.value:
            raise ValueError(f'SST input/nonfinite result rejected at 1-based cell {info.value}')
        return {key: output[:, i] for i, key in enumerate(FIELDS)}


def wall_omega(nu_m2_s, first_cell_wall_distance_m):
    """Wall-resolved SST boundary value, not a wall function or cell-centre value."""
    if nu_m2_s <= 0 or first_cell_wall_distance_m <= 0:
        raise ValueError('Positive viscosity and actual wall distance required')
    return 60*nu_m2_s/(.075*first_cell_wall_distance_m**2)
