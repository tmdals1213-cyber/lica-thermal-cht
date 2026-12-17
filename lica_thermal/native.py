from pathlib import Path
import ctypes as ct
import os
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


class NativeThermal:
    def __init__(self, library=None, runtime_dir=None):
        if os.name == "nt" and runtime_dir:
            self.runtime = os.add_dll_directory(str(runtime_dir))
        path = Path(library or ROOT / "build" / ("thermal_core.dll" if os.name == "nt" else "libthermal_core.so"))
        self.lib = ct.CDLL(str(path.resolve()))
        ip = np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags="C_CONTIGUOUS")
        fp = np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags="C_CONTIGUOUS")
        self.lib.thermal_be.argtypes = [ct.c_int, ct.c_int, ip, ip, fp, fp, fp, fp,
                                      ct.c_double, fp, ct.c_double, ct.c_int,
                                      ct.POINTER(ct.c_int), ct.POINTER(ct.c_double), ct.POINTER(ct.c_int)]
        self.lib.thermal_be.restype = None

    def step(self, model, temp, power, dt, tolerance=1e-11, max_iterations=5000):
        result = np.array(temp, dtype=np.float64, order="C", copy=True).ravel()
        power = np.ascontiguousarray(power, dtype=np.float64)
        it, residual, info = ct.c_int(), ct.c_double(), ct.c_int()
        self.lib.thermal_be(result.size, model.g.size, model.row, model.col, model.g,
                            model.capacity, model.bcdiag, power, float(dt), result,
                            tolerance, max_iterations, ct.byref(it), ct.byref(residual), ct.byref(info))
        if info.value:
            raise RuntimeError(f"Thermal solve rejected: code={info.value}, residual={residual.value:g}")
        if not np.isfinite(result).all() or result.min() <= 0:
            raise RuntimeError("Nonfinite or nonpositive absolute temperature")
        return result, {"iterations": it.value, "relative_linear_residual": residual.value}
