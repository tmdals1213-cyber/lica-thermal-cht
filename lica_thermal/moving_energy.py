"""Heat wrapper over the common conservative moving-material scalar operator.

The default positive-temperature guard, physical mass audit and paired exchange
are preserved. Shared assembly also supports k/omega with explicit source/sink
accounting; calling this wrapper alone does not enable turbulence.
"""
from .material_scalar import material_scalar_step


def phase_enthalpy_step(old_temperature, old_mass_kg, new_mass_kg, face_mass_kg,
                        cp_J_kgK, dt_s, *, exchange=None, power_W=None,
                        inflow_K=None, mass_relative_tolerance=2e-9, linear_solver=None):
    return material_scalar_step(old_temperature, old_mass_kg, new_mass_kg,
        face_mass_kg, cp_J_kgK, dt_s, exchange=exchange, power_W=power_W,
        inflow_K=inflow_K, mass_relative_tolerance=mass_relative_tolerance,
        linear_solver=linear_solver, strictly_positive=True)
