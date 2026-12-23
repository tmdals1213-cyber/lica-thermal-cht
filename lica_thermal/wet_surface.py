"""Prescribed-temperature liquid reservoirs; dilute diffusion into moist air.

The latent heat is a signed boundary load for a thermostat or a future energy
solver. There is no gas-energy, film drainage, freezing or Stefan-flow solve.
"""
import numpy as np
from .species import Wall


def saturation_pa(temperature_K):
    """IAPWS SR1-86(1992) Eq. 1, liquid-vapor saturation pressure."""
    t = np.asarray(temperature_K, float)
    if not np.isfinite(t).all() or np.any(t < 273.16) or np.any(t > 647.096):
        raise ValueError("Liquid-vapor saturation requires 273.16 to 647.096 K")
    x = 1-t/647.096
    a = [-7.85951783, 1.84408259, -11.7866497, 22.6807411, -15.9618719, 1.80122502]
    return 22.064e6*np.exp(647.096/t*sum(c*x**b for c, b in zip(a, [1, 1.5, 3, 3.5, 4, 7.5])))


def vapor_fraction(temperature_K, rel_humidity, pressure_Pa=101325.):
    """RH as fraction (0 to 1); ideal dry air + water vapor; total absolute pressure."""
    rh, p = np.asarray(rel_humidity, float), np.asarray(pressure_Pa, float)
    if not np.isfinite(rh).all() or np.any(rh < 0) or np.any(rh > 1):
        raise ValueError("Invalid relative humidity")
    pv = rh*saturation_pa(temperature_K)
    if not np.isfinite(p).all() or np.any(p <= pv):
        raise ValueError("Absolute pressure must exceed vapor partial pressure")
    return .621945*pv/(p-(1-.621945)*pv)


def wet_wall(cells, area_m2, distance_m, rho_D, temperature_K, pressure_Pa=101325.):
    """Mass conductance for permanently wet surfaces; Y_eq = Y_sat(T_wall)."""
    area, length, gamma, eq = np.broadcast_arrays(
        area_m2, distance_m, rho_D, vapor_fraction(temperature_K, 1., pressure_Pa))
    if (np.shape(cells) != area.shape or np.any(area <= 0) or np.any(length <= 0)
            or np.any(gamma <= 0) or not np.isfinite([area, length, gamma]).all()):
        raise ValueError("Invalid facet geometry or diffusion coefficient")
    return Wall(np.asarray(cells), gamma*area/length, eq)


def latent_load_W(to_wall_kg_s, hfg_J_kg=2.45e6):
    """Positive heats the wall during condensation. User supplies latent heat."""
    if not np.isfinite(hfg_J_kg) or hfg_J_kg <= 0:
        raise ValueError("Invalid latent heat")
    return np.asarray(to_wall_kg_s)*hfg_J_kg


def wet_interface(t_bulk_K, rh_bulk, t_back_K, backing_W_K,
                  vapor_kg_s, sensible_W_K, *, pressure_Pa=101325., hfg_J_kg=2.45e6):
    """Isothermal liquid film on a solid of known total conductance.

    vapor_kg_s and sensible_W_K are total linear responses to unit mass
    fraction and temperature differences, respectively, computed with the
    same inlet/baffle geometry and constant gas properties. The scalar root
    couples gas conduction, liquid latent load and solid conduction.
    """
    from scipy.optimize import brentq
    params = (t_bulk_K, t_back_K, backing_W_K, vapor_kg_s, sensible_W_K, hfg_J_kg)
    if not np.isfinite(params).all() or min(params) <= 0:
        raise ValueError("Bad wet interface parameters")
    y_bulk = vapor_fraction(t_bulk_K, rh_bulk, pressure_Pa)
    def rates(t):
        mdot = vapor_kg_s*(y_bulk-vapor_fraction(t, 1., pressure_Pa))
        sensible = sensible_W_K*(t_bulk_K-t)
        return mdot, sensible, hfg_J_kg*mdot, backing_W_K*(t-t_back_K)
    def residual(t):
        _, sensible, latent, solid = rates(t)
        return solid-sensible-latent
    # Above both boundary temperatures, all three fluxes act to cool the
    # surface. Below the triple point a liquid-only model is not applicable.
    t = brentq(residual, 273.16, max(t_bulk_K, t_back_K), xtol=1.e-12)
    m, sensible, latent, solid = rates(t)
    return dict(surface_K=float(t), to_liquid_kg_s=float(m), sensible_W=float(sensible),
                latent_W=float(latent), to_solid_W=float(solid),
                energy_defect_W=float(residual(t)))
