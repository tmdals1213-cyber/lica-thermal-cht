"""Opt-in pressure-controlled operating point of a heated laminar line."""
import numpy as np
from scipy.optimize import brentq

from .water_cht import WaterLaw
from .water_massline import heated_line


class UnbracketedPressure(ValueError):
    """The two endpoint residuals do not isolate a pressure crossing."""


def pressure_line(projection, *, pressure_drop_Pa, bracket_kg_s, cells, length_m,
                  diameter_m, inlet_K, heat_W, fixed_rho=None, law=None,
                  pseudo_s=1.e-3, max_passes=4, max_iter=60):
    """Return one steady solution in a user-supplied positive flow bracket.

    The ports impose a static pressure difference, with zero outlet gauge.
    Each trial uses the native mass correction with a trial inlet mass rate.
    Isolate each candidate branch separately. Equal endpoint signs cannot
    rule out interior pairs or tangent roots. No stability inference.
    """
    bounds = np.asarray(bracket_kg_s, dtype=float)
    if (bounds.shape != (2,) or not np.isfinite(bounds).all()
            or not 0. < bounds[0] < bounds[1]):
        raise ValueError('Expected an increasing positive mass bracket in kg/s')
    if (not np.isfinite([pressure_drop_Pa, heat_W, inlet_K]).all()
            or pressure_drop_Pa <= 0. or not isinstance(max_iter, (int, np.integer))
            or max_iter < 1):
        raise ValueError('Positive pressure drop and iteration limit required')
    law = WaterLaw() if law is None else law
    # The smallest positive mass rate requires the largest enthalpy excursion.
    # Do not clip the outlet to a table edge to manufacture a root.
    dh = heat_W / bounds[0]
    limits = law.enthalpy(law.bounds, inlet_K)
    if not limits[0] <= dh <= limits[1]:
        raise ValueError('Mass bracket leaves liquid enthalpy table')

    samples = []
    last = None

    def residual(m):
        nonlocal last
        last = heated_line(projection, mass_kg_s=m, cells=cells, length_m=length_m,
                           diameter_m=diameter_m, inlet_K=inlet_K, heat_W=heat_W,
                           law=law, fixed_rho=fixed_rho, pseudo_s=pseudo_s,
                           max_passes=max_passes)
        delta = last['inlet_Pa'] - pressure_drop_Pa
        if not np.isfinite(delta):
            raise RuntimeError('Nonfinite trial pressure')
        samples.append((float(m), float(delta)))
        return delta

    lo, hi = bounds
    flo, fhi = residual(lo), residual(hi)
    if flo == 0.:
        root = lo
    elif fhi == 0.:
        root = hi
    elif np.signbit(flo) == np.signbit(fhi):
        raise UnbracketedPressure(
            f'No endpoint sign change ({flo:.8g}, {fhi:.8g} Pa). '
            'Subdivide the mass interval to test for multiple roots.')
    else:
        # Non-dimensionalize by the upper trial rate for small SI mass rates.
        def scaled(x):
            if x == lo / hi:
                return flo
            if x == 1.:
                return fhi
            return residual(x * hi)

        root = hi * brentq(scaled, lo / hi, 1., xtol=1.e-15,
                           rtol=2.e-13, maxiter=max_iter)
    delta = residual(root)
    if abs(delta) > 1.e-10 * pressure_drop_Pa:
        raise RuntimeError('Unresolved static pressure difference')
    last.update(target_Pa=float(pressure_drop_Pa), pressure_error_Pa=float(delta),
                flow_kg_s=float(root), evaluations=len(samples),
                pressure_trials=np.asarray(samples))
    return last
