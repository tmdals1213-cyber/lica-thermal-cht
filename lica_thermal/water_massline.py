"""Optional single-stream, steady bulk model using LICA's mass projection.

Positive inlet flow, zero outlet gauge, constant circular area, uniform heat
per length. Cross-section velocity has a locally parabolic profile. No wall
temperature or viscosity profile is inferred from the bulk temperature.
"""
import numpy as np

from .water_cht import WaterLaw


def _inverse(law, h, inlet):
    """Invert the cp primitive at face or internal quadrature enthalpies."""
    lo, hi = law.bounds
    if not np.isfinite(h).all() or np.any(h < law.enthalpy(lo, inlet)) or np.any(
            h > law.enthalpy(hi, inlet)):
        raise ValueError('Required enthalpy outside liquid table')
    t = np.clip(inlet+h/law.properties(inlet)['cp_J_kgK'], lo, hi)
    for _ in range(12):
        residual = law.enthalpy(t, inlet)-h
        if np.max(abs(residual)) < 2.e-8:
            return t
        t = np.clip(t-residual/law.properties(t)['cp_J_kgK'], lo, hi)
    raise RuntimeError('Water enthalpy inversion failed')


def _loss(law, inlet, h, flux, dx, diameter, fixed_rho):
    # Each pressure difference spans a dual interval. Include both port halves.
    hc = (h[:-1]+h[1:])*.5
    hp = np.r_[h[0], hc, h[-1]]
    t = _inverse(law, np.r_[hp, .5*(hp[1:]+hp[:-1])], inlet)
    prop = law.properties(t)
    rho = prop['rho_kg_m3']
    if fixed_rho is not None:
        rho.fill(fixed_rho)
    mu = prop['mu_Pa_s'][len(hp):]
    ds = np.full(len(h), dx)
    ds[[0, -1]] *= .5
    drag = (32./diameter**2)*ds*mu*flux/rho[len(hp):]
    accel = (4./3.)*flux**2*np.diff(1./rho[:len(hp)])
    return drag, accel, ds, rho[1:len(hp)-1]


def heated_line(projection, *, cells, length_m, diameter_m, inlet_K, heat_W,
                mass_kg_s=None, inlet_m3_s=None, fixed_rho=None, law=None,
                pseudo_s=1.e-3, max_passes=4):
    """Use one flow control. fixed_rho overrides density everywhere, including ports.

    projection is a TransientMassProjection instance. There is no storage
    in this steady problem. pseudo_s scales the predictor and its correction.
    """
    if (mass_kg_s is None) == (inlet_m3_s is None):
        raise ValueError('Specify just one inlet control')
    control = mass_kg_s if mass_kg_s is not None else inlet_m3_s
    values = [length_m, diameter_m, inlet_K, pseudo_s, control]
    if fixed_rho is not None:
        values.append(fixed_rho)
    if (not all(isinstance(i, (int, np.integer)) and i > 0 for i in (cells, max_passes))
            or cells < 2 or not np.isfinite(values+[heat_W]).all() or min(values) <= 0.):
        raise ValueError('Invalid line inputs')
    law = WaterLaw() if law is None else law
    rho_in = float(law.properties(inlet_K)['rho_kg_m3']) if fixed_rho is None else fixed_rho
    target = control if mass_kg_s is not None else rho_in*control
    area = np.pi*diameter_m**2/4.
    g = target/area
    dx = length_m/cells
    side = np.array([0., np.sqrt(area)])
    edges = [np.linspace(0., length_m, cells+1), side, side]
    h = np.zeros(cells+1)
    grad = _loss(law, inlet_K, h, g, dx, diameter_m, fixed_rho)
    for iteration in range(1, max_passes+1):
        drag, accel, ds, rho_c = grad
        pred = g-pseudo_s*(drag+accel)/ds
        pred[0] = g
        faces = [pred[:, None, None], np.zeros((cells, 2, 1)), np.zeros((cells, 1, 2))]
        rho = rho_c[:, None, None]
        mass, p, info = projection.project(
            edges, faces, pseudo_s, rho, rho, fluid=np.ones_like(rho, bool),
            bc_kind=(0, 1, 0, 0, 0, 0), tolerance=1.e-12)
        mdot = area*mass[0][:, 0, 0]
        p = p[:, 0, 0]
        if (not np.isfinite(mdot).all() or not np.isfinite(p).all() or
                not all(np.all(f == 0.) for f in mass[1:])):
            raise RuntimeError('Invalid projection or side leakage')
        continuity = max(abs(np.diff(mdot)).max(), abs(mdot-target).max())/target
        if continuity > 1.e-10:
            raise RuntimeError('Mass projection failed conservation')
        # The pressure-corrected rates enter the enthalpy and momentum checks.
        h = np.linspace(0., heat_W, cells+1)/mdot
        temp = _inverse(law, h, inlet_K)
        enthalpy_W = mdot*law.enthalpy(temp, inlet_K)
        balance = np.diff(enthalpy_W)-heat_W/cells
        grad = _loss(law, inlet_K, h, mdot/area, dx, diameter_m, fixed_rho)
        dp = np.r_[drag[0]+accel[0], -np.diff(np.r_[p, 0.])]
        refreshed = grad[0]+grad[1]
        momentum = np.max(abs(dp-refreshed))/np.max(abs(refreshed))
        if momentum <= 1.e-9:
            break
    else:
        raise RuntimeError(f'Refreshed momentum residual {momentum:.6g} at iteration limit')
    # The inverse cp primitive allows 2e-8 J/kg at each face.
    floor_W = 5.e-8*target
    if (abs(balance).max() > 1.e-10*abs(heat_W)/cells+floor_W
            or abs(enthalpy_W[-1]-heat_W) > 1.e-10*abs(heat_W)+floor_W):
        raise RuntimeError('Enthalpy balance failed')
    props = law.properties(temp)
    rho_face = props['rho_kg_m3']
    if fixed_rho is not None:
        rho_face.fill(fixed_rho)
    return dict(temperature_K=temp, mass_kg_s=mdot, pressure_Pa=p,
                volume_m3_s=mdot/rho_face, rho_kg_m3=rho_face, energy_W=enthalpy_W,
                inlet_Pa=float(dp[0]+p[0]), friction_Pa=float(grad[0].sum()),
                acceleration_Pa=float(grad[1].sum()),
                Re=mdot*diameter_m/(area*props['mu_Pa_s']), passes=iteration,
                mass_residual=float(continuity), momentum_residual=float(momentum),
                max_cell_W=float(abs(balance).max()), projection=info)
