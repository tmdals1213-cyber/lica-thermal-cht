"""Planar heat-flux jump with prescribed and numerically coupled phase transfer."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from lica_thermal.film_heat import normal_resistance, FlatInterfaceHeat
from lica_thermal.vof_phase import AirWater, thermal_conductance, implicit_scalar
from lica_thermal.wet_surface import vapor_fraction
from . import film_thermal as ft


def _cell_means(f, s, yl, yg, ti, ql, qg, shape):
    # Integrate each phase independently in physical depth, from the floor up.
    wl, wg = f.rho_l*s.cp_l*np.diff(yl), f.rho_g*s.cp_g*np.diff(yg)
    tl = ti+ql*ft.DEPTH/s.k_l*(1.-.5*(yl[1:]+yl[:-1]))
    tg = ti-qg*ft.DEPTH/s.k_g*.5*(yg[1:]+yg[:-1])
    return np.broadcast_to(((wl*tl+wg*tg)/(wl+wg))[None, :, None], shape).copy()


def steady(kernel, n, offset, jump, heat=2600.):
    """Exact integrated layer temperatures for two different linear profiles."""
    g, a, yl, yg = ft.layers(kernel, n, offset)
    f = ft.FLUID
    s = AirWater(ft.RESERVOIR, .8, flat_film_conduction=True)
    ql, qg = heat, heat+jump
    ti = s.reservoir_K+qg*ft.DEPTH/s.k_g
    target = _cell_means(f, s, yl, yg, ti, ql, qg, g.shape)
    ref_y = float(vapor_fraction(ti, 1., s.pressure_Pa))
    ygas = ref_y+jump*ft.DEPTH/(s.latent*f.rho_g*s.diffusivity)
    area = g.dx[0]*g.dx[2]
    law = normal_resistance(g, a, s, f)
    j = law.last_wet
    zero = np.zeros_like(a)
    faces = [np.zeros_like(x) for x in g.areas]
    coeff = thermal_conductance(g, a, s, f, 1.)
    def measure(load, reconstruct):
        rhs = load.copy()
        rhs[:, 0, :] += area*ql
        t, out = implicit_scalar(zero, zero, zero, faces, coeff, 0., rhs, zero)
        t += s.reservoir_K
        estimate = reconstruct(t)
        yeq = vapor_fraction(estimate, 1., s.pressure_Pa)
        inferred = s.latent*f.rho_g*s.diffusivity*(ygas-yeq)/ft.DEPTH
        return dict(max_cell_error_K=float(np.max(abs(t-target))),
                    wet_bias_K=float(t[:, j, :].mean()-ti),
                    interface_bias_K=float(estimate.mean()-ti),
                    max_equilibrium_error=float(np.max(abs(yeq-ref_y))),
                    inferred_jump_W_m2=float(inferred.mean()),
                    max_jump_error_W_m2=float(np.max(abs(inferred-jump))),
                    heat_defect_W=float(out-rhs.sum()))
    source = zero.copy()
    source[:, j, :] = area*jump
    original = measure(source, lambda t: t[:, j, :])
    continuous = measure(source, law.interface_temperature)
    model = FlatInterfaceHeat(g, a, s, f)
    energy = source.sum(axis=1)
    resolved = measure(model.distribute(energy), lambda t: model.temperature(t, energy, 1.))
    exact_bias = float(law.interface_temperature(target).mean()-ti)
    return dict(continuous_bias_on_exact_cells_K=exact_bias, corrected=resolved,
                depth_over_dy=n+offset, liquid_W_m2=ql, gas_W_m2=qg,
                jump_W_m2=jump, reference_K=ti, reference_Y=ref_y,
                prescribed_Y=ygas, wet_cell=original, continuous=continuous)


def coupled(kernel, projection, offset, jump, enabled, dt=5.e-8):
    """A single exchange step. Exact initial slopes and imposed gas film driving."""
    g, a, yl, yg = ft.layers(kernel, 4, offset)
    f = ft.FLUID
    s = AirWater(ft.RESERVOIR, .8, flat_film_conduction=True, flat_film_jump=enabled)
    flow = ft.ClosedTwoPhase(g, projection, f, [0, 0, 0], sigma=ft.SIGMA,
                             wetting=ft.WettedFilm(g), scale_pressure_corrections=True)
    pc = ft.VentedPhaseChange(flow, s)
    ql, qg = ft.HEAT_FLUX, ft.HEAT_FLUX+jump
    ti = ft.RESERVOIR+qg*ft.DEPTH/s.k_g
    temp = _cell_means(f, s, yl, yg, ti, ql, qg, g.shape)
    # Keep the solver's existing half-cell vapor resistance fixed.
    vapor = vapor_fraction(ti, 1., s.pressure_Pa)+jump*(.5*g.dx[1])/(s.latent*f.rho_g*s.diffusivity)
    state = ft.ThermoState(a, flow.zeros(), flow.zeros(), temp, np.full_like(a, vapor))
    power = np.zeros_like(a)
    power[:, 0, :] = ql*g.dx[0]*g.dx[2]
    end, _, rec = pc.advance(state, dt, step=0, external_W=power)
    audit = ft.local_balance(pc, state, end, dt, step=0, external_W=power)
    return dict(depth_over_dy=4+offset, initial_jump_W_m2=jump, enabled=enabled, dt_s=dt,
                initial_interface_K=ti, min_interface_K=rec.get('min_interface_K'),
                max_interface_K=rec.get('max_interface_K'), iterations=rec['iterations'],
                face_count=rec['face_count'], transfer_kg=rec['transfer_kg'],
                step_jump_W_m2=rec['latent_J']/(dt*g.dx[0]*g.dx[2]*g.shape[0]*g.shape[2]),
                sensible_defect_J=float(np.max(abs(audit['sensible_J']))),
                latent_sum_defect_J=float(abs(audit['latent_source_J'].sum()-rec['latent_J'])),
                vapor_defect_kg=float(np.max(abs(audit['vapor_kg']))),
                volume_defect=rec['volume_source_residual'])


def fixed_humidity(kernel, n, offset, heat, rh):
    """Solve two stationary film laws at the same remote vapor mass fraction."""
    from scipy.optimize import brentq
    s = AirWater(ft.RESERVOIR, rh)
    remote = vapor_fraction(s.reservoir_K, rh, s.pressure_Pa)
    conductance = s.latent*ft.FLUID.rho_g*s.diffusivity/ft.DEPTH
    def root(temperature):
        def residual(j):
            return j-conductance*(remote-vapor_fraction(temperature(j), 1., s.pressure_Pa))
        return float(brentq(residual, -2900., 2900., xtol=1.e-11))
    def exact(j):
        return ft.RESERVOIR+(heat+j)*ft.DEPTH/s.k_g
    reference = root(exact)
    table = dict(depth_over_dy=n+offset, lower_flux_W_m2=heat, relative_humidity=rh,
                 reference_K=exact(reference), reference_W_m2=reference)
    # With fixed geometry and properties the conduction solve is affine
    # in the latent load. Two independent FV solves determine its slope.
    zero = steady(kernel, n, offset, 0., heat)
    span = steady(kernel, n, offset, 1200., heat)
    for key in ('wet_cell', 'continuous', 'corrected'):
        intercept = zero['reference_K']+zero[key]['interface_bias_K']
        slope = (span['reference_K']+span[key]['interface_bias_K']-intercept)/1200.
        estimate = root(lambda j: intercept+slope*j)
        table[key] = dict(jump_W_m2=estimate, interface_K=intercept+slope*estimate,
                          error_W_m2=estimate-reference)
    return table


def reference(kernel, projection):
    fixed = [steady(kernel, n, offset, jump) for n in (2, 4, 8)
             for offset in (0., .05, .25, .75, .95)
             for jump in (-1200., 0., 10., 1200.)]
    roots = [fixed_humidity(kernel, 4, offset, heat, rh)
             for offset in (0., .25, .95) for heat, rh in ((-1600., .95), (2600., .8))]
    probes = []
    for offset in (0., .05, .25, .75, .95):
        for jump in (-1200., 10., 1200.):
            for enabled in (False, True):
                try:
                    r = coupled(kernel, projection, offset, jump, enabled)
                    probes.append(dict(state='accepted', **r))
                except ValueError as exc:
                    if (enabled or offset != 0. or jump != 10. or
                            str(exc) != 'Flat-film transport needs a planar floor and level liquid surface'):
                        raise
                    probes.append(dict(state='rejected', depth_over_dy=4., initial_jump_W_m2=jump,
                                       dt_s=5.e-8, enabled=False, reason=str(exc)))
    time = [coupled(kernel, projection, offset, 10., True, dt) for offset in (.001, .05, .25)
            for dt in (1.e-7, 5.e-8, 2.5e-8, 1.25e-8)]
    files = ['lica_thermal/'+s+'.py' for s in
             ('film_heat', 'vof_film', 'vof_phase', 'vof_flow', 'phase_balance', 'wet_surface')]
    files += ['tools/vof_checks/'+s+'.py' for s in
              ('film_thermal', 'film_jump', 'test_film_jump', 'wetting', 'two_phase')]
    return dict(scope='Stationary planar heat jump and separate finite one-step controls.',
                phase_depth_m=ft.DEPTH, reservoir_K=ft.RESERVOIR, fixed=fixed,
                fixed_humidity=roots, steps=probes, step_sensitivity=time,
                source_sha256={p: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in files})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    data = json.dumps(reference(ft.PLIC('build/plic_002', 2),
                                ft.MovingMassProjection('build/moving_mass_002')),
                      allow_nan=False, indent=2)
    if args.out:
        args.out.parent.mkdir(exist_ok=True, parents=True)
        with args.out.open('x', encoding='utf8', newline='\n') as f:
            f.write(data+'\n')
    else:
        print(data)
