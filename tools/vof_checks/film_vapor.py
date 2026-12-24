"""Gas centroid, switching band and startup diffusion above a flat film."""
import argparse
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from lica_thermal import vof_phase as vp
from lica_thermal.film_heat import FlatInterfaceHeat
from lica_thermal.vof_film import FilmPlanarityError, level_metrics
from lica_thermal.vof_flow import peak
from lica_thermal.film_vapor import vapor_paths
from lica_thermal.wet_surface import vapor_fraction
from . import film_thermal as ft
from .film_jump import _cell_means


END = 1.e-7
OFFSETS = (0., .000099, .000101, .001, .05, .25, .999)


def slab_flux_ratio(fo, steps=None):
    """Time-mean influx relative to steady diffusion, initially uniform gas."""
    if not np.isfinite(fo) or fo <= 0.:
        raise ValueError('Positive Fourier number required')
    # Sum integrated modes. Remove the infinite constant tail analytically.
    cutoff = 42. if steps is None else steps*np.expm1(42./steps)
    n = int(np.ceil(np.sqrt(cutoff/fo)/np.pi))
    lam = (np.pi*np.arange(1, n+1, dtype=float))**2
    decay = np.exp(-lam*fo) if steps is None else (1.+lam*fo/steps)**(-steps)
    return 1.+(1./3.-np.sum(2.*decay/lam))/fo


def scalar(kernel, projection, n, offset, enabled, *, duration=None, steps=1):
    """Fixed phase volumes with two prescribed vapor fractions and no flow."""
    g, a, _, yg = ft.layers(kernel, n, offset)
    fluid, s = ft.FLUID, vp.AirWater(ft.RESERVOIR, .8)
    flow = ft.ClosedTwoPhase(g, projection, fluid, [0, 0, 0], sigma=ft.SIGMA,
                             wetting=ft.WettedFilm(g))
    face = vp.FaceFront(g, a)
    area = vp._plic_area(flow, a, face.owned)
    dt = 1. if duration is None else duration/steps
    factor = dt*fluid.rho_g*s.diffusivity
    links = vp.links(g, 1.-a)
    diff = [factor*v/h for v, h in zip(links, g.dx)]
    diff[1][:, -1, :] *= 2.
    gap, face_gap = .5*g.dx.min(), face.gap
    if enabled:
        gap, face_gap, normal = vapor_paths(g, a, area, face)
        diff[1] = factor*normal
    sink = factor*(area/gap+face.scatter(face.area/face_gap))
    zero = np.zeros_like(a)
    store = zero if duration is None else fluid.rho_g*(1.-a)*g.vol
    lo, hi = .02, .021
    y = np.full_like(a, hi)
    mass = 0.
    max_defect = 0.
    for _ in range(steps):
        old = y
        y, out = vp.implicit_scalar(old, store, store, flow.zeros(), diff, hi, sink*lo, sink)
        dm = (sink*(y-lo)).sum()
        mass += dm
        max_defect = max(max_defect, abs(np.sum(store*(y-old))+out+dm))
    cross = g.dx[0]*g.dx[2]*g.shape[0]*g.shape[2]
    scale = factor*steps*cross*(hi-lo)/ft.DEPTH
    reference = 1. if duration is None else slab_flux_ratio(s.diffusivity*duration/ft.DEPTH**2)
    result = dict(depth_over_dy=n+offset, centroid=enabled, steps=steps, end_s=duration,
                  exact_over_steady=reference, measured_over_steady=float(mass/scale),
                  relative_error=float(mass/scale/reference-1.), max_defect_kg=float(max_defect))
    if duration is None:
        exact = lo+(hi-lo)*.5*(yg[1:]+yg[:-1])
        result['max_gas_Y_error'] = float(np.max(abs(y-exact[None, :, None])[a < 1.]))
    else:
        be = slab_flux_ratio(s.diffusivity*duration/ft.DEPTH**2, steps)
        result.update(implicit_time_over_steady=be, spatial_relative_error=float(mass/scale/be-1.))
    return result


def alpha_replay(pc, old, end, step, dt):
    """Diagnostic for cancellation in the former liquid-volume temperature estimate."""
    g, flow, s = pc.g, pc.flow, pc.prop
    adv, _, _ = flow.transport(old.alpha, flow.flux(old.solenoidal), dt, step)
    face = vp.FaceFront(g, adv)
    area = vp._plic_area(flow, adv, face.owned)
    gap, face_gap, _ = vapor_paths(g, adv, area, face)
    heat = FlatInterfaceHeat(g, adv, s, pc.fluid)
    energy = pc.fluid.rho_l*s.latent*((end.alpha-adv)*g.vol).sum(axis=1)
    temp = heat.temperature(end.temperature, energy, dt)
    force = end.vapor-vapor_fraction(temp[:, None, :], 1., s.pressure_Pa)
    factor = s.latent*dt*pc.fluid.rho_g*s.diffusivity
    return factor*((area*force/gap).sum()+(face.area*force.flat[face.r]/face_gap).sum())


def coupled(kernel, projection, offset, steps, enabled, *, linear=False, fixed=False,
            jump=10., slip_axes=(), trace=False):
    """Same initial fields for both stencils. Never fill in a rejected interval."""
    slip_axes = tuple(slip_axes)
    if not set(slip_axes).issubset({0, 2}):
        raise ValueError("Only lateral slip axes are available in this film check")
    g, a, yl, yg = ft.layers(kernel, 4, offset)
    f = ft.FLUID
    s = vp.AirWater(ft.RESERVOIR, .8, flat_film_conduction=True, flat_film_jump=True,
                    flat_film_vapor=enabled)
    flow = ft.ClosedTwoPhase(g, projection, f, [0, 0, 0], sigma=ft.SIGMA,
                             wetting=ft.WettedFilm(g), scale_pressure_corrections=True, slip_axes=slip_axes)
    pc = vp.VentedPhaseChange(flow, s)
    ql, qg = ft.HEAT_FLUX, ft.HEAT_FLUX+jump
    ti = ft.RESERVOIR+qg*ft.DEPTH/s.k_g
    temp = _cell_means(f, s, yl, yg, ti, ql, qg, g.shape)
    slope = jump/(s.latent*f.rho_g*s.diffusivity)
    # Uniform reproduces the old half-cell initialization. It is not an
    # imposed 10 W/m² wall flux for the centroid or the continuum problem.
    distance = .5*ft.DEPTH*(yg[1:]+yg[:-1]) if linear else np.full(g.shape[1], .5*g.dx[1])
    y0 = vapor_fraction(ti, 1., s.pressure_Pa)+slope*distance
    old = vp.ThermoState(a, flow.zeros(), flow.zeros(), temp,
                         np.broadcast_to(y0[None, :, None], g.shape).copy())
    power = np.zeros_like(a)
    power[:, 0, :] = ql*g.dx[0]*g.dx[2]
    dt = END/steps
    cross = g.dx[0]*g.dx[2]*g.shape[0]*g.shape[2]
    j = np.flatnonzero(a[0, :, 0] > 0.)[-1]
    row = dict(depth_over_dy=4+offset, gas_part=float(1.-a[0, j, 0]), centroid=enabled,
               initial='linear' if linear else 'uniform', slope_scale_W_m2=jump, dt_s=dt,
               requested_steps=steps, fixed_weight_control=fixed, accepted_steps=0)
    if trace or slip_axes:
        row['slip_axes'] = list(slip_axes)
    if trace:
        row['trace'] = []
    # Isolate the iteration response of the new geometry without changing
    # the default solver or the iteration limit.
    control = (patch('lica_thermal.film_vapor.transfer_weight', return_value=.75)
               if fixed else nullcontext())
    history, counts, iters = [], [], []
    water = sensible = volume = latent = 0.
    alpha_gap = replay_error = liquid_error = 0.
    with control:
        for i in range(steps):
            if trace:
                # Replay only transport, with identical sweep order and input.
                adv, _, _ = flow.transport(old.alpha, flow.flux(old.solenoidal), dt, i)
                sample = dict(step=i+1, advected=level_metrics(flow.wetting, adv),
                              input_solenoidal_m_s=peak(old.solenoidal),
                              input_expansion_m_s=peak(old.expansion))
                row['trace'].append(sample)
            try:
                end, _, record = pc.advance(old, dt, step=i, external_W=power)
            except (ValueError, RuntimeError) as exc:
                if str(exc) not in {
                    'Flat-film transport needs a planar floor and level liquid surface',
                    'Coupled thermal and vapor iteration did not converge',
                    'Liquid-vapor saturation requires 273.16 to 647.096 K',
                }:
                    raise
                if trace and isinstance(exc, FilmPlanarityError):
                    sample['rejected_geometry'] = exc.diagnostics
                return dict(row, state='rejected', reason=str(exc), failed_step=i+1)
            if trace:
                sample.update(final=level_metrics(flow.wetting, end.alpha),
                              solenoidal_m_s=peak(end.solenoidal), expansion_m_s=peak(end.expansion),
                              vent_m_s=float(end.expansion[1][:, -1, :].mean()))
            audit = ft.local_balance(pc, old, end, dt, step=i, external_W=power)
            water = max(water, np.max(abs(audit['vapor_kg'])))
            sensible = max(sensible, np.max(abs(audit['sensible_J'])))
            volume = max(volume, record['volume_source_residual'])
            latent = max(latent, abs(audit['latent_source_J'].sum()-record['latent_J']))
            liquid_error = max(liquid_error, np.max(abs(audit['liquid_kg'])))
            if enabled:
                alpha_gap = max(alpha_gap, np.max(abs(audit['column_alpha_J']-audit['column_expansion_J'])))
                replay_error = max(replay_error, abs(alpha_replay(pc, old, end, i, dt)-record['latent_J']))
            history.append(record['latent_J']/(dt*cross))
            counts.append(record['face_count'])
            iters.append(record['iterations'])
            old = end
            row['accepted_steps'] += 1
    if enabled:
        row.update(column_heat_difference_J=float(alpha_gap),
                   alpha_replay_defect_J=float(replay_error))
    return dict(row, state='accepted', end_s=steps*dt, mean_jump_W_m2=float(np.mean(history)),
                liquid_defect_kg=float(liquid_error),
                first_jump_W_m2=history[0], last_jump_W_m2=history[-1],
                face_counts=sorted(set(counts)), max_iterations=max(iters),
                vapor_defect_kg=float(water), sensible_defect_J=float(sensible),
                latent_defect_J=float(latent), volume_defect=float(volume))


def reference(kernel, projection):
    fixed = [scalar(kernel, projection, n, offset, enabled)
             for n in (4, 8) for offset in OFFSETS for enabled in (False, True)]
    startup = [scalar(kernel, projection, n, offset, enabled, duration=t, steps=32)
               for n in (4, 16, 64) for offset in (.001, .25) for enabled in (False, True)
               for t in (END, 1.e-5)]
    steps = [coupled(kernel, projection, offset, n, enabled, linear=linear)
             for offset in OFFSETS for enabled in (False, True)
             for linear in (False, True) for n in ((1, 8) if linear else (1, 2, 4, 8))]
    controls = [coupled(kernel, projection, .05, n, True, fixed=True) for n in (2, 4, 8)]
    controls += [coupled(kernel, projection, offset, 2, True, linear=True, jump=-10.)
                 for offset in (0., .001, .25)]
    paths = ['lica_thermal/'+p+'.py' for p in
             ('film_vapor', 'film_heat', 'vof_phase', 'phase_balance', 'vof_flow',
              'vof_film', 'wet_surface', 'vof', 'moving_mass', 'phase_change')]
    paths += ['tools/vof_checks/'+p+'.py' for p in
              ('film_vapor', 'test_film_vapor', 'film_jump', 'film_thermal', 'wetting', 'two_phase')]
    paths += ['src/pressure_projection.f90', 'src/plic3d.f90']
    return dict(scope='Fixed gas diffusion references and separate short coupled diagnostics.',
                phase_depth_m=ft.DEPTH, coupled_end_s=END, steady=fixed, transient=startup,
                coupled=steps, controls=controls,
                source_sha256={p: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in paths})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    report = reference(ft.PLIC('build/plic_002', 2), ft.MovingMassProjection('build/moving_mass_002'))
    data = json.dumps(report, allow_nan=False, indent=2)
    if args.out:
        args.out.parent.mkdir(exist_ok=True, parents=True)
        with args.out.open('x', encoding='utf8', newline='\n') as file:
            file.write(data+'\n')
    else:
        print(data)
