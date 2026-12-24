"""Symmetry of planar vapor exchange on a Cartesian film with a high-y vent."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from lica_thermal import vof_phase as vp
from lica_thermal.vof import axis_slice
from lica_thermal.vof_flow import peak
from . import film_thermal as ft
from . import film_vapor as fv


SIDES = ((), (0,), (2,), (0, 2))
SYMMETRY = (0, 2)


def wall_mode(kernel, projection, slip_axes):
    """Discrete wall traction and free-slip decay of a vertical sine mode."""
    g = ft.GeometricVOF(kernel, (5, 8, 4), [4.e-5, 3.e-5, 7.e-5])
    f = ft.FLUID
    flow = ft.ClosedTwoPhase(g, projection, f, [0, 0, 0], slip_axes=slip_axes,
                             scale_pressure_corrections=True)
    u = flow.zeros()
    ny = g.shape[1]
    u[1][:, 1:-1, :] = np.sin(np.arange(1, ny)*np.pi/ny)[None, :, None]
    dt = 4.e-6
    mu = np.full(g.shape, f.mu_g)
    mass = flow.dual(g.vol*f.rho_g)
    visc = flow.stress
    action = (visc.stiffness(mu)@visc.pack(u))/visc.pack(mass)
    # Independent discrete -nu div(grad u + grad u^T), on unit amplitude.
    nu = f.mu_g/f.rho_g
    rate = 8.*nu*(np.sin(np.pi/(2*ny))/g.dx[1])**2
    expected = flow.zeros()
    expected[1][:] = rate*u[1]
    for d in (0, 2):
        if d not in slip_axes:
            for side in (0, -1):
                pos = axis_slice(d, side)
                expected[1][pos] += 2.*nu*u[1][pos]/g.dx[d]**2
    reference = visc.pack(expected)
    error = np.max(abs(action-reference))/np.max(abs(reference))
    solved, _, _ = visc.solve(u, mass, mu, dt)
    solenoidal, _, _ = flow.project(solved, mass, dt)
    result = dict(slip_axes=list(slip_axes), operator_relative_error=float(error),
                  projected_peak_m_s=peak(solenoidal),
                  vertical_spread_m_s=float(np.max(np.ptp(solved[1], axis=(0, 2)))))
    if slip_axes == SYMMETRY:
        amplitude = 1./(1.+dt*rate)
        result.update(expected_amplitude=float(amplitude),
                      implicit_max_error_m_s=peak([v-amplitude*z for v,z in zip(solved,u)]))
    return result


def gas_lift(kernel, projection, offset, jump):
    """Uniform phase transfer. Integrate discrete continuity from a closed base."""
    g, a, _, _ = ft.layers(kernel, 4, offset)
    f = ft.FLUID
    flow = ft.ClosedTwoPhase(g, projection, f, [0, 0, 0], slip_axes=SYMMETRY)
    pc = vp.VentedPhaseChange(flow, vp.AirWater(ft.RESERVOIR, .8))
    area = g.dx[0]*g.dx[2]
    dt = fv.END/8.
    velocity = jump*(1./f.rho_l-1./f.rho_g)/pc.prop.latent
    source = np.zeros_like(a)
    mixed = np.flatnonzero((a[0, :, 0] > 0.) & (a[0, :, 0] < 1.))
    if len(mixed) != 1:
        raise ValueError('Expected one mixed gas-bearing source row')
    j = int(mixed[0])
    source[:, j, :] = dt*area*velocity
    vol, _ = pc._lift(source, vp.links(g, 1.-a), dt)
    expected = flow.zeros()
    expected[1][:, j+1:, :] = dt*area*velocity
    return dict(depth_over_dy=4+offset, source_row=j, jump_W_m2=jump, predicted_m_s=velocity,
                vent_m_s=float(vol[1][:, -1, :].mean()/(dt*area)),
                relative_error=peak([u-v for u,v in zip(vol,expected)])/peak(expected))


def reference(kernel, projection):
    modes = [wall_mode(kernel, projection, axes) for axes in SIDES]
    lifts = [gas_lift(kernel, projection, offset, jump)
             for offset in (.001, .05, .25, .999) for jump in (-10., 10.)]
    controls = [fv.coupled(kernel, projection, offset, n, True, slip_axes=axes, trace=True)
                for offset, n in ((.05, 4), (.05, 8), (.25, 8)) for axes in SIDES]
    # Same inputs and end time as the original 42 intervals. Side symmetry
    # defines a separate boundary value problem. Do not replace wall data.
    intervals = [fv.coupled(kernel, projection, offset, n, True, linear=linear, slip_axes=SYMMETRY)
                 for offset in fv.OFFSETS for linear in (False, True)
                 for n in ((1, 8) if linear else (1, 2, 4, 8))]
    refined = [fv.coupled(kernel, projection, offset, n, True, slip_axes=SYMMETRY)
               for offset in (.05, .25) for n in (16, 32)]
    signed = [fv.coupled(kernel, projection, offset, 8, True, slip_axes=SYMMETRY,
                         linear=True, jump=-10.) for offset in (.001, .05, .25)]
    sources = ['lica_thermal/'+name+'.py' for name in
               ('vof_film', 'vof_flow', 'vof_momentum', 'vof', 'vof_phase', 'moving_mass',
                'film_vapor', 'film_heat', 'phase_balance', 'phase_change', 'wet_surface')]
    sources += ['tools/vof_checks/'+name+'.py' for name in
                ('film_planarity', 'test_film_planarity', 'film_vapor', 'film_jump',
                 'film_thermal', 'two_phase', 'wetting')]
    sources += ['src/pressure_projection.f90', 'src/plic3d.f90', 'evidence/film_vapor.json']
    return dict(scope='Discrete wall and lift references, then separate 100 ns coupled checks.',
                end_s=fv.END, wall_modes=modes, gas_lifts=lifts, boundary_controls=controls,
                symmetric=intervals, time_refinement=refined, evaporation=signed,
                source_sha256={p: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in sources})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    results = reference(ft.PLIC('build/plic_002', 2), ft.MovingMassProjection('build/moving_mass_002'))
    data = json.dumps(results, allow_nan=False, indent=2)
    if args.out:
        args.out.parent.mkdir(exist_ok=True, parents=True)
        with args.out.open('x', encoding='utf8', newline='\n') as file:
            file.write(data+'\n')
    else:
        print(data)
