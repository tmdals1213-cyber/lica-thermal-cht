"""Independent column integrals for a graph over a curved immersed floor."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

from lica_thermal.coating import SolutionLaw, SolutionPhaseChange, SolutionState
from lica_thermal.marangoni import SurfaceLaw
from lica_thermal.moving_mass import MovingMassProjection
from lica_thermal.vof_film import WettedFilm
from lica_thermal.vof_flow import ClosedTwoPhase, peak
from lica_thermal.vof_phase import AirWater, FaceFront, ThermoState, _plic_area
from lica_thermal.vof_rotor import SpinningWall
from lica_thermal.vof_wetting import embedded_grid, WallAngle, unit
from lica_thermal.vof import PLIC, youngs
from .wetting import FLUID, SIGMA, SURFACE, support


def layer(k, n, amplitude=0.):
    L = .012
    h = .001
    dx = L/n
    phase = 2*np.pi*np.arange(n+1)/n
    wall = .00235 + .00009*np.cos(phase[:, None])*np.cos(phase[None, :])
    y = np.arange(7)*h
    g = embedded_grid(k, y[None, :, None]-wall[:, None, :], [dx, h, dx])
    # Area mean over the two base triangles of each square.
    mean = (2*wall[:-1, :-1]+wall[1:, :-1]+wall[:-1, 1:]+2*wall[1:, 1:])/6.
    cell = 2*np.pi*(np.arange(n)+.5)/n
    mode = np.cos(cell[:, None])*np.cos(cell[None, :])
    height = .00262 + amplitude*mode*np.sinc(1./n)**2
    a = np.zeros(g.shape)
    a[:, 2, :] = (height-mean)/(.003-mean)
    return g, a, height, mode


def ripple(k, n):
    amplitude = .00006
    g, a, height, mode = layer(k, n, amplitude)
    w = WettedFilm(g)
    eta, x, z, curv = w.geometry(a)
    # Exact differential geometry at cell centers, using point values.
    t = 2*np.pi*(np.arange(n)+.5)/n
    b = 2*np.pi/.012
    sx = -amplitude*b*np.sin(t[:, None])*np.cos(t[None, :])
    sz = sx.T
    xx = -amplitude*b*b*mode
    xz = amplitude*b*b*np.sin(t[:, None])*np.sin(t[None, :])
    exact = -((2+sz*sz+sx*sx)*xx-2*sx*sz*xz)/(1+sx*sx+sz*sz)**1.5
    error = np.linalg.norm(curv-exact)/np.linalg.norm(exact)
    slope_error = np.linalg.norm([x-sx, z-sz])/np.linalg.norm([sx, sz])
    return dict(n=n, height_error_m=float(np.max(abs(eta-height))),
                slope_relative_l2=float(slope_error), curvature_relative_l2=float(error),
                clearance_m=w.last['min_clearance_m'])


def static(k, pr, n=24):
    g, a, height, _ = layer(k, n)
    mixed = (a > 0) & (a < 1)
    old = WallAngle(g, 90.)
    candidate = old.orient(a, youngs(a, g.eps), mixed)
    w = WettedFilm(g)
    d = youngs(a, g.eps)
    contact = w.orient(a, d, mixed)
    flow = ClosedTwoPhase(g, pr, FLUID, [0, 0, 0], sigma=SIGMA, wetting=w)
    area = _plic_area(flow, a, FaceFront(g, a).owned).sum()
    out, vel, _, _ = flow.advance(a, flow.zeros(), 1.e-5, step=0)
    return dict(n=n, wall_angle_candidates=int(candidate.sum()), contacts=int(contact.sum()),
                vertical_normal_error=float(np.max(abs(unit(d[mixed]/g.dx)-[0., 1., 0.]))),
                height_error_m=float(np.max(abs(w.geometry(a)[0]-height))),
                relative_area_error=float(abs(area/.012**2-1)),
                max_alpha_change=float(np.max(abs(out-a))), peak_velocity_m_s=float(peak(vel)),
                clearance_m=w.last['min_clearance_m'])


def couple(k, pr, omega, dt=1.e-5, steps=3):
    """Short feedback test in a box with a flat, tangentially moving floor."""
    g, _ = support(k, 12, 'plane')
    # The rotor needs solid triangles. Only WettedFilm orients the interface.
    rotor = SpinningWall(WallAngle(g, 90.), [.012, SURFACE, .012], [0, 1, 0], omega)
    film = WettedFilm(g)
    f = ClosedTwoPhase(g, pr, FLUID, [0, 0, 0], sigma=SIGMA, wetting=film,
                       rotor=rotor, max_vof_substeps=16)
    pc = SolutionPhaseChange(f, AirWater(298.15, .4), SolutionLaw(1.e-9, 4., .6, .1),
                             surface_law=SurfaceLaw(298.15, -1.e-4, -.01, .1))
    i = np.indices(g.shape)[0]
    a = np.zeros(g.shape)
    a[:, 2, :] = .35
    initial = ThermoState(a, f.zeros(), f.zeros(), 298.15+.02*i, np.full_like(a, pc.inlet))
    state = SolutionState.from_thermal(initial, f, .1+.0001*i)
    m0 = float(state.solute_kg.sum())
    rows = []
    for step in range(steps):
        state, _, row = pc.advance(state, dt, step=step)
        rows.append(row)
    mass = sum(r['transfer_kg'] for r in rows)
    change = float(((state.alpha-a)*g.vol).sum()*FLUID.rho_l)
    return dict(omega_rad_s=omega, dt_s=dt, steps=steps, transfer_to_liquid_kg=mass,
                liquid_change_kg=change, relative_mass_error=float(abs((change-mass)/mass)),
                solute_error_kg=float(abs(state.solute_kg.sum()-m0)),
                peak_energy_defect_J=max(abs(r['energy_defect_J']) for r in rows),
                peak_divergence_defect=max(r['volume_source_residual'] for r in rows),
                torque_Nm=float(rows[-1]['rotor_torque_Nm']),
                tangent_x_N=float(rows[-1]['marangoni_force_N'][0]),
                incomplete_gradients=rows[-1]['marangoni_incomplete_gradient_cells'],
                min_depth_cells=film.last['min_depth_cells'],
                cut_plic=sum(int(r['cut_plic']) for r in rows))


def reference(k, pr):
    stat = static(k, pr)
    grids = [ripple(k, n) for n in (12, 16, 24, 32, 48, 64)]
    errors = [r['curvature_relative_l2'] for r in grids]
    orders = [float(np.log2(x/y)) for x, y in zip(errors, errors[2:])]
    runs = [couple(k, pr, speed) for speed in (0., 20., -20.)]
    runs.append(couple(k, pr, 20., 5.e-6, 6))
    if (stat['contacts'] or stat['peak_velocity_m_s'] > 1.e-12 or
            stat['relative_area_error'] > 1.e-8 or min(orders) < 1.9 or
            max(r['height_error_m'] for r in grids) > 1.e-15 or
            max(r['relative_mass_error'] for r in runs) > 1.e-6 or
            any(r['transfer_to_liquid_kg'] >= 0 or r['cut_plic'] == 0 or
                r['peak_energy_defect_J'] > 1.e-10 or r['solute_error_kg'] > 1.e-17 or
                r['tangent_x_N'] >= 0 for r in runs) or
            not runs[1]['torque_Nm'] > 0 > runs[2]['torque_Nm']):
        raise RuntimeError('Film reference check failed')
    files = ['lica_thermal/'+s+'.py' for s in ('vof_film', 'vof', 'vof_flow', 'vof_phase',
             'vof_wetting', 'vof_rotor', 'marangoni', 'coating')]
    files += ['tools/vof_checks/'+s+'.py' for s in ('wetting', 'film_reference', 'test_film')]
    return dict(scope='Prescribed geometry and 30 microsecond coupling checks only.',
                static=stat, ripple=grids, curvature_orders_on_doubling=orders,
                coupled=runs, source_sha256={p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
                                              for p in files})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    data = json.dumps(reference(PLIC('build/plic_002', 2),
                                MovingMassProjection('build/moving_mass_002')),
                      allow_nan=False, indent=2)
    if args.out:
        args.out.parent.mkdir(exist_ok=True, parents=True)
        with args.out.open('x', encoding='utf8', newline='\n') as f:
            f.write(data+'\n')
    else:
        print(data)
