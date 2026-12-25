"""Prescribed contact-line motion and short capillary feedback on fixed grids."""
import argparse
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path

import numpy as np

from lica_thermal.moving_mass import MovingMassProjection
from lica_thermal.vof import PLIC
from lica_thermal.vof_dynamic import DynamicWallAngle
from lica_thermal.vof_flow import ClosedTwoPhase, peak
from lica_thermal.vof_wetting import WallAngle, embedded_grid, unit
from .wetting import FLUID, R, RW, SIGMA, drop, support


SCALE = .02
SPEED = .01


def law(grid, theta=90.):
    return DynamicWallAngle(grid, theta, speed_scale=SCALE, min_deg=45., max_deg=135.)


def oblique(kernel):
    """Manufactured outward tangent on anisotropic cells. Angles in degrees."""
    h = np.array([.3, .2, .5])
    i, j, _ = np.indices((9, 8, 6))
    g = embedded_grid(kernel, j*h[1]-.3*i*h[0]-.217, h)
    model = law(g)
    normal = unit(np.array([-.3, 1., 0.]))
    tangent = unit(np.array([1., .3, 0.]))
    a = np.where(g.partial, .5, 0.)
    cases = []
    for line, wall, target in ((0., 0., 90.), (.01, 0., 120.), (0., .01, 60.),
                               (.01, .01, 90.), (.03, .02, 120.), (.02, .03, 60.),
                               (.03, 0., 135.), (0., .03, 45.)):
        directions = np.broadcast_to(tangent*h, g.shape+(3,)).copy()
        # Neither the wall normal nor the direction along the line contributes.
        velocity = line*tangent+.004*normal+[0., 0., .006]
        with model.motion(velocity, wall*tangent):
            mask = model.orient(a, directions, g.partial)
        if not mask.any():
            raise AssertionError('No contact triangle')
        actual = unit(directions[mask]/h)
        angles = np.rad2deg(np.arccos(np.clip(actual @ normal, -1., 1.)))
        cases.append(dict(line_m_s=line, wall_m_s=wall, expected_deg=target,
                          contacts=int(mask.sum()), max_error_deg=float(max(abs(angles-target)))))
    return cases


def ring(kernel, n, kind):
    """Evaluate imposed motion at the azimuth of each contact cell center."""
    g, height = support(kernel, n, kind)
    a = drop(g, height, kind, 90.)
    model = law(g)
    i, _, k = np.argwhere(g.partial).T
    phi = np.arctan2(k-(n-1)/2, i-(n-1)/2)
    c = np.cos(phi)
    # On the sphere, rotate the 90-degree cap about the wall center.
    # The ring colatitude beta satisfies tan(beta) = R/RW.
    beta = 0. if kind == 'plane' else np.arctan(R/RW)
    velocity = SPEED*np.column_stack((np.full_like(c, np.cos(beta)),
                                      -np.sin(beta)*c, np.zeros_like(c)))
    with model.motion(velocity):
        _, normals, contact, ids = model.samples(a)
        model.curvature(a)
        stats = model.last.copy()
    cells = tuple(ids[contact].T)
    lookup = model.cut_index[cells]
    cosine = np.einsum('ij,ij->i', normals[contact], model.wall[cells])
    theta = np.rad2deg(np.arccos(np.clip(cosine, -1., 1.)))
    # The normal speed of the ideal footprint is U cos(phi) for either
    # translation or rotation. Check by differentiating its signed distance.
    cos_phi = c[lookup]
    speed = SPEED*cos_phi
    dt = 1.e-6
    def distance(t):
        if kind == 'plane':
            return np.hypot(R*cos_phi-SPEED*t, R*np.sin(phi[lookup]))-R
        angle = SPEED*t/RW
        dot = np.cos(beta)*np.cos(angle)+np.sin(beta)*np.sin(angle)*cos_phi
        return RW*(np.arccos(dot)-beta)
    derivative = (distance(-dt)-distance(dt))/(2*dt)
    exact = 90.+np.rad2deg(np.arcsin(speed/SCALE))
    error = abs(theta-exact)
    return dict(support=kind, n=n, contacts=len(theta),
                signed_distance_error_m_s=float(max(abs(speed-derivative))),
                wrong_sign=int(np.sum((theta-90.)*speed <= 0.)),
                static_mean_error_deg=float(np.mean(abs(90.-exact))),
                mean_error_deg=float(error.mean()), max_error_deg=float(error.max()),
                min_deg=float(theta.min()), max_deg=float(theta.max()),
                constraint_error_deg=stats['max_angle_constraint_deg'])


def control(kernel, projection, kind, equilibrium):
    """One frozen face field per physical step. The initial cap is at 90°."""
    g, height = support(kernel, 24, kind)
    a0 = drop(g, height, kind, 90.)
    result = dict(support=kind, equilibrium_deg=equilibrium, steps=4, dt_s=1.e-4)
    final = []
    first = []
    for name in ('static', 'feedback'):
        model = WallAngle(g, equilibrium) if name == 'static' else law(g, equilibrium)
        flow = ClosedTwoPhase(g, projection, FLUID, [0., 0., 0.], sigma=SIGMA, wetting=model)
        a, u = a0.copy(), flow.zeros()
        history = []
        for i in range(result['steps']):
            ctx = nullcontext() if name == 'static' else model.from_flux(flow.flux(u))
            with ctx:
                a, u, p, log = flow.advance(a, u, result['dt_s'], step=i)
            if not i:
                first.append([a.copy(), p.copy(), *(v.copy() for v in u)])
            step = dict(peak_m_s=peak(u), continuity=log['continuity'],
                        relative_mass=log['mass_relative'],
                        liquid_defect_m3=float(np.sum(g.vol*(a-a0))),
                        contact_count=model.last['contact_count'],
                        constraint_error_deg=model.last['max_angle_constraint_deg'])
            if name == 'feedback':
                for key in ('min_target_deg', 'max_target_deg', 'min_speed_m_s',
                            'max_speed_m_s', 'limited_count'):
                    step[key] = model.last[key]
            history.append(step)
        final.append((a, u))
        result[name] = history
    result['same_first_step'] = all(np.array_equal(v, w) for v, w in zip(*first))
    result['final_alpha_difference'] = float(np.max(abs(final[0][0]-final[1][0])))
    result['final_velocity_difference_m_s'] = peak([u-v for u, v in zip(final[0][1], final[1][1])])
    return result


def reference(kernel, projection):
    surfaces = ('plane', 'sphere')
    sources = ['lica_thermal/'+name+'.py' for name in
               ('vof_dynamic', 'vof_wetting', 'vof', 'vof_flow', 'vof_momentum', 'vof_surface',
                'gyroid_cut', 'moving_mass')]
    sources += ['tools/vof_checks/'+name+'.py' for name in
                ('dynamic_wetting', 'test_dynamic_wetting', 'wetting', 'two_phase')]
    sources += ['src/plic3d.f90', 'src/pressure_projection.f90']
    return dict(scope='Prescribed kinematics, geometric constraints and short feedback only.',
                speed_scale_m_s=SCALE, prescribed_speed_m_s=SPEED, limits_deg=[45., 135.],
                oblique=oblique(kernel),
                rings=[ring(kernel, n, kind) for kind in surfaces for n in (24, 32, 48)],
                controls=[control(kernel, projection, kind, theta)
                          for kind in surfaces for theta in (70., 90., 110.)],
                source_sha256={p: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in sources})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    report = reference(PLIC('build/plic_002', 2), MovingMassProjection('build/moving_mass_002'))
    data = json.dumps(report, allow_nan=False, indent=2)
    if args.out:
        args.out.parent.mkdir(exist_ok=True, parents=True)
        with args.out.open('x', encoding='utf8', newline='\n') as file:
            file.write(data+'\n')
    else:
        print(data)
