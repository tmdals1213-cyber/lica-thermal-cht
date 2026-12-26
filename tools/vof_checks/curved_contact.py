"""Rotating cap on a fixed sphere. Only diagnostics use the true circle."""
import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import numpy as np

from lica_thermal.moving_mass import MovingMassProjection
from lica_thermal.vof_flow import ClosedTwoPhase, peak
from lica_thermal.vof_footprint import footprint, displacement
from lica_thermal.vof_paired import PairedFootprintAngle
from lica_thermal.vof_wetting import unit
from .contact_step import PLIC, R, RW, SURFACE, SPEED, ball_center, row_scan, sphere_fraction
from .footprint import model, support, shifted, SCALE, SIGMA, FLUID


def paired(g):
    return PairedFootprintAngle(g, 90., speed_scale=SCALE, min_deg=45., max_deg=135.)


def snapshots(g, height, travel, azimuth=0.):
    path = travel*g.dx[0]
    angle = np.deg2rad(azimuth)
    center = ball_center('sphere', -path, height)
    center[[0, 2]] = .012+(center[0]-.012)*np.array([np.cos(angle), np.sin(angle)])
    a = sphere_fraction(g, center, R)[0]
    b = sphere_fraction(g, ball_center('sphere', 0., height), R)[0]
    return a, b, abs(path)/SPEED


def _direction(line, travel, azimuth):
    x, _, z = line.position.T
    return np.sign(travel)*np.cos(np.arctan2(z-.012, x-.012)-np.deg2rad(azimuth))


def _ideal(line, d, height, position, frame):
    """Preserve membership, azimuth and line weights. Replace one input at a time."""
    center = np.array([.012, height-RW, .012])
    axis = np.array([np.sin(d/RW), np.cos(d/RW), 0.])
    r = line.position-center
    tangent = unit(r-(r @ axis)[:, None]*axis)
    beta = np.arctan(R/RW)
    w = np.cos(beta)*axis+np.sin(beta)*tangent
    t = np.cos(beta)*tangent-np.sin(beta)*axis
    return replace(line, position=center+RW*w if position else line.position,
                   wall=w if frame else line.wall, outward=t if frame else line.outward)


def diagnosis(g, height):
    h = g.dx[0]
    path = .1*h
    a, b, _ = snapshots(g, height, .1)
    wet = model(g)
    old, now = footprint(wet, a), footprint(wet, b)
    truth = _direction(now, .1, 0.)
    results, rows = [], []
    cells = np.argwhere(g.partial)
    for line, d in ((old, -path), (now, 0.)):
        j = cells[line.cut_ids, 1]
        error = (np.linalg.norm(line.position-ball_center('sphere', d, height), axis=1)-R)/h
        for index in np.unique(j):
            rows.append(dict(distance_cells=d/h, j=int(index), count=int(sum(j == index)),
                             mean_radial_error_cells=float(error[j == index].mean())))
    for position in (False, True):
        for frame in (False, True):
            first = _ideal(old, -path, height, position, frame)
            last = _ideal(now, 0., height, position, frame)
            error = abs(displacement(first, last, h)/path-truth)
            results.append(dict(exact_positions=position, exact_frame=frame,
                                mae_over_U=float(error.mean()), peak_over_U=float(error.max())))
    return dict(rows=rows, substitutions=results)


def compare(base, pair, height, travel, azimuth=0.):
    g = base.grid
    a, b, dt = snapshots(g, height, travel, azimuth)
    old = footprint(base, a)
    line, raw = base.measure(a, b, dt)
    truth = _direction(line, travel, azimuth)
    new = ~np.isin(line.cut_ids, old.cut_ids)

    def metrics(speed):
        error = abs(speed/SPEED-truth)
        return dict(mae_over_U=float(error.mean()), peak_over_U=float(error.max()),
                    new_mae_over_U=float(error[new].mean()) if new.any() else None,
                    wrong_sign=int(sum(speed*truth <= 0.)),
                    wrong_above_10pct=int(sum((speed*truth <= 0.) & (abs(truth) >= .1))))

    beta = np.arctan(R/RW)
    angle = abs(travel)*g.dx[0]/RW
    dot = np.cos(beta)*np.cos(angle)-np.sin(beta)*np.sin(angle)*truth
    secant = (np.arccos(dot)-beta)/angle
    result = dict(n=g.shape[0], height_m=height, travel_cells=travel, azimuth_deg=azimuth,
                  samples=len(new), new_cells=int(sum(new)), dt_s=dt, baseline=metrics(raw),
                  exact_secant_mae_over_U=float(abs(secant-truth).mean()))
    try:
        current, estimate = pair.measure(a, b, dt)
    except ValueError as exc:
        result['stopped'] = str(exc)
        return result
    if not np.array_equal(current.position, line.position):
        raise ValueError("Baseline and paired probes must coincide")
    result['paired'] = metrics(estimate)
    return result


def pinned(kernel):
    """Exact stationary line under shear outside the rigid-motion hypothesis."""
    g, height = support(kernel, 32, 'plane')
    a = shifted(g, height, 'plane', 0., 64, shear=-.1)
    b = shifted(g, height, 'plane', 0., 64)
    wet = model(g)
    result = dict(shear_per_s=20., dt_s=.005, exact_m_s=0.)
    for key, method, rows in (('baseline', wet, False), ('two_rows', wet, True),
                              ('paired', paired(g), False)):
        _, speed = method.measure(a, b, .005, two_rows=rows)
        result[key] = dict(mae_m_s=float(abs(speed).mean()), peak_m_s=float(abs(speed).max()))
    return result


def coupled(kernel):
    """One force step from rest with a prescribed history, not a trajectory."""
    g, _ = support(kernel, 24, 'sphere')
    wet = paired(g)
    a, b, elapsed = snapshots(g, SURFACE, .1)
    line, expected = wet.measure(a, b, elapsed)
    projection = MovingMassProjection('build/moving_mass_002')
    flow = ClosedTwoPhase(g, projection, FLUID, [0., 0., 0.], sigma=SIGMA, wetting=wet)
    dt = 1.e-5
    with wet.from_history(b, b, elapsed):
        _, rest, _, _ = flow.advance(b, flow.zeros(), dt, step=0)
    with wet.from_history(a, b, elapsed):
        wet.curvature(b)
        transfer = float(max(abs(wet._speed[line.cut_ids]-expected)))
        alpha, velocity, _, log = flow.advance(b, flow.zeros(), dt, step=0)
    return dict(n=24, dt_s=dt, elapsed_s=elapsed, transfer_error_m_s=transfer,
                alpha_change=float(abs(alpha-b).max()), mass_relative=log['mass_relative'],
                continuity=log['continuity'], angle_constraint_deg=wet.last['max_angle_constraint_deg'],
                velocity_response_m_s=peak([v-r for v, r in zip(velocity, rest)]))


def reference(kernel):
    cases = []
    for n in (24, 32, 48):
        grid, _ = support(kernel, n, 'sphere')
        raw, pair = model(grid), paired(grid)
        for travel, phi in ((.005, 0.), (.1, 0.), (.3, 0.), (-.1, 0.), (.1, 37.), (.6, 0.)):
            cases.append(compare(raw, pair, SURFACE, travel, phi))
        if n == 32:
            diagnostic = diagnosis(grid, SURFACE)
    for offset in (-.15, -.05, -.02, .01, .05, .15):
        g, level = row_scan(kernel, offset)
        cases.append(compare(model(g), paired(g), level, .1))
    sources = ['lica_thermal/'+name+'.py' for name in
               ('vof_paired', 'vof_ball', 'vof_footprint', 'vof_dynamic', 'vof_wetting', 'vof',
                'vof_flow', 'vof_momentum', 'vof_surface', 'gyroid_cut', 'moving_mass')]
    sources += ['tools/vof_checks/'+name+'.py' for name in
                ('curved_contact', 'test_curved_contact', 'contact_step', 'footprint',
                 'dynamic_wetting', 'wetting', 'two_phase')]
    sources += ['src/plic3d.f90', 'src/pressure_projection.f90']
    return dict(scope='Prescribed rigid cap, pinned shear control and one force step.',
                support_radius_m=RW, radius_m=R, speed_m_s=SPEED, apex_height_m=SURFACE,
                diagnosis_n32=diagnostic, motion=cases, shear=pinned(kernel),
                force_check=coupled(kernel),
                source_sha256={p: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in sources})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    data = json.dumps(reference(PLIC('build/plic_002', 2)), allow_nan=False, indent=2)
    if args.out:
        args.out.parent.mkdir(exist_ok=True, parents=True)
        with args.out.open('x', encoding='utf8', newline='\n') as file:
            file.write(data+'\n')
    else:
        print(data)
