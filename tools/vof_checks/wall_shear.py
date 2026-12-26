"""Known shear on a spherical wall with a stationary or rotating contact circle."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from lica_thermal.vof_depth import DepthFootprintAngle
from .curved_contact import (ClosedTwoPhase, FLUID, MovingMassProjection, PLIC, R, RW, SCALE,
                             SIGMA, SPEED, SURFACE, ball_center, model, paired, shifted,
                             sphere_fraction, support)

DT = .005


def depth(g):
    return DepthFootprintAngle(g, 90., speed_scale=SCALE, min_deg=45., max_deg=135.)


def _intervals(x, z, travel, strain):
    """Vertical extent of an inversely rotated sphere in support coordinates."""
    length = np.hypot(RW, R)

    def evaluate(y):
        radius = np.sqrt(x*x+y*y+z*z)
        theta = -(travel+strain*(radius-RW))/RW
        sine, cosine = np.sin(theta), np.cos(theta)
        dx, dy = x-length*sine, y-length*cosine
        f = dx*dx+dy*dy+z*z-R*R
        df = 2.*(dy+length*(x*cosine-y*sine)*strain*y/(RW*radius))
        return f, df

    y = np.full_like(x, length)
    for _ in range(10):
        y -= .5*evaluate(y)[1]
    minimum, slope = evaluate(y)
    if abs(slope).max() > 1.e-11*R:
        raise ValueError("Unresolved minimum")
    span = np.sqrt(np.maximum(0., -minimum))

    def root(direction):
        p = y+direction*span
        for _ in range(4):
            f, df = evaluate(p)
            p -= np.divide(f, df, out=np.zeros_like(p), where=span > 0.)
        f, df = evaluate(p)
        if np.any((span > 0.) & ((abs(f) > 1.e-11*R*R) | (df*direction <= 0.))):
            raise ValueError("Unresolved cap root")
        return p
    return root(-1.), root(1.)


def twist(g, H, travel, strain, order):
    """Gauss quadrature over a column clipped to the triangular support."""
    h = g.dx[0]
    if (not np.isfinite([travel, strain]).all() or abs(travel) > .5 or abs(strain) > .12
            or not isinstance(order, int) or not 8 <= order <= 128
            or g.shape[0] not in (24, 32, 48)):
        raise ValueError("Outside the prescribed twist range")
    nodes, weights = np.polynomial.legendre.leggauss(order)
    u, v = np.meshgrid((nodes+1.)/2., (nodes+1.)/2., indexing='ij')
    u, v = u.ravel(), v.ravel()
    weights = np.outer(weights, weights).ravel()/4.
    cells = np.indices((g.shape[0], g.shape[2])).reshape(2, -1).T
    d = abs((cells+.5)*h-.012)-.5*h
    # A radius-preserving twist confines the ball to r in [L-R,L+R].
    length = np.hypot(RW, R)
    angle = (abs(travel*h)+abs(strain)*(length+R-RW))/RW
    cells = cells[(d[:, 1] < R) & (d[:, 0] < R+length*angle)]
    a = np.zeros(g.shape)
    for start in range(0, len(cells), 32):
        i, k = cells[start:start+32].T[:, :, None]
        x = (i+u)*h-.012
        z = (k+v)*h-.012
        floor = (H[i, k]*(1-np.maximum(u, v))+H[i+1, k]*np.maximum(u-v, 0.)
                 +H[i, k+1]*np.maximum(v-u, 0.)+H[i+1, k+1]*np.minimum(u, v))
        bottom, top = _intervals(x, z, travel*h, strain)
        lo = np.maximum(floor, bottom+SURFACE-RW)
        hi = top+SURFACE-RW
        for j in range(int(floor.min()/h), min(g.shape[1], int(hi.max()/h)+1)):
            fluid = np.maximum(0., (j+1)*h-np.maximum(floor, j*h)) @ weights
            water = np.maximum(0., np.minimum(hi, (j+1)*h)-np.maximum(lo, j*h)) @ weights
            alpha = np.divide(water, fluid, out=np.zeros_like(water), where=fluid > 0.)
            a[i[:, 0], j, k[:, 0]] = alpha
    if np.any(a[~g.active] != 0.):
        raise ValueError("Liquid entered a closed cell")
    if not np.isfinite(a).all() or np.any(a < 0.) or np.any(a > 1.):
        raise ValueError("Invalid integral")
    return a


def cap_volume():
    """Liquid sphere minus its smooth intersection with the support."""
    def cap(radius, height):
        return np.pi*height**2*(radius-height/3.)
    length = np.hypot(RW, R)
    return 4.*np.pi*R**3/3.-cap(R, R-R**2/length)-cap(RW, RW-RW**2/length)


def compare(methods, a, b, travel, strain, order):
    g = methods['paired'].grid
    h = g.dx[0]
    speed = travel*h/DT
    exact_volume = cap_volume()
    reference = np.sum(g.vol*b)
    result = dict(n=g.shape[0], travel_cells=travel, speed_m_s=speed, order=order,
                  shear_per_s=strain/DT, mesh_vs_smooth_relative=reference/exact_volume-1.,
                  old_vs_current_volume_relative=float(np.sum(g.vol*(a-b))/reference))
    for name, wet in methods.items():
        try:
            line, estimate = wet.measure(a, b, DT)
        except ValueError as exc:
            result[name] = dict(stopped=str(exc))
            continue
        x, _, z = line.position.T
        truth = speed*np.cos(np.arctan2(z-.012, x-.012))
        diff = abs(estimate-truth)
        result[name] = dict(samples=len(x), mae_m_s=float(diff.mean()), peak_m_s=float(diff.max()),
                            mae_cells=float(diff.mean()*DT/h),
                            wrong_sign_above_10pct=int(sum((abs(truth) > .1*abs(speed)) &
                                                          (truth*estimate <= 0.))))
    return result


def controls(g, H, methods, b, order):
    """No shear. Compare the column quadrature against the ball initializer."""
    old = sphere_fraction(g, ball_center('sphere', -.1*g.dx[0]), R)[0]
    column = twist(g, H, .1, 0., order)
    delta = abs(old-column)
    return dict(order=order, max_fraction_error=float(delta.max()),
                volume_l1_relative=float(np.sum(g.vol*delta)/np.sum(g.vol*old)),
                column=compare(methods, column, b, .1, 0., order),
                ball=compare(methods, old, b, .1, 0., None))


def planar(kernel):
    g, H = support(kernel, 32, 'plane')
    a = shifted(g, H, 'plane', 0., 64, shear=-.1)
    b = shifted(g, H, 'plane', 0., 64)
    result = {}
    for name, wet in [('paired', paired(g)), ('depth', depth(g)), ('two_rows', model(g))]:
        _, speed = wet.measure(a, b, DT, two_rows=(name == 'two_rows'))
        result[name] = dict(mae_m_s=float(abs(speed).mean()), peak_m_s=float(abs(speed).max()))
    return result


def force_check(kernel):
    """One momentum step on a resting cap with prescribed pinned histories."""
    g, H = support(kernel, 24, 'sphere')
    a = twist(g, H, 0., .1, 32)
    b = sphere_fraction(g, ball_center('sphere', 0.), R)[0]
    proj = MovingMassProjection('build/moving_mass_002')
    dt = 1.e-5
    result = {}
    for name, wet in (('paired', paired(g)), ('depth', depth(g))):
        flow = ClosedTwoPhase(g, proj, FLUID, [0., 0., 0.], sigma=SIGMA, wetting=wet)
        line, measured = wet.measure(a, b, DT)
        if not result:
            with wet.from_history(b, b, DT):
                _, rest, _, _ = flow.advance(b, flow.zeros(), dt, step=0)
        with wet.from_history(a, b, DT):
            wet.curvature(b)
            transfer = abs(wet._speed[line.cut_ids]-measured)
            angle = abs(wet._angle[line.cut_ids]-90.)
            alpha, velocity, _, log = flow.advance(b, flow.zeros(), dt, step=0)
        result[name] = dict(step_s=dt, max_speed_transfer_error_m_s=float(transfer.max()),
                            max_angle_shift_deg=float(angle.max()),
                            velocity_change_m_s=max(float(abs(v-r).max())
                                                    for v, r in zip(velocity, rest)),
                            continuity=log['continuity'], mass_relative=log['mass_relative'],
                            alpha_change=float(abs(alpha-b).max()))
    return result


def reference(kernel):
    cases, sensitivity, exact = [], [], []
    for n in (24, 32, 48):
        g, H = support(kernel, n, 'sphere')
        b = sphere_fraction(g, ball_center('sphere', 0.), R)[0]
        methods = dict(baseline=model(g), paired=paired(g), depth=depth(g))
        travel = SPEED*DT/g.dx[0]
        for q, strain in ((0., .1), (travel, .1), (travel, -.1), (-travel, -.1),
                          (.3, .1), (.5, .12)):
            a = twist(g, H, q, strain, 48)
            cases.append(compare(methods, a, b, q, strain, 48))
        if n == 32:
            for order in (24, 48, 96):
                exact.append(controls(g, H, methods, b, order))
                for q in (0., travel):
                    a = twist(g, H, q, .1, order)
                    sensitivity.append(compare(methods, a, b, q, .1, order))
    sources = ['lica_thermal/'+name+'.py' for name in
               ('vof_depth', 'vof_paired', 'vof_ball', 'vof_footprint', 'vof_dynamic', 'vof_wetting', 'vof',
                'vof_flow', 'vof_momentum', 'vof_surface', 'gyroid_cut', 'moving_mass')]
    sources += ['tools/vof_checks/'+name+'.py' for name in
                ('wall_shear', 'test_wall_shear', 'curved_contact', 'contact_step', 'footprint',
                 'dynamic_wetting', 'wetting', 'two_phase')]
    sources += ['src/plic3d.f90', 'src/pressure_projection.f90']
    return dict(scope='Prescribed radial twist, planar control and one force step from rest.',
                radius_m=R, support_radius_m=RW, apex_height_m=SURFACE, dt_s=DT,
                smooth_volume_m3=cap_volume(), cases=cases, sensitivity=sensitivity,
                rigid=exact, planar=planar(kernel), force=force_check(kernel),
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
