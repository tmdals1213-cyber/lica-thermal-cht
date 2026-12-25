"""Thin time increments of a finite footprint on fixed cut geometry."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from lica_thermal.vof import GeometricVOF, PLIC
from lica_thermal.vof_ball import sphere_fraction
from lica_thermal.vof_wetting import embedded_grid
from lica_thermal.vof_footprint import footprint, displacement
from .footprint import R, RW, SURFACE, SPEED, model, shifted, support


def quadrant(x, z, r):
    """Oriented area from (0,0) to (x,z) inside a centered disk."""
    a, b = np.minimum(abs(x), r), np.minimum(abs(z), r)
    cut = np.sqrt(np.maximum((r-b)*(r+b), 0.))
    end = np.sqrt(np.maximum((r-a)*(r+a), 0.))
    angle = np.arctan2(a, end)-np.arctan2(cut, b)
    curved = .5*(a*end+b*cut+r*r*angle)
    return np.sign(x*z)*np.where(a <= cut, a*b, curved)


def sliced_cap(g, motion, order=20):
    """Integrate exact disk/rectangle areas along Y for a planar 90° cap."""
    h = g.dx[0]
    center = np.array([.012+motion, SURFACE, .012])
    cells = np.argwhere(g.active)
    d = abs((cells+.5)*h-center)
    full = np.linalg.norm(d+h/2, axis=1) < R
    mixed = (np.linalg.norm(np.maximum(d-h/2, 0.), axis=1) < R) & ~full
    a = np.zeros(g.shape)
    a[tuple(cells[full].T)] = 1.
    select = cells[mixed]
    x0, y0, z0 = (select*h-center).T
    x1, y1, z1 = x0+h, y0+h, z0+h
    lo, hi = np.maximum(y0, 0.), np.minimum(y1, R)
    # Integrand changes branch at tangencies with edges and corners.
    radii2 = [x*x+z*z for x in (x0, x1, 0.) for z in (z0, z1, 0.)
              if not (np.isscalar(x) and np.isscalar(z))]
    changes = np.sqrt(np.maximum(R*R-np.stack(radii2), 0.))
    edges = np.sort(np.vstack((lo, np.clip(changes, lo, hi), hi)), axis=0)
    piece, col = np.where(np.diff(edges, axis=0) > 0.)
    low = edges[piece, col]
    width = edges[piece+1, col]-low
    # Smooth the square-root endpoints before the one-dimensional quadrature.
    t, weight = np.polynomial.legendre.leggauss(order)
    y = low[:, None]+width[:, None]*(1.+np.sin(np.pi*t/2.))/2.
    radius = np.sqrt(np.maximum((R-y)*(R+y), 0.))
    def disk(x, z):
        return quadrant(x[col, None], z[col, None], radius)
    area = disk(x1, z1)-disk(x0, z1)-disk(x1, z0)+disk(x0, z0)
    volume = width*(area @ (weight*np.cos(np.pi*t/2.)*np.pi/4.))
    sums = np.bincount(col, weights=volume, minlength=len(select))
    fraction = sums/g.vol[tuple(select.T)]
    if not np.isfinite(fraction).all() or min(fraction) < -1.e-9 or max(fraction) > 1.+1.e-9:
        raise ValueError("Unresolved disk integral")
    a[tuple(select.T)] = np.clip(fraction, 0., 1.)
    return a


def ball_center(kind, motion, height=SURFACE):
    center = np.array([.012, height, .012])
    if kind == 'plane':
        center[0] += motion
    else:
        r = np.hypot(R, RW)
        center[0] += r*np.sin(motion/RW)
        center[1] += r*np.cos(motion/RW)-RW
    return center


def row_scan(kernel, offset):
    n = 32
    h = .024/n
    x = (np.arange(n+1)-n/2)*h
    y = np.arange(25)*h
    level = SURFACE+offset*h
    H = level+np.sqrt(RW**2-x[:, None]**2-x[None, :]**2)-RW
    g = embedded_grid(kernel, y[None, :, None]-H[:, None, :], h)
    return g, level


def oblique(kernel, cx=.0127):
    """Clip a complete ball by both sides of an oblique plane."""
    dims = (20, 19, 24)
    width = np.array([.0012, .001, .0009])
    c = np.array([cx, .0087, .0103])
    n = np.array([.41, .83, -.32])
    n /= np.linalg.norm(n)
    xyz = np.indices(tuple(i+1 for i in dims)).transpose(1, 2, 3, 0)*width
    raw = (xyz-c) @ n
    grid = GeometricVOF(kernel, dims, width)
    whole, log = sphere_fraction(grid, c, R)
    cases = []
    for theta in (40., 70., 90., 110., 140.):
        distance = R*np.cos(np.deg2rad(theta))
        level = raw-distance
        volumes = []
        correction = 0.
        for sign in (1., -1.):
            try:
                g = embedded_grid(kernel, sign*level, width)
            except RuntimeError as exc:
                if 'PLIC geometric inversion' not in str(exc):
                    raise
                cases.append(dict(theta_deg=theta, side=sign, stopped='grid construction',
                                  min_abs_level_m=float(abs(level).min()), reason=str(exc)))
                break
            a, info = sphere_fraction(g, c, R)
            volumes.append(a*g.vol)
            correction += info['absolute_repair_m3']
        if len(volumes) < 2:
            continue
        height = R-distance
        exact = np.pi*height**2*(R-height/3.)
        error = abs(volumes[0].sum()/exact-1.)
        defect = abs(sum(volumes)-whole*grid.vol)
        cases.append(dict(theta_deg=theta, exact_m3=float(exact),
                          measured_m3=float(volumes[0].sum()), relative_error=float(error),
                          complement_peak_cell_fraction=float(defect.max()/grid.box),
                          sum_absolute_repair_m3=correction))
    return cases


def sliver_check(kernel):
    """Record failures of the unscreened face sum on very small open volumes."""
    from lica_thermal.vof_ball import _volume
    result = []
    for offset, travel in ((0., .3), (.05, .005)):
        g, height = row_scan(kernel, offset)
        delta = -travel*g.dx[0]
        center = ball_center('sphere', delta, height)
        cells = np.argwhere(g.partial)
        d = abs((cells+.5)*g.dx-center)
        full = np.linalg.norm(d+g.dx/2, axis=1) <= R
        hit = np.linalg.norm(np.maximum(d-g.dx/2, 0.), axis=1) < R
        ids = cells[hit & ~full]
        where = tuple(ids.T)
        raw = _volume((ids*g.dx-center)/R, g.dx/R, g.levels[where].reshape(-1, 8))
        fraction = raw*R**3/g.vol[where]
        excess = np.maximum(0., np.maximum(-fraction, fraction-1.))
        a, info = sphere_fraction(g, center, R)
        failed = excess > 1.e-9
        result.append(dict(offset_cells=offset, travel_cells=travel,
                           raw_failures=int(failed.sum()), raw_max_excess=float(max(excess)),
                           resolved_pure=int(np.isin(a[where][failed], [0., 1.]).sum()),
                           guarded=info))
    return result


def motion_check(wet, kind, travel, *, height=SURFACE, legacy=False):
    """Two snapshots. The speed reference is independent of cell fractions."""
    g = wet.grid
    path = travel*g.dx[0]
    dt = path/SPEED
    fields, logs = [], []
    for distance in (-path, 0.):
        a, info = sphere_fraction(g, ball_center(kind, distance, height), R)
        fields.append(a)
        logs.append(info)
    wet_line, speed = wet.measure(*fields, dt)
    x, _, z = wet_line.position.T
    true = SPEED*np.cos(np.arctan2(z-.012, x-.012))
    diff = abs(speed-true)/SPEED
    old = footprint(wet, fields[0])
    added = ~np.isin(wet_line.cut_ids, old.cut_ids)
    stat = dict(support=kind, n=g.shape[0], travel_cells=travel, dt_s=float(dt),
                samples=len(speed), new_cells=int(added.sum()), wrong_sign=int((speed*true <= 0.).sum()),
                mae_over_U=float(diff.mean()), peak_over_U=float(diff.max()),
                new_mae_over_U=float(diff[added].mean()) if added.any() else None,
                retained_mae_over_U=float(diff[~added].mean()) if (~added).any() else None,
                max_fraction_repair=max(t['max_fraction_repair'] for t in logs))
    if legacy:
        if kind != 'plane' or height != SURFACE:
            raise ValueError("Planar reference required")
        cap = 2.*np.pi*R**3/3.
        stat['volume_relative'] = max(abs(t['liquid_m3']/cap-1.) for t in logs)
        stat['max_slice_diff'] = float(max(abs(a-sliced_cap(g, d)).max()
                                            for a, d in zip(fields, (-path, 0.))))
        H = np.full((g.shape[0]+1, g.shape[2]+1), height)
        raw = [shifted(g, H, kind, distance) for distance in (-path, 0.)]
        baseline, rate = wet.measure(*raw, dt)
        xx, _, zz = baseline.position.T
        reference = SPEED*np.cos(np.arctan2(zz-.012, xx-.012))
        stat['column32_mae_over_U'] = float(abs(rate-reference).mean()/SPEED)
        stat['column32_peak_over_U'] = float(abs(rate-reference).max()/SPEED)
        stat['column32_max_fraction_diff'] = float(max(abs(a-b).max() for a, b in zip(fields, raw)))
        for name, data in [('column32', raw), ('boundary', fields)]:
            with wet.from_history(*data, dt):
                wet.curvature(data[1])
                stat[name+'_limited_angles'] = wet.last['limited_count']
    return stat


def curved_volume(kernel):
    """Compare the triangulated support to a smooth sphere at the same center."""
    distance = np.hypot(R, RW)
    def segment(r):
        h = r-r*r/distance
        return np.pi*h*h*(r-h/3.)
    exact = 4.*np.pi*R**3/3.-segment(R)-segment(RW)
    rows = []
    for n in (24, 32, 48):
        g, _ = support(kernel, n, 'sphere')
        _, log = sphere_fraction(g, ball_center('sphere', 0.), R)
        rows.append(dict(n=n, ideal_m3=float(exact), measured_m3=log['liquid_m3'],
                         signed_relative=float(log['liquid_m3']/exact-1.)))
    return rows


def reversal(kernel):
    """Prescribed solenoidal VOF transport. Keep the angle fixed for the comparison."""
    g, _ = support(kernel, 32, 'plane')
    wet = model(g)
    a, _ = sphere_fraction(g, ball_center('plane', 0.), R)
    history = [footprint(wet, a)]
    h = g.dx[0]
    step = .005*h
    rate = [np.zeros_like(ar) for ar in g.areas]
    dt = step/SPEED
    offset = defect = 0.
    rows = []
    for i in range(1, 25):
        sign = 1. if i <= 12 else -1.
        rate[0] = sign*SPEED*g.areas[0]
        with wet.motion(np.zeros(3)):
            a, _, log = g.advance(a, rate, dt, inflow=np.zeros((3, 2)), step=i-1, wetting=wet)
        offset += sign*step
        defect = max(defect, abs(log['defect_m3']))
        now = footprint(wet, a)
        x, _, z = now.position.T
        exact = sign*SPEED*np.cos(np.arctan2(z-.012, x-.012-offset))
        for span in (1, 4, 8):
            if i < span:
                continue
            estimate = displacement(history[-span], now, h)/(span*dt)
            # Use a small dead band to distinguish a stalled estimate at
            # cancellation from a definite estimate with the opposite sign.
            directed = np.sign(exact)*estimate/SPEED
            rows.append(dict(step=i, window=span, contacts=len(exact),
                             mae_over_U=float(abs(estimate-exact).mean()/SPEED),
                             reversed=int(np.sum(directed < -1.e-6)),
                             stalled=int(np.sum(abs(directed) <= 1.e-6))))
        history.append(now)
    return dict(travel_per_step_cells=.005, dt_s=float(dt), first_reverse_step=13,
                max_volume_defect_m3=float(defect), rows=rows)


def reference(kernel):
    motion = []
    for n in (24, 32, 48):
        for kind in ('plane', 'sphere'):
            g, _ = support(kernel, n, kind)
            wet = model(g)
            for travel in (.005, .1):
                motion.append(motion_check(wet, kind, travel, legacy=(kind == 'plane')))
    positions = []
    for offset in (-.15, -.05, 0., .05, .15):
        g, height = row_scan(kernel, offset)
        row = motion_check(model(g), 'sphere', .1, height=height)
        positions.append(dict(vertical_offset_cells=offset, **row))
    sources = ['lica_thermal/'+name+'.py' for name in
               ('vof_ball', 'vof_footprint', 'vof_dynamic', 'vof_wetting', 'vof', 'gyroid_cut')]
    sources += ['tools/vof_checks/'+name+'.py' for name in
                ('contact_step', 'test_contact_step', 'footprint', 'dynamic_wetting', 'wetting')]
    sources.append('src/plic3d.f90')
    return dict(scope='Initial volume and prescribed kinematics. No material model calibration.',
                radius_m=R, reference_speed_m_s=SPEED,
                plane_original=oblique(kernel), plane_shifted_41um=oblique(kernel, .012741),
                slivers=sliver_check(kernel), motion=motion, sphere_offsets=positions,
                curved_volume=curved_volume(kernel), reversal=reversal(kernel),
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
