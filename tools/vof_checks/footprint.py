"""Controlled PLIC footprint motion and explicit feedback on a fixed support."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from lica_thermal.moving_mass import MovingMassProjection
from lica_thermal.vof import PLIC
from lica_thermal.vof_flow import ClosedTwoPhase, peak
from lica_thermal.vof_footprint import FootprintAngle, footprint
from .dynamic_wetting import SPEED, SCALE
from .wetting import drop, support, FLUID, R, RW, SIGMA, SURFACE


def model(grid):
    return FootprintAngle(grid, 90., speed_scale=SCALE, min_deg=45., max_deg=135.)


def shifted(g, height, kind, motion, order=32, *, shear=0.):
    """Independent sphere/column quadrature on the triangular wall, 90° cap."""
    h = g.dx[0]
    if kind == 'plane':
        cx, cy = motion, SURFACE
    elif kind == 'sphere':
        distance = np.hypot(R, RW)
        cx = distance*np.sin(motion/RW)
        cy = SURFACE-RW+distance*np.cos(motion/RW)
    else:
        raise ValueError("Expected plane or sphere")
    if shear and (kind != 'plane' or motion):
        raise ValueError("Use a centered cap on a plane for shear")
    center = np.array([.012+cx, cy, .012])
    p = np.argwhere(g.active)
    delta = abs((p+.5)*h-center)
    inner = np.linalg.norm(delta+h/2, axis=1) < R
    edge = np.linalg.norm(np.maximum(delta-h/2, 0.), axis=1) < R
    if shear:
        inner[:] = False
        edge = np.all(delta < R*(1+abs(shear))+h/2, axis=1)
    a = np.zeros(g.shape)
    a[tuple(p[inner].T)] = 1.
    ids = p[edge & ~inner]
    nodes, weight = np.polynomial.legendre.leggauss(order)
    u, v = np.meshgrid((nodes+1)/2, (nodes+1)/2, indexing='ij')
    u, v, w = u.ravel(), v.ravel(), np.outer(weight, weight).ravel()/4
    for start in range(0, len(ids), 256):
        i, j, k = ids[start:start+256].T[:, :, None]
        bottom = (height[i, k]*(1-np.maximum(u, v))+height[i+1, k]*np.maximum(u-v, 0.)+
                  height[i, k+1]*np.maximum(v-u, 0.)+height[i+1, k+1]*np.minimum(u, v))
        x = (i+u)*h-center[0]
        z = (k+v)*h-center[2]
        factor = 1.+shear*shear
        yc = cy+shear*x/factor
        span = np.sqrt(np.maximum(factor*(R*R-z*z)-x*x, 0.))/factor
        floor = np.maximum(bottom, j*h)
        roof = (j+1)*h
        liquid = np.maximum(0., np.minimum(yc+span, roof)-np.maximum(yc-span, floor))
        fluid = np.maximum(0., roof-floor) @ w
        value = np.divide(liquid @ w, fluid, out=np.zeros(len(i)), where=fluid > 0.)
        a[i[:, 0], j[:, 0], k[:, 0]] = np.clip(value, 0., 1.)
    return a


def comparison(wet, height, kind, current, fraction, order=32):
    h = wet.grid.dx[0]
    travel = h*fraction
    dt = travel/SPEED
    previous = shifted(wet.grid, height, kind, -travel, order)
    line, estimate = wet.measure(previous, current, dt)
    x, _, z = line.position.T
    phi = np.arctan2(z-.012, x-.012)
    cosine = np.cos(phi)
    exact = SPEED*cosine
    if kind == 'plane':
        distance = np.hypot(R*cosine+travel, R*np.sin(phi))-R
    else:
        beta = np.arctan(R/RW)
        dot = (np.cos(beta)*np.cos(travel/RW)-np.sin(beta)*np.sin(travel/RW)*cosine)
        distance = RW*(np.arccos(dot)-beta)
    old = footprint(wet, previous)
    error = abs(estimate-exact)
    mismatch = (estimate*exact <= 0.)
    crossed = ~np.isin(line.cut_ids, old.cut_ids)
    return dict(support=kind, n=wet.grid.shape[0], travel_cells=fraction, dt_s=dt,
                quadrature=order, contacts=len(exact), newly_occupied=int(crossed.sum()),
                sign_errors=int(mismatch.sum()), new_sign_errors=int((mismatch & crossed).sum()),
                significant_sign_errors=int((mismatch & (abs(cosine) >= .1)).sum()),
                mae_over_U=float(error.mean()/SPEED), max_error_over_U=float(error.max()/SPEED),
                exact_secant_mae_over_U=float(abs(distance/dt-exact).mean()/SPEED),
                inferred_vs_secant_mae_over_U=float(abs(distance/dt-estimate).mean()/SPEED))


def proxy(wet, a, line, rate):
    """Read the actual speeds used by the face-flux option at common crossings."""
    with wet.from_flux(rate):
        wet.curvature(a)
        return wet._speed[line.cut_ids].copy()


def transport(kernel, n):
    """One actual VOF translation followed by a step with lagged angle feedback."""
    g, height = support(kernel, n, 'plane')
    wet = model(g)
    previous = drop(g, height, 'plane', 90.)
    h = g.dx[0]
    elapsed = .1*h/SPEED
    rate = [np.zeros_like(area) for area in g.areas]
    rate[0] = SPEED*g.areas[0]
    inflow = np.zeros((3, 2))
    with wet.motion(np.zeros(3)):
        current, _, log = g.advance(previous, rate, elapsed, inflow=inflow, wetting=wet)
    line, estimated = wet.measure(previous, current, elapsed)
    _, corrected = wet.measure(previous, current, elapsed, two_rows=True)
    x, _, z = line.position.T
    phi = np.arctan2(z-.012, x-.012-SPEED*elapsed)
    exact = SPEED*np.cos(phi)
    fluid = proxy(wet, current, line, rate)
    with wet.from_history(previous, current, elapsed, two_rows=True):
        wet.curvature(current)
        prescribed = wet._speed[line.cut_ids].copy()
        moved, _, feedback = g.advance(current, rate, elapsed, inflow=inflow, wetting=wet)
    with wet.motion(np.zeros(3)):
        static, _, _ = g.advance(current, rate, elapsed, inflow=inflow, wetting=wet)
    return dict(n=n, elapsed_s=elapsed, contacts=len(exact),
                proxy_mae_over_U=float(abs(fluid-exact).mean()/SPEED),
                history_mae_over_U=float(abs(estimated-exact).mean()/SPEED),
                history_sign_errors=int(np.sum(estimated*exact <= 0.)),
                corrected_mae_over_U=float(abs(corrected-exact).mean()/SPEED),
                corrected_sign_errors=int(np.sum(corrected*exact <= 0.)),
                speed_transfer_error_m_s=float(max(abs(corrected-prescribed))),
                cut_sweeps=feedback['cut_plic'],
                max_defect_m3=max(abs(log['defect_m3']), abs(feedback['defect_m3'])),
                max_alpha_change_vs_static=float(abs(moved-static).max()))


def pinned(kernel, n):
    """Analytic shear x(t) = x(0)+G*t*(y-H). The true wall circle is fixed."""
    g, height = support(kernel, n, 'plane')
    wet = model(g)
    h = g.dx[0]
    strain = 20.
    elapsed = .1/strain
    previous = shifted(g, height, 'plane', 0., 64, shear=-elapsed*strain)
    current = shifted(g, height, 'plane', 0., 64)
    line, estimated = wet.measure(previous, current, elapsed)
    _, corrected = wet.measure(previous, current, elapsed, two_rows=True)
    rate = [np.zeros_like(area) for area in g.areas]
    y = np.arange(g.shape[1])*h
    center = .5*(np.maximum(y, SURFACE)+y+h)
    rate[0] = strain*(center-SURFACE)[None, :, None]*g.areas[0]
    fluid = proxy(wet, current, line, rate)
    depth = h*(np.floor(SURFACE/h)+1)-SURFACE
    return dict(n=n, contacts=len(estimated), shear_rate_per_s=strain, dt_s=elapsed,
                open_depth_m=float(depth), x_average_m_s=float(strain*depth/2),
                exact_m_s=0., proxy_mae_m_s=float(abs(fluid).mean()),
                history_mae_m_s=float(abs(estimated).mean()),
                history_peak_m_s=float(abs(estimated).max()),
                corrected_mae_m_s=float(abs(corrected).mean()),
                corrected_peak_m_s=float(abs(corrected).max()))


def coupled(kernel, projection, kind):
    """Use a prescribed history with a resting field to isolate the force path."""
    g, height = support(kernel, 24, kind)
    wet = model(g)
    elapsed = .1*g.dx[0]/SPEED
    previous = shifted(g, height, kind, -SPEED*elapsed)
    current = drop(g, height, kind, 90.)
    flow = ClosedTwoPhase(g, projection, FLUID, [0., 0., 0.], sigma=SIGMA, wetting=wet)
    dt = 1.e-5
    with wet.from_history(current, current, elapsed):
        _, rest, _, _ = flow.advance(current, flow.zeros(), dt, step=0)
    with wet.from_history(previous, current, elapsed):
        alpha, velocity, _, log = flow.advance(current, flow.zeros(), dt, step=0)
    return dict(support=kind, dt_s=dt, elapsed_s=elapsed,
                alpha_change=float(np.max(abs(alpha-current))),
                velocity_response_m_s=peak([v-r for v, r in zip(velocity, rest)]),
                mass_relative=log['mass_relative'], continuity=log['continuity'],
                angle_constraint_deg=wet.last['max_angle_constraint_deg'])


def reference(kernel, projection):
    supports = ('plane', 'sphere')
    grids = (24, 32, 48)
    motion, still = [], []
    for kind in supports:
        for n in grids:
            g, height = support(kernel, n, kind)
            wet = model(g)
            for order in ((32, 64) if n == 32 else (32,)):
                a = shifted(g, height, kind, 0., order)
                if order == 32:
                    line, speed = wet.measure(a, a, 1.e-4)
                    still.append(dict(support=kind, n=n, contacts=len(speed),
                                      initial_max_diff=float(abs(a-drop(g, height, kind, 90.)).max()),
                                      peak_m_s=float(abs(speed).max())))
                for fraction in (.005, .1, .3):
                    motion.append(comparison(wet, height, kind, a, fraction, order))
    sources = ['lica_thermal/'+name+'.py' for name in
               ('vof_footprint', 'vof_dynamic', 'vof_wetting', 'vof', 'vof_flow', 'vof_momentum',
                'vof_surface', 'gyroid_cut', 'moving_mass')]
    sources += ['tools/vof_checks/'+name+'.py' for name in
                ('footprint', 'test_footprint', 'dynamic_wetting', 'wetting', 'two_phase')]
    sources += ['src/plic3d.f90', 'src/pressure_projection.f90']
    return dict(scope='Geometry and short solver checks. No material calibration or evolving solid.',
                ideal_speed_m_s=SPEED, response_scale_m_s=SCALE,
                cap_radius_m=R, support_radius_m=RW, apex_height_m=SURFACE,
                stationary=still, prescribed=motion,
                translation=[transport(kernel, n) for n in grids],
                pinned_shear=[pinned(kernel, n) for n in grids],
                force_path=[coupled(kernel, projection, kind) for kind in supports],
                source_sha256={p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
                               for p in sources})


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
