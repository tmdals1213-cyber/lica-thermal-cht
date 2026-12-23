"""Prescribed linear tension gradient. Check forces before projection."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

from lica_thermal.marangoni import SurfaceLaw, resolve
from lica_thermal.moving_mass import MovingMassProjection
from lica_thermal.vof import GeometricVOF, PLIC, axis_slice as sl
from lica_thermal.vof_flow import ClosedTwoPhase, interior
from lica_thermal.vof_surface import curvature
from .two_phase import sphere
from .wetting import FLUID, SIGMA

LAW = SurfaceLaw(298.15, -1.e-4)
SLOPE = 100.
RADIUS = .007


def planar(k, projection, fill):
    g = GeometricVOF(k, (10, 8, 6), np.array([.001, .001, .0015]))
    flow = ClosedTwoPhase(g, projection, FLUID, [0, 0, 0], sigma=SIGMA)
    i, j, _ = np.indices(g.shape)
    a = np.clip(fill - j, 0., 1.)
    load = resolve(flow, a, 298.15 + SLOPE*g.dx[0]*i, None, LAW, 1.e-5)
    target = SLOPE * LAW.d_sigma_dT * .010 * .009
    f = np.array(load.stats['marangoni_force_N'])
    error = float(np.linalg.norm(f - [target, 0., 0.])/abs(target))
    if error > 1.e-8 or load.stats['marangoni_spread_error_N'] > 1.e-18:
        raise RuntimeError('Planar force check failed')
    return dict(fill=fill, exact_x_N=target, integrated_N=f.tolist(), relative_error=error)


def sphere_case(k, projection, n):
    dx = .024/n
    g = GeometricVOF(k, (n,)*3, dx)
    flow = ClosedTwoPhase(g, projection, FLUID, [0, 0, 0], sigma=SIGMA)
    a = sphere(n, RADIUS, dx)
    x = (np.arange(n)[:, None, None] + .5 - n/2)*dx
    t = np.broadcast_to(298.15 + SLOPE*x, g.shape)
    cap = curvature(a, g)
    load = resolve(flow, a, t, None, LAW, 1.e-6)
    info = load.stats
    tangent = np.asarray(info['marangoni_force_N'])
    exact = (8*np.pi/3) * RADIUS**2 * SLOPE * LAW.d_sigma_dT
    normal, cell_sample = np.zeros(3), np.zeros(3)
    sigma, wet = LAW.field(flow, a, t)
    for d, jump in enumerate(load.pressure_jump(cap)):
        weight = np.diff(a, axis=d)*g.areas[d][interior(d)]
        normal[d] = (jump*weight).sum()
        # Comparison only. Hold the last wet center value at a dry neighbor.
        lo, hi = sl(d, slice(None, -1)), sl(d, slice(1, None))
        face = np.where(wet[lo] & wet[hi], .5*(sigma[lo]+sigma[hi]),
                        np.where(wet[lo], sigma[lo], sigma[hi]))
        cell_sample[d] = (face*cap[d]*weight).sum()
    error = float(np.linalg.norm(tangent - [exact, 0., 0.])/abs(exact))
    residual = float(np.linalg.norm(tangent + normal)/abs(exact))
    old = float(np.linalg.norm(tangent + cell_sample)/abs(exact))
    if error >= .01 or residual >= .01 or info['marangoni_incomplete_gradient_cells']:
        raise RuntimeError(f'Unbalanced sphere stress on {n} cubed')
    return dict(n=n, dx_m=dx, exact_tangent_x_N=exact, tangent_N=tangent.tolist(),
                normal_N=normal.tolist(), relative_tangent_error=error,
                relative_net_force=residual, wet_center_relative_net_force=old)


def reference():
    k = PLIC('build/plic_002', 2)
    projection = MovingMassProjection('build/moving_mass_002')
    cases, rejected = [], []
    for n in (24, 28, 32, 36, 40, 48, 56, 64):
        try:
            cases.append(sphere_case(k, projection, n))
        except ValueError as e:
            if n != 24 or not str(e).startswith('Unresolved height stencils:'):
                raise
            rejected.append(dict(n=n, reason=str(e)))
    files = ['lica_thermal/' + name + '.py' for name in
             ('marangoni', 'vof', 'vof_flow', 'vof_surface', 'vof_phase', 'coating')]
    files += ['tools/vof_checks/' + name + '.py' for name in
              ('marangoni_reference', 'test_marangoni', 'two_phase', 'wetting')]
    return dict(scope='Prescribed field, force operator only. No migration or wafer validation.',
                reference_K=LAW.reference_K, reference_N_m=SIGMA,
                slope_N_m_K=LAW.d_sigma_dT, gradient_K_m=SLOPE, radius_m=RADIUS,
                planar=[planar(k, projection, h) for h in (4., 4.4)],
                sphere=cases, unresolved=rejected,
                source_sha256={p: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in files})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    data = json.dumps(reference(), allow_nan=False, indent=2)
    if args.out:
        args.out.parent.mkdir(exist_ok=True, parents=True)
        with args.out.open('x', encoding='utf8', newline='\n') as f:
            f.write(data + '\n')
    else:
        print(data)
