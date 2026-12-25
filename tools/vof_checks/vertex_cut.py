"""Isolated-node geometry, PLIC conditioning and aperture transport checks."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from lica_thermal.gyroid_cut import CORNERS
from lica_thermal.vof import PLIC
from lica_thermal.vof_ball import sphere_fraction
from lica_thermal.vof_footprint import footprint
from lica_thermal.vof_vertex import VertexPLIC
from lica_thermal.vof_wetting import embedded_grid, WallAngle
from .wetting import R


def geometry():
    """Original 90-degree plane, including the original roundoff."""
    dims = (20, 19, 24)
    width = np.array([.0012, .001, .0009])
    center = np.array([.0127, .0087, .0103])
    n = np.array([.41, .83, -.32])
    n /= np.linalg.norm(n)
    xyz = np.indices(tuple(i+1 for i in dims)).transpose(1, 2, 3, 0)*width
    return (xyz-center) @ n-R*np.cos(np.deg2rad(90.)), width, center, n


def original(kernel):
    """Read the failed raw C result only for diagnosis, never for transport."""
    field, width, center, normal = geometry()
    values = np.lib.stride_tricks.sliding_window_view(field, (2, 2, 2))
    nearest = tuple(np.unravel_index(abs(field).argmin(), field.shape))
    cell = tuple(np.asarray(nearest)-(normal > 0.))
    levels = np.ascontiguousarray(values[cell].reshape(1, 8))
    n = np.array([[1., 0., 0.]])
    alpha = np.array([.5])
    slab = np.zeros((1, 2))
    raw = np.zeros((1, 5))
    kernel.fn(1, 1, 1, n, levels, alpha, slab, raw)
    status = 'accepted'
    try:
        kernel.sweep(n, levels, alpha, slab, 0)
    except RuntimeError as exc:
        status = str(exc)
    local = VertexPLIC(kernel).sweep(n, levels, alpha, slab, 0)
    return dict(node=list(map(int, nearest)), level_m=float(field[nearest]),
                corner_cell=list(map(int, cell)), requested=.5, strict_status=status,
                strict_rebuilt=float(raw[0, 4]), open_fraction=float(raw[0, 2]),
                local_rebuilt=float(local[0, 4]), rounded_offset=float(local[0, 3]))


def paired(kernel, amount, mode):
    """Signed plane offsets in units of the smallest cell spacing."""
    field, width, center, normal = geometry()
    if amount is not None:
        field = field-field.flat[abs(field).argmin()]+amount*min(width)
    row = dict(mode=mode, offset_cells=amount)
    grids = []
    for sign in (1., -1.):
        try:
            g = embedded_grid(kernel, sign*field, width, vertex_mode=mode)
        except (ValueError, RuntimeError) as exc:
            return dict(row, stop='grid', side=sign, reason=str(exc))
        grids.append(g)
    lhs, rhs = grids
    box = width.prod()
    volume_error = np.max(abs(lhs.vol+rhs.vol-box))/box
    face_error = max(np.max(abs(a+b-box/h))/(box/h)
                     for a, b, h in zip(lhs.areas, rhs.areas, width))
    row.update(volume_complement=float(volume_error), aperture_complement=float(face_error),
               smallest_open_fraction=float(min(g.eps[g.partial].min() for g in grids)))
    row['reports'] = [getattr(g, 'vertex_report', None) for g in grids]
    checks = []
    for sign, g in zip((1., -1.), grids):
        try:
            wall = WallAngle(g, 90.)
        except ValueError as exc:
            return dict(row, stop='wall triangles', side=sign, reason=str(exc))
        checks.append(float(abs(wall.wall[g.partial]-sign*normal).max()))
    row['max_normal_component_error'] = max(checks)
    if amount is None or amount == 0.:
        caps = []
        for g in grids:
            a, log = sphere_fraction(g, center, R)
            wall = WallAngle(g, 90.)
            ring = footprint(wall, a)
            wall.curvature(a)
            caps.append(dict(relative_volume=float(log['liquid_m3']/(2.*np.pi*R**3/3.)-1.),
                             relative_perimeter=float(ring.length.sum()/(2.*np.pi*R)-1.),
                             relative_mean_curvature=wall.last['mean_kappa_m']*R/2.-1.,
                             contact_count=wall.last['contact_count'],
                             angle_error_deg=wall.last['max_angle_constraint_deg']))
        row['caps'] = caps
    return row


def corners(kernel, size):
    """A tetrahedron at each of eight corners. Check all sweep directions."""
    factors = np.array([.37, .55, .79])
    levels = size-abs(CORNERS[:, None, :]-CORNERS[None, :, :]) @ factors
    target = size**3/(6.*np.prod(factors))
    stable = VertexPLIC(kernel)
    alpha = np.tile([.13, .5, .87], 8)
    cuts = np.repeat(levels, 3, axis=0)
    slab = np.tile([.21, .29], (len(cuts), 1))
    peak = dict(volume=0., alpha=0., slab=0., rounded_offset_rebuild=0.)
    for axis in range(3):
        for sign in (1., -1.):
            n = np.tile(sign*np.eye(3)[axis], (len(cuts), 1))
            r = stable.sweep(n, cuts, alpha, slab, axis)
            # For an axis normal the swept and liquid subsets are nested
            # or meet from opposite ends, independently of tetrahedron size.
            same = np.minimum(slab, alpha[:, None])
            opposite = np.maximum(0., slab+alpha[:, None]-1.)
            ref = np.column_stack([same[:, 0], opposite[:, 1]] if sign > 0.
                                  else [opposite[:, 0], same[:, 1]])
            corner = np.repeat(CORNERS[:, axis], 3)
            coord = sign*r[:, 3]
            span = size/factors[axis]
            depth = np.where(corner == 0, coord, 1.-coord)/span
            cdf = 1.-(1.-np.clip(depth, 0., 1.))**3
            absolute = np.where((corner == 0) == (sign > 0.), cdf, 1.-cdf)
            for key, error in (('volume', r[:, 2]/target-1.), ('alpha', r[:, 4]-alpha),
                               ('slab', r[:, :2]-ref), ('rounded_offset_rebuild', absolute-alpha)):
                peak[key] = max(peak[key], float(abs(error).max()))
    return dict(size=size, open_fraction=float(target), cases=6*len(alpha), peak=peak)


def circulation(kernel, amount):
    """A closed four-cell loop through two open faces of a tiny corner."""
    field, width, _, _ = geometry()
    i, j, k = np.unravel_index(abs(field).argmin(), field.shape)
    field = field-field[i, j, k]+amount*min(width)
    g = embedded_grid(kernel, field, width, vertex_mode='local')
    idx = (i-1, j-1, k)
    volume = g.vol[idx]
    q = [np.zeros_like(ar) for ar in g.areas]
    dt = 1.e-5
    rate = .2*volume/dt
    q[0][i, j-1, k] = rate
    q[1][i, j, k] = rate
    q[0][i, j, k] = -rate
    q[1][i-1, j, k] = -rate
    a = np.where(g.active, np.linspace(.2, .8, g.shape[0])[:, None, None], 0.)
    b, liquid, log = g.advance(a, q, dt)
    gain = -liquid[1][i-1, j, k]-liquid[0][i, j-1, k]
    transported = [abs(y[f != 0.])/(abs(f[f != 0.])*dt) for y, f in zip(liquid, q)]
    return dict(offset_cells=amount, courant=log['courant'],
                peak_liquid_over_swept=float(np.concatenate(transported).max()), cut_plic=log['cut_plic'],
                corner_volume_m3=float(volume), alpha_change=float(b[idx]-a[idx]),
                local_defect_fraction=float(abs(b[idx]-a[idx]-gain/volume)),
                max_repair_m3=log['roundoff_m3'], box_sum_defect_m3=log['defect_m3'])


def thin(kernel, size):
    """Open y < 0.5 + 0.25 x, liquid z < alpha. All X slabs have the same fill."""
    a = np.array([.125, .5, .875])
    levels = np.tile(.5+.25*CORNERS[:, 0]-CORNERS[:, 1], (len(a), 1))
    n = np.tile([0., 0., 1.], (len(a), 1))
    b = np.tile([size, size], (len(a), 1))
    old = kernel.sweep(n, levels, a, b, 0)
    new = VertexPLIC(kernel).sweep(n, levels, a, b, 0)
    return dict(slab=size, strict_max_error=float(abs(old[:, :2]/b-a[:, None]).max()),
                local_max_error=float(abs(new[:, :2]/b-a[:, None]).max()))


def random_check(kernel):
    """Check both complementary orientations at normal and very small fluxes."""
    rng = np.random.default_rng(2602)
    normal = rng.normal(size=(512, 3))
    level = rng.normal(size=(512, 8))
    level[:, 0] = 1.
    normal[:8] = [.2, -.6, .1]
    level[:8] = 1.e-12-abs(CORNERS[:, None, :]-CORNERS[None, :, :]) @ np.array([.37, .55, .79])
    alpha = rng.uniform(.05, .95, size=512)
    slab = 10.**rng.uniform(-32., -1., size=(512, 2))
    peak = 0.
    for axis in range(3):
        local = VertexPLIC(kernel)
        first = local.sweep(normal, level, alpha, slab, axis)
        second = local.sweep(-normal, level, 1.-alpha, slab, axis)
        peak = max(peak, float(abs((first[:, :2]+second[:, :2])/slab-1.).max()))
    return dict(cases=len(normal)*3, max_complement_defect=peak)


class FixedSteps(PLIC):
    """Test control. Retain the corner dilation but bypass relative slab inversion."""
    def sweep(self, *args, relative_slabs=False):
        return super().sweep(*args)


def control(kernel, size):
    try:
        return circulation(kernel, size)
    except RuntimeError as exc:
        if 'Directional bounds violated' not in str(exc):
            raise
        return dict(offset_cells=size, stop='VOF sweep', reason=str(exc))


def reference(build):
    kernel = PLIC(build, 2)
    old = FixedSteps(build, 2)
    sources = ['lica_thermal/'+name+'.py' for name in
               ('vof', 'vof_vertex', 'vof_wetting', 'vof_ball', 'vof_footprint',
                'vof_dynamic', 'gyroid_cut')]
    sources += ['tools/vof_checks/'+name+'.py' for name in
                ('vertex_cut', 'test_vertex_cut', 'wetting')]
    sources.append('src/plic3d.f90')
    sizes = (1.e-4, 1.e-8, 1.e-12, 1.e-14, 1.e-16)
    offsets = (None, 0., -1.e-16, 1.e-16, -1.e-14, 1.e-14, -1.e-10, 1.e-10,
               -1.e-6, 1.e-6)
    return dict(scope='Isolated vertex geometry and local VOF transport. No material fit.',
                original=original(kernel),
                pairs=[paired(kernel, q, mode) for q in offsets
                       for mode in ('strict', 'local', 'roundoff')],
                corner_sweeps=[corners(kernel, size) for size in sizes],
                thin_slabs=[thin(kernel, size) for size in
                            (1.e-4, 1.e-8, 1.e-12, 1.e-16, 1.e-24, 1.e-36, 1.e-48)],
                complements=random_check(kernel),
                fixed_steps=[control(old, size) for size in sizes],
                relative_steps=[circulation(kernel, size) for size in sizes],
                source_sha256={p: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in sources})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build', default='build/plic_002')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    data = json.dumps(reference(args.build), allow_nan=False, indent=2)
    if args.out:
        args.out.parent.mkdir(exist_ok=True, parents=True)
        with args.out.open('x', encoding='utf8', newline='\n') as file:
            file.write(data+'\n')
    else:
        print(data)
