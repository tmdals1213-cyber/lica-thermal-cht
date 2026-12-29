"""Radial velocity, pressure and streamline-label checks for cut-cell flux recovery."""
import argparse
import json
from pathlib import Path

import numpy as np

from lica_thermal.gyroid_exchanger import WATER
from lica_thermal.water_cht import WaterLaw
from lica_thermal.water_crossflux import CrossFlux
from lica_thermal.water_annular_mu import solve as profile
from .water_annulus import GRIDS, MASS, OUTER, RATIOS, SHIFTS, section
from .water_duct import source_hashes

LENGTH = .04
WALL = np.array([[353.15, 293.15], [293.15, 353.15]])
VOLUME = MASS/WATER['rho_kg_m3']
DIAMETERS = (*GRIDS, 96.37)


def walls(z):
    return (1.-z)*WALL[0]+z*WALL[1]


def reference(ratio, wall, radius, order=10):
    """Circular Stokes solution and cumulative flow using viscosity moments."""
    a, b = ratio*OUTER, OUTER
    log_span = np.log(b/a)
    inner, outer = wall
    cuts = np.array([0., 1.])
    if outer != inner:
        nodes = np.asarray(json.loads(Path('lica_thermal/water_200kPa.json').read_bytes())['HEOS'])
        knots = (nodes[:, 0]-inner)/(outer-inner)
        cuts = np.sort(np.r_[cuts, knots[(knots > 0.) & (knots < 1.)]])
    law = WaterLaw()
    x, w = np.polynomial.legendre.leggauss(order)

    def moments(lo, hi):
        ds = (hi-lo)[:, None]*.5
        s = lo[:, None]+ds*(x+1.)
        r2 = (a*np.exp(s*log_span))**2
        weight = ds*log_span*w/law.properties(inner+(outer-inner)*s)['mu_Pa_s']
        return np.stack([(weight*r2**j).sum(axis=1) for j in range(3)], axis=1)

    table = np.vstack([np.zeros(3), np.cumsum(moments(cuts[:-1], cuts[1:]), axis=0)])
    I0, I2, I4 = table[-1]
    c = I2/I0
    denom = I4-c*I2
    G = 2.*VOLUME/(np.pi*denom)
    # Extend the exact cumulative flow by zero / one beyond the two circles.
    radius = np.asarray(radius, float)
    r = np.clip(radius.ravel(), a, b)
    p = np.log(r/a)/log_span
    j = np.searchsorted(cuts, p, side='right')-1
    u, v, h = (table[j]+moments(cuts[j], p)).T
    F = (r*r*(c*u-v)-c*v+h)/denom
    return float(G), F.reshape(radius.shape)


def continuous_loss(ratio, order=24):
    # Integrate along x independently of the discrete station spacing.
    x, w = np.polynomial.legendre.leggauss(order)
    grad = [reference(ratio, walls((v+1.)*.5), [OUTER])[0] for v in x]
    return float(.5*LENGTH*(w @ grad))


def _label(section, solution, value):
    """Velocity-weighted midpoint sample of the analytical streamline label."""
    b = section.bore
    q = solution['velocity_m_s'][section.tri[:, 3:]]*b.weight[:, None]/3.
    total = np.bincount(b.cell, (q*value).sum(axis=1), minlength=b.area.size)
    axial = solution['volume_flux_m3_s'][0][0]
    return np.divide(total.reshape(b.area.shape), axial, out=np.zeros_like(axial), where=axial > 0.)


def _apertures(s, order=6):
    """Quadrature points and radial-to-normal weights for open Cartesian faces."""
    g, phase = s.bore.g, s.bore.phase
    x, w = np.polynomial.legendre.leggauss(order)
    radii, weights = [], []
    for axis in (0, 1):
        area = g.faces[axis+1][phase, 0]
        length = area[area > 0.]/g.h
        mid = g.face_centroids[axis+1][phase, 0][area > 0., 1:]-g.origin
        tangent = mid[:, 1-axis, None]+.5*length[:, None]*x
        r = np.hypot(mid[:, axis, None], tangent)
        radii.append(r)
        weights.append(.5*length[:, None]*w*mid[:, axis, None]/(2.*np.pi*r*r))
    return np.vstack(radii), np.vstack(weights)


def compare(n, ratio, shift, steps, exact_loss):
    s = section(n, ratio, shift, True)
    p = CrossFlux(s)
    b = s.bore
    mid = s.points[s.tri[:, 3:]]-b.g.origin
    r = np.linalg.norm(mid, axis=2)
    dr = mid/r[:, :, None]
    dx = LENGTH/steps
    z = np.linspace(0., 1., steps+1)
    station = profile(s, *walls(0.))
    G, F = reference(ratio, walls(0.), r)
    rf, wf = _apertures(s)
    _, face_label = reference(ratio, walls(0.), rf)
    face_err = face_norm = 0.
    tracer = _label(s, station, F)
    mean = float((tracer*station['volume_flux_m3_s'][0][0]).sum()/VOLUME)
    uniform = np.ones_like(b.area)
    worst = dict.fromkeys(('mass', 'triangles', 'cells', 'local', 'optimality'), 0.)
    loss = matched = err = energy = azimuthal = uncorrected = scalar_error = 0.
    for pos in z[1:]:
        after = profile(s, *walls(pos))
        G1, F1 = reference(ratio, walls(pos), r)
        slab = p.between(station['velocity_m_s'], after['velocity_m_s'], dx)
        _, next_label = reference(ratio, walls(pos), rf)
        face_exact = VOLUME*np.sum(wf*(face_label-next_label), axis=1)
        face_calc = np.concatenate([q[b.g.faces[j][b.phase, 0] > 0.]
                                    for j, q in enumerate(slab['transverse_m3_s'], 1)])
        face_err += np.sum((face_calc-face_exact)**2)
        face_norm += face_exact @ face_exact
        face_label = next_label
        q0, q1 = slab['axial_m3_s']
        for q, state in ((q0, station), (q1, after)):
            if not np.allclose(q, state['volume_flux_m3_s'][0][0], rtol=1.e-12, atol=0.):
                raise RuntimeError('Inconsistent aperture integration')
        for name, value in slab['defects'].items():
            worst[name] = max(worst[name], value)
        uncorrected = max(uncorrected, slab['uncorrected_L1'])
        loss += .5*dx*(station['gradient_Pa_m']+after['gradient_Pa_m'])
        matched += .5*dx*(G+G1)
        # Reconstruct the affine vector at all three edge midpoints.
        rate = slab['triangle_outward_m3_s'].sum(axis=1)
        delta = mid-(p.centres-b.g.origin)[:, None, :]
        vel = (slab['velocity_yz_m_s'][:, None, :]
               +delta*(rate/(2.*b.weight*dx))[:, None, None])
        exact = VOLUME*(F-F1)/(2.*np.pi*r*dx)
        transverse = vel[:, :, 0]*dr[:, :, 1]-vel[:, :, 1]*dr[:, :, 0]
        err += b.weight @ np.sum((vel-dr*exact[:, :, None])**2, axis=(1, 2))
        energy += b.weight @ (exact**2).sum(axis=1)
        azimuthal += b.weight @ (transverse**2).sum(axis=1)
        tracer = p.advect(slab, tracer)
        uniform = p.advect(slab, uniform)
        scalar_error = max(scalar_error, abs(float((tracer*q1).sum()/VOLUME)-mean))
        station, G, F = after, G1, F1
    target = _label(s, station, F)
    rms = np.sqrt(((tracer-target)**2*q1).sum()/VOLUME)
    return dict(drop_Pa=float(loss), relative_drop=float(loss/exact_loss-1.),
                relative_drop_matched=float(loss/matched-1.),
                relative_velocity_L2=float(np.sqrt(err/energy)),
                relative_aperture_L2=float(np.sqrt(face_err/face_norm)),
                relative_swirl_L2=float(np.sqrt(azimuthal/energy)),
                scalar_rms=float(rms), inlet_label_mean=mean,
                scalar_balance=float(scalar_error),
                uniform_error=float(abs(uniform[p.wet]-1.).max()),
                max_uncorrected_L1=float(uncorrected), worst_defects=worst)


def sample(n, ratio, shift, steps, loss):
    row = dict(diameter_cells=n, gap_cells=n*(1.-ratio)*.5, shift=shift, slabs=steps)
    try:
        row.update(compare(n, ratio, shift, steps, loss))
    except (ValueError, RuntimeError) as exc:
        row['rejected'] = str(exc)
    return row


def report():
    cases = []
    for ratio in RATIOS:
        loss = continuous_loss(ratio)
        radius = np.linspace(ratio*OUTER, OUTER, 1001)
        _, f = reference(ratio, WALL[0], radius)
        _, g = reference(ratio, WALL[1], radius)
        cross = VOLUME*(f-g)/(2.*np.pi*radius*LENGTH)
        samples = [sample(n, ratio, shift, 2, loss) for n in DIAMETERS for shift in SHIFTS]
        sweep = [sample(GRIDS[1], ratio, SHIFTS[1], k, loss) for k in (1, 4, 8, 16)]
        sweep.append(sample(GRIDS[2], ratio, SHIFTS[1], 8, loss))
        cases.append(dict(radius_ratio=ratio, reference_drop_Pa=loss,
                          relative_quadrature_change=continuous_loss(ratio, 12)/loss-1.,
                          peak_net_radial_fraction=float(np.max(abs(f-g))),
                          peak_mean_radial_m_s=float(np.max(abs(cross))),
                          samples=samples, additional_axial_samples=sweep))
    stress = [sample(n, ratio, SHIFTS[0], 2, cases[RATIOS.index(ratio)]['reference_drop_Pa'])
              for ratio, n in ((.8, 12.), (.5, 16.00000001), (.5, 16.000001), (.5, 16.001))]
    files = ['lica_thermal/'+p for p in ('component_geometry.py', 'gyroid_cut.py',
             'gyroid_exchanger.py', 'water_200kPa.json', 'water_cht.py', 'water_bore.py',
             'water_annulus.py', 'water_annular_mu.py', 'water_crossflux.py')]
    files.extend('tools/species_checks/'+p for p in ('water_duct.py', 'water_annulus.py',
                 'water_crossflux.py', 'test_water_crossflux.py'))
    return dict(scope='Prescribed axial stations, constant density, kinematic cross-flow',
                length_m=LENGTH, outer_m=OUTER, mass_kg_s=MASS, rho_kg_m3=WATER['rho_kg_m3'],
                inlet_outlet_wall_K=WALL.tolist(), cases=cases,
                stress_probes=stress, source_sha256=source_hashes(files))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    path = parser.parse_args().out
    if path.exists():
        parser.error('Choose a new evidence path')
    result = report()
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open('x', encoding='utf8', newline='\n') as f:
        json.dump(result, f, allow_nan=False, indent=2)
        f.write('\n')
