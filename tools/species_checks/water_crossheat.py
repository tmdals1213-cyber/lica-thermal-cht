"""Independent cylindrical manufactured energy check for recovered cross-flow."""
import argparse
import json
from pathlib import Path

import numpy as np

from lica_thermal.gyroid_exchanger import WATER
from lica_thermal.water_annular_mu import solve as profile
from lica_thermal.water_crossheat import CrossHeat
from .water_annulus import MASS, OUTER, RATIOS, SHIFTS, section
from .water_crossflux import LENGTH, VOLUME, reference
from .water_duct import source_hashes


WALL = np.array([[353.15, 293.15], [313.15, 333.15]])
CAP = WATER['rho_kg_m3']*WATER['cp_J_kgK']
K = WATER['k_W_mK']


def walls(t):
    return WALL[0]+t*(WALL[1]-WALL[0])


def target(t, ratio, r):
    a = ratio*OUTER
    s = np.log(r/a)/np.log(1./ratio)
    wi, wo = walls(t)
    return wi+(wo-wi)*s


def source(t, ratio, r, *, n=512, delta=1.e-4, radial_term=True):
    """Continuous divergence of advected heat for log T. No cut-grid inputs.

    F is the circular cumulative volume fraction from viscosity moments.
    u = Q F_r/(2 pi r), v = -Q F_x/(2 pi r), not recovered edge values.
    The log profile is harmonic for constant k. The manufactured wall
    schedule extends slightly beyond the outlet for the centred stencil.
    """
    a = ratio*OUTER
    grid = np.linspace(a, OUTER, n+1)
    dr = delta*(OUTER-a)
    def F(time, radius):
        return reference(ratio, walls(time), radius)[1]
    u = VOLUME*(F(t, grid+dr)-F(t, grid-dr))/(4.*np.pi*grid*dr)
    v = -VOLUME*(F(t+delta, grid)-F(t-delta, grid))/(4.*np.pi*grid*delta*LENGTH)
    u[[0, -1]] = v[[0, -1]] = 0.
    slope = (target(1., ratio, grid)-target(0., ratio, grid))/LENGTH
    tr = np.diff(walls(t))[0]/(grid*np.log(1./ratio))
    gen = CAP*(u*slope+(v*tr if radial_term else 0.))
    return np.interp(r, grid, gen)


def exact_change(ratio, order=96):
    """Outlet minus inlet watts from integration by parts, integrating T dF."""
    x, w = np.polynomial.legendre.leggauss(order)
    r = ratio*OUTER*np.exp(.5*(x+1.)*np.log(1./ratio))
    def bulk(t):
        F = reference(ratio, walls(t), r)[1]
        ti, to = walls(t)
        return to-.5*(to-ti)*(w @ F)
    return MASS*WATER['cp_J_kgK']*(bulk(1.)-bulk(0.))


def compare(n, ratio, shift, steps, *, refine=False, radial_term=True, scheme='midpoint'):
    s = section(n, ratio, shift, True)
    march = CrossHeat(s)
    b = s.bore
    radius = np.linalg.norm(march.flow.centres-b.g.origin, axis=1)
    r = np.clip(radius, ratio*OUTER, OUTER)
    temp = target(0., ratio, r)
    u = profile(s, *walls(0.))['velocity_m_s']
    rates = dict(inner=0., outer=0.)
    generated = 0.
    max_mass = max_energy = max_local_W = 0.
    accumulated = []
    weighted = []
    span = np.log(1./ratio)
    dx = LENGTH/steps
    for i in range(steps):
        t = (i+1.)/steps
        wall = walls(t)
        station = profile(s, *wall)
        next_u = station['velocity_m_s']
        stage = t-.5/steps if scheme == 'midpoint' else t
        gen = source(stage, ratio, r, n=1024 if refine else 512,
                     delta=5.e-5 if refine else 1.e-4, radial_term=radial_term)
        out = march.advance(u, next_u, dx, temp, walls(stage), gen, scheme=scheme)
        if i == 0:
            inlet = out['inlet_W']
        for name in rates:
            rates[name] += out['wall_W'][name]
        generated += out['source_W']
        max_mass = max(max_mass, *out['mass_checks'].values())
        max_energy = max(max_energy, *out['energy_checks'].values())
        max_local_W = max(max_local_W, abs(out['triangle_residual_W']).max())
        temp, u = out['outlet_K'], next_u
        err = temp-target(t, ratio, r)
        q = march.flow.axial(u)[0]
        accumulated.append(float((q @ (err**2))/VOLUME))
        weighted.append(float((q @ err)/VOLUME))
    # Separate axial wall quadrature bias from the energy discretization.
    exact = 2.*np.pi*K*LENGTH*np.mean(WALL[:, 0]-WALL[:, 1])/span
    quadrature = exact
    if scheme == 'backward':
        quadrature += np.pi*K*dx*np.diff(WALL[:, 0]-WALL[:, 1])[0]/span
    gain = out['outlet_W']-inlet
    imbalance = gain-generated-sum(rates.values())
    if abs(imbalance) > 1.e-9*max(1., abs(gain), abs(generated), sum(map(abs, rates.values()))):
        raise RuntimeError('Integrated enthalpy balance failed')
    return dict(diameter_cells=n, shift=shift, slabs=steps, triangles=len(r), scheme=scheme,
                clipped_centres=int((r != radius).sum()), wall_W=rates,
                inner_exact_W=float(exact), inner_stage_integral_W=float(quadrature),
                inner_mismatch_W=float(rates['inner']-quadrature),
                outer_mismatch_W=float(rates['outer']+quadrature),
                generation_W=generated, change_W=gain, imbalance_W=imbalance,
                peak_triangle_imbalance_W=float(max_local_W),
                max_mass_checks=float(max_mass), max_energy_checks=float(max_energy),
                rms_K=float(np.sqrt(np.mean(accumulated))),
                outlet_rms_K=float(np.sqrt(accumulated[-1])),
                outlet_bulk_error_K=weighted[-1], peak_bulk_error_K=max(map(abs, weighted)))


def sample(*args, **kwargs):
    try:
        return compare(*args, **kwargs)
    except (ValueError, RuntimeError) as exc:
        n, ratio, shift, steps = args
        return dict(diameter_cells=n, radius_ratio=ratio, shift=shift,
                    slabs=steps, rejected=str(exc))


def report():
    cases = []
    for ratio in RATIOS:
        samples = [sample(n, ratio, shift, 4) for n in (16.37, 32.37, 64.37)
                   for shift in SHIFTS]
        axial = [sample(32.37, ratio, SHIFTS[1], count, scheme=method)
                 for method in ('midpoint', 'backward') for count in (1, 2, 4, 8, 16)]
        axial.append(sample(64.37, ratio, SHIFTS[1], 8))
        probe = (32.37, ratio, SHIFTS[1], 4)
        cases.append(dict(ratio=ratio, change_exact_W=exact_change(ratio),
                          change_check_W=exact_change(ratio, 160),
                          samples=samples, axial=axial,
                          refined_source=sample(*probe, refine=True),
                          omit_radial_source_control=sample(*probe, radial_term=False)))
    files = ['lica_thermal/'+f for f in ('component_geometry.py', 'gyroid_cut.py',
             'gyroid_exchanger.py', 'water_200kPa.json', 'water_cht.py', 'water_bore.py',
             'water_annulus.py', 'water_annular_mu.py', 'water_crossflux.py', 'water_crossheat.py')]
    files.extend('tools/species_checks/'+p for p in ('water_duct.py', 'water_annulus.py',
                 'water_crossflux.py', 'water_crossheat.py', 'test_water_crossheat.py'))
    return dict(scope='One-way RT0 heat transfer, fixed rho, cp and k, prescribed viscosity profiles',
                source_sha256=source_hashes(files), length_m=LENGTH, outer_m=OUTER,
                rho_kg_m3=WATER['rho_kg_m3'], k_W_mK=K, cp_J_kgK=WATER['cp_J_kgK'],
                mass_kg_s=MASS, volume_m3_s=VOLUME, wall_K=WALL.tolist(), cases=cases,
                stress=[sample(n, ratio, SHIFTS[0], 2)
                        for n, ratio in ((12., .8), (16.00000001, .5), (16.000001, .5))])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    dest = parser.parse_args().out
    if dest.exists():
        parser.error('Choose a new evidence path')
    result = report()
    dest.parent.mkdir(exist_ok=True, parents=True)
    with dest.open('x', encoding='utf8', newline='\n') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')
