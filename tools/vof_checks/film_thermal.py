"""Fixed-geometry heat conduction through a liquid and an overlying gas."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from lica_thermal.vof import GeometricVOF, PLIC
from lica_thermal.film_heat import normal_resistance
from lica_thermal.moving_mass import MovingMassProjection
from lica_thermal.phase_balance import local_balance
from lica_thermal.vof_film import WettedFilm
from lica_thermal.vof_flow import ClosedTwoPhase
from lica_thermal.vof_phase import (AirWater, ThermoState, VentedPhaseChange,
                                    implicit_scalar, thermal_conductance)
from lica_thermal.vof_wetting import embedded_grid
from .wetting import FLUID, SIGMA

DEPTH = 1.e-4
RESERVOIR = 298.15
HEAT_FLUX = 2600.
AMPLITUDE = 10.


def layers(kernel, n, offset):
    """Keep both physical lengths fixed. H/dy = n + offset."""
    h = DEPTH/(n+offset)
    ny = int(np.ceil(2*(n+offset)))
    base = (ny-2*(n+offset))*h
    edges = np.arange(ny+1)*h-base
    spacing = [1.e-4, h, 1.e-4]
    if base > 0:
        grid = embedded_grid(kernel, np.broadcast_to(edges[None, :, None], (4, ny+1, 4)), spacing)
    else:
        grid = GeometricVOF(kernel, (3, ny, 3), spacing)
    y = edges/DEPTH
    yl = np.clip(y, 0., 1.)
    yg = np.clip(y-1, 0., 1.)
    dl, dg = np.diff(yl), np.diff(yg)
    fill = dl/(dl+dg)
    fill[fill < 1.e-12] = 0.
    fill[fill > 1.-1.e-12] = 1.
    a = np.broadcast_to(fill[None, :, None], grid.shape).copy()
    area = grid.dx[0]*grid.dx[2]
    for f in (a, 1-a):
        np.testing.assert_allclose((grid.vol*f).sum(axis=1), area*DEPTH, rtol=1.e-12, atol=0.)
    return grid, a, yl, yg


def reference_profile(s, yl, yg, transient):
    """Exact phase integrals, with no numerical face metric in the reference."""
    cl = FLUID.rho_l*s.cp_l
    cg = FLUID.rho_g*s.cp_g
    if transient:
        ratio = np.sqrt((s.k_l/cl)/(s.k_g/cg))
        root = brentq(lambda x: s.k_l*x*np.tan(x) - s.k_g*x*ratio/np.tan(x*ratio),
                      1.e-8, .5*np.pi-1.e-8, xtol=1.e-15)
        b = ratio*root
        decay = (s.k_l/cl)*(root/DEPTH)**2
        surface = AMPLITUDE*np.cos(root)
        liquid = AMPLITUDE*np.sin(root*yl)/root
        gas = surface*np.cos(b*(1.-yg))/(b*np.sin(b))
    else:
        decay = 0.
        surface = HEAT_FLUX*DEPTH/s.k_g
        liquid = surface*yl+HEAT_FLUX*DEPTH/s.k_l*(yl-.5*yl**2)
        gas = surface*(yg-.5*yg**2)
    cell = (cl*np.diff(liquid)+cg*np.diff(gas))/(cl*np.diff(yl)+cg*np.diff(yg))
    return cell[None, :, None], float(surface), float(decay)


def solve(kernel, n, offset, corrected, steps=0):
    g, a, yl, yg = layers(kernel, n, offset)
    s = AirWater(RESERVOIR, 1., flat_film_conduction=corrected)
    target, surface, decay = reference_profile(s, yl, yg, bool(steps))
    zero = np.zeros_like(a)
    flow = [np.zeros_like(f) for f in g.areas]
    capacity = g.vol*(a*s.cp_l*FLUID.rho_l+(1.-a)*s.cp_g*FLUID.rho_g)
    store = capacity if steps else zero
    dt = .4/decay/steps if steps else 1.
    conduct = thermal_conductance(g, a, s, FLUID, dt)
    t = np.broadcast_to(target, a.shape).copy() if steps else zero.copy()
    load = np.zeros_like(a)
    if not steps:
        load[:, 0, :] = dt*HEAT_FLUX*g.dx[0]*g.dx[2]
    scale = float(np.sum(store*t)+load.sum())
    balance = 0.
    for _ in range(steps or 1):
        old = t
        t, out = implicit_scalar(old, store, store, flow, conduct, 0., load, zero)
        balance = max(balance, abs(float(np.sum(store*(t-old))+out-load.sum()))/scale)
    # Use the same reconstruction for both operators. Also retain the raw
    # wet-cell bias to show how much comes from using a cell value.
    law = normal_resistance(g, a, s, FLUID)
    raw = t[:, law.last_wet, :]
    reconstructed = law.interface_temperature(t)
    factor = np.exp(-.4) if steps else 1.
    be = (1.+.4/steps)**(-steps) if steps else 1.
    def error(amp):
        return float(np.max(abs(t-amp*target)))
    return dict(depth_over_dy=n+offset, wet_layers=law.last_wet+1, steps=steps,
                max_cell_error_K=error(factor), matched_BE_error_K=error(be),
                top_wet_bias_K=float(raw.mean()-surface*factor),
                interface_bias_K=float(reconstructed.mean()-surface*factor),
                peak_relative_heat_defect=balance)


def vented_step(kernel, projection, corrected, gas_loop, dt):
    """Independent coupling probe. The two gas initial conditions are distinct."""
    g, a, yl, yg = layers(kernel, 4, .25)
    f = ClosedTwoPhase(g, projection, FLUID, [0, 0, 0], sigma=SIGMA, wetting=WettedFilm(g))
    s = AirWater(RESERVOIR, .8, flat_film_conduction=corrected)
    pc = VentedPhaseChange(f, s)
    initial = reference_profile(s, yl, yg, False)[0]+RESERVOIR
    temp = np.broadcast_to(initial, g.shape).copy()
    state = ThermoState(a, f.zeros(), f.zeros(), temp, np.full_like(a, pc.inlet))
    if gas_loop:
        # Four equal staggered fluxes circulating in the upper gas only.
        ux, _, uz = state.solenoidal
        ux[1, -2, 0], ux[1, -2, 1] = .001, -.001
        uz[0, -2, 1], uz[1, -2, 1] = -.001, .001
    power = np.zeros_like(a)
    power[:, 0, :] = HEAT_FLUX*g.dx[0]*g.dx[2]
    end, _, rec = pc.advance(state, dt, step=0, external_W=power)
    audit = local_balance(pc, state, end, dt, step=0, external_W=power)
    return dict(state='accepted', transfer_kg=rec['transfer_kg'],
                sensible_defect_J=float(np.max(abs(audit['sensible_J']))),
                vapor_defect_kg=float(np.max(abs(audit['vapor_kg']))),
                volume_defect=rec['volume_source_residual'])


def reference(kernel, projection):
    def pair(n, offset, steps):
        return dict(default=solve(kernel, n, offset, False, steps),
                    series=solve(kernel, n, offset, True, steps))
    params = [(n, .25) for n in (1, 2, 4, 8, 16, 32)]
    params += [(8, shift) for shift in (0., .05, .5, .75, .95)]
    steady = [pair(n, r, 0) for n, r in params]
    transient = [pair(n, r, 24) for n, r in params]
    time = [solve(kernel, 8, .25, True, steps) for steps in (6, 12, 24, 48, 96)]
    if (max(row['series']['max_cell_error_K'] for row in steady) > 1.e-8 or
            max(abs(row['series']['interface_bias_K']) for row in steady) > 1.e-8 or
            max(r['peak_relative_heat_defect'] for item in steady+transient
                for r in item.values()) > 1.e-9 or
            max(r['peak_relative_heat_defect'] for r in time) > 1.e-9):
        raise ArithmeticError('Conduction benchmark failed')
    probes = []
    for loop in (False, True):
        for dt in (1.e-7, 5.e-8):
            for series in (False, True):
                try:
                    result = vented_step(kernel, projection, series, loop, dt)
                except RuntimeError as e:
                    if loop or str(e) != 'Projected cut flow does not meet local continuity':
                        raise
                    # A rejected state supplies no temperature or evaporation data.
                    result = dict(state='rejected', reason=str(e))
                probes.append(dict(gas_loop=loop, dt_s=dt, series=series, **result))
    files = ['lica_thermal/'+s+'.py' for s in
             ('vof_phase', 'vof_film', 'vof_flow', 'phase_balance', 'film_heat', 'coating')]
    files += ['tools/vof_checks/'+s+'.py' for s in ('film_thermal', 'test_film_thermal', 'wetting')]
    return dict(scope='Static heat conduction with separate one-step phase exchange probes.',
                layer_depth_m=DEPTH, lower_flux_W_m2=HEAT_FLUX, reservoir_K=RESERVOIR,
                steady=steady, transient=transient, time=time, vented_probes=probes,
                source_sha256={p: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in files})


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
