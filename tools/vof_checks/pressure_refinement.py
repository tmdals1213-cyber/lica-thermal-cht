"""Pressure refinement on a cut film grid and one-step phase-change controls."""
import argparse
import hashlib
import json
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
from lica_thermal.vof import div
from lica_thermal.vof_flow import ClosedTwoPhase, peak
from . import film_thermal as ft
from .phase_band_check import trial_flow


def defects(g, q, dt):
    err = abs(div(q))
    return dict(peak_m3_s=peak(q), defect_m3_s=float(err.max()),
                relative=float(err.max()/peak(q)) if peak(q) else 0.,
                local=float((err*g.inv).max()*dt))


def manufactured(kernel, projection, ratio, scaled=True, pressure_scale=1.):
    """Construct a MAC gradient plus a known solenoidal four-face loop."""
    g, a, _, _ = ft.layers(kernel, 4, .25)
    flow = ClosedTwoPhase(g, projection, ft.FLUID, [0, 0, 0], scale_pressure_corrections=scaled)
    dt = 1.e-7
    x, y, z = np.indices(g.shape)
    p = pressure_scale*(np.sin(.71*x+.52*y-.31*z) + .04*y*z)
    cell = g.vol*(a*ft.FLUID.rho_l+(1-a)*ft.FLUID.rho_g)
    mass = flow.dual(cell)
    pred, expected = flow.zeros(), flow.zeros()
    # Use independent physical cell masses and the shared face areas.
    for d, v in enumerate(pred):
        face = [slice(None)]*3
        face[d] = slice(1, -1)
        s = tuple(face)
        m = .5*(np.take(cell, range(g.shape[d]-1), axis=d)
                + np.take(cell, range(1, g.shape[d]), axis=d))
        v[s] = dt*np.diff(p, axis=d)*g.areas[d][s]/m
    amplitude = peak(flow.flux(pred))*ratio
    expected[0][1, -2, 0], expected[0][1, -2, 1] = amplitude, -amplitude
    expected[2][0, -2, 1], expected[2][1, -2, 1] = -amplitude, amplitude
    assert not np.any(div(expected))
    for v, q, area, free in zip(pred, expected, g.areas, flow.free):
        v[free] += q[free]/area[free]
    qstar = peak(flow.flux(pred))
    u, pressure, log = flow.project(pred, mass, dt)
    actual = flow.flux(u)
    gauge = pressure-p
    return dict(loop_ratio=ratio, pressure_scale_Pa=pressure_scale, predictor_m3_s=qstar,
                flux_error_over_predictor=peak([x-y for x, y in zip(actual, expected)])/qstar,
                pressure_error_over_span=float(np.max(abs(gauge-gauge.mean()))/np.ptp(p)),
                passes=log['passes'], max_shift=log.get('max_pressure_shift', 0),
                **defects(g, actual, dt))


def probe(kernel, projection, series, loop, dt, mode, flow_type=ClosedTwoPhase):
    """Replay the unchanged thermal fixture, including genuine failed attempts."""
    trace, solves = {}, []

    class TracedProjection:
        def project(self, edges, faces, dt, old, new, support, **kwargs):
            out = projection.project(edges, faces, dt, old, new, support, **kwargs)
            if kwargs.get('pressure_kind') == (0,)*6:
                # Before native compatibility corrections and floating-point
                # conversions. The open-boundary phase lift is excluded.
                solves.append(dict(rhs_norm_proxy=float(np.linalg.norm((new-old)/dt**2)),
                                   iterations=out[2]['iterations']))
            return out

    class Measured(flow_type):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, scale_pressure_corrections=(mode == 'scaled'), **kwargs)

        def flux(self, u):
            q = super().flux(u)
            if self.measuring:
                trace.setdefault('predictor_m3_s', peak(q))
                trace.update(defects(self.grid, q, dt))
            return q

        measuring = False

        def project(self, pred, mass, dt):
            self.measuring = True
            try:
                u, p, log = super().project(pred, mass, dt)
            finally:
                self.measuring = False
            if mode == 'scaled':
                trace['max_shift'] = log['max_pressure_shift']
            return u, p, log

    with patch.object(ft, 'ClosedTwoPhase', Measured):
        try:
            result = ft.vented_step(kernel, TracedProjection(), series, loop, dt)
        except RuntimeError as exc:
            if mode != 'default' or loop or str(exc) != 'Projected cut flow does not meet local continuity':
                raise
            result = dict(state='rejected', reason=str(exc))
    if not trace or not solves:
        raise AssertionError('Missing closed-pressure measurement')
    return dict(mode=mode, series=series, gas_loop=loop, dt_s=dt,
                projection=trace, solves=solves, **result)


def reference(kernel, projection):
    exact = [manufactured(kernel, projection, r, pressure_scale=s)
             for s in (1., 2.**-60) for r in (1., 2.**-18, 0.)]
    probes = []
    with tempfile.TemporaryDirectory() as tmp:
        isolated = trial_flow(Path(tmp))
        for loop in (False, True):
            for dt in (1.e-7, 5.e-8):
                for series in (False, True):
                    for mode in ('default', 'isolated', 'scaled'):
                        cls = isolated if mode == 'isolated' else ClosedTwoPhase
                        probes.append(probe(kernel, projection, series, loop, dt, mode, cls))
    files = ['lica_thermal/'+s+'.py' for s in
             ('vof_flow', 'moving_mass', 'vof_phase', 'vof_film', 'phase_balance', 'film_heat')]
    files += ['tools/vof_checks/'+s+'.py' for s in
              ('pressure_refinement', 'test_pressure_refinement', 'phase_band_check', 'film_thermal')]
    files += ['src/pressure_projection.f90']
    return dict(scope='Discrete gradient and circulation on a cut grid. One-step phase checks only.',
                manufactured=exact, vented_probes=probes,
                source_sha256={p: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in files})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    data = json.dumps(reference(ft.PLIC('build/plic_002', 2),
                                ft.MovingMassProjection('build/moving_mass_002')),
                      allow_nan=False, indent=2)
    if args.out:
        args.out.parent.mkdir(exist_ok=True, parents=True)
        with args.out.open('x', encoding='utf8', newline='\n') as f:
            f.write(data+'\n')
    else:
        print(data)
