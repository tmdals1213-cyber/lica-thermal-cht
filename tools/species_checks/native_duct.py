"""Optional same-grid native predictor diagnostic. Requires a local LICA tree."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from lica_thermal.gyroid_native import NativeGyroid
from lica_thermal.gyroid_steady import solve as steady
from lica_thermal.water_duct import NativeDuctStage
from .water_duct import Squares, ProjectedDuct, SIDE, WATER, MU, RATE, gradient, water_field


def setup(folder, n, source, compiler):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from build_gyroid_native import build
    g = Squares(n, 2*n)
    folder.mkdir(parents=True, exist_ok=False)
    b = build(folder/'build', g.shape, source_root=source, compiler=compiler)
    case = folder/'case'
    case.mkdir()
    with (case/'grid.dat').open('x') as f:
        f.write(' '.join(str(k+1) for k in g.shape)+'\n')
        f.write(' '.join(str(e[-1]/.02) for e in g.edges)+'\n')
        for e in g.edges:
            f.write(' '.join(str(v/.02) for v in e)+'\n')
    duct = ProjectedDuct(g, 1, RATE)
    fields = duct.solve(np.full(duct.shape, MU))
    native = NativeGyroid(b, case, MU/WATER['rho_kg_m3'], threads=1)
    return g, duct, fields, native


def compare(g, duct, initial, solver, mu, dt, label):
    op = duct.op
    u0, _, _, reference = initial
    velocity, flux, pressure, history, audit = steady(solver, op, u0, dt, lambda r: None,
                                                     maxiter=40, krylov_inner_m=25)
    x = g.centres[0]
    keep = (x > .5*SIDE) & (x < 1.5*SIDE)
    bulk = pressure[:, 1:-1, 1:-1].mean(axis=(1, 2))
    G = -float(np.polyfit(x[keep], bulk[keep], 1)[0])
    port = audit['inlet_constraint_pressure_Pa']/(2.*SIDE)
    drag = sum(duct._drag(mu, velocity[0][:, 1:-1, 1:-1]))/(2.*SIDE**3)
    reference_G = reference['inlet_constraint_pressure_Pa']/(2.*SIDE)
    delta = abs((op.pack(velocity)-op.pack(u0))[op.free]).max()/op.inlet_speed
    if not np.isfinite([G, port, drag, delta]).all():
        raise RuntimeError('Nonfinite native comparison')
    return dict(case=label, map_increment_s=dt, iterations=len(history),
                residual=audit['nonlinear_residual'], mass_error=audit['relative_local_mass_defect'],
                flow_error=abs(float(flux[0][-1].sum())*op.rho/RATE-1.),
                wall_error_m_s=audit['max_wall_interpolation_residual_m_s'],
                gradient_Pa_m=G, port_over_length_Pa_m=port, drag_over_volume_Pa_m=drag,
                discrete_reference_Pa_m=reference_G,
                gradient_relative_to_discrete=abs(G/reference_G-1.),
                velocity_change_over_bulk=float(delta), force_defect=abs(port/drag-1.))


def evaluate(folder, n, source, compiler):
    g, duct, fields, native = setup(folder, n, source, compiler)
    try:
        mu = np.full(duct.shape, MU)
        varying = water_field(duct.shape)
        ref = duct.solve(varying)
        rows = []
        for dt in (.0005, .000125):
            rows.append(compare(g, duct, fields, native, mu, dt, 'original'))
            # Diagnostic ablation. Suppress ghost impulses but leave full port weights.
            control = NativeDuctStage(native, duct, MU)
            control.weight.fill(1.)
            rows.append(compare(g, duct, fields, control, mu, dt, 'whole_port_control'))
            rows.append(compare(g, duct, fields, NativeDuctStage(native, duct, MU),
                                mu, dt, 'physical_impulse'))
            rows.append(compare(g, duct, ref, NativeDuctStage(native, duct, MU, varying),
                                varying, dt, 'physical_impulse_variable_mu'))
        info = json.loads((folder/'build/provenance.json').read_bytes())
        return dict(n=n, exact_constant_Pa_m=gradient(), runs=rows,
                    upstream=info['original_sources'], compiled=info['compiled_sources'],
                    threads=native.parallel_audit['actual_team_threads'])
    finally:
        native.call('close')


def run(folder, source, compiler):
    import warnings
    from .water_duct import source_hashes
    files = ['lica_thermal/'+name for name in (
        'gyroid_native.py', 'gyroid_steady.py', 'gyroid_ibm.py', 'gyroid_exchanger.py',
        'pressure_direct.py', 'water_cht.py', 'water_duct.py', 'vof_flow.py',
        'vof.py', 'vof_momentum.py', 'water_200kPa.json')]
    files.extend(['tools/species_checks/native_duct.py', 'tools/species_checks/water_duct.py',
                  'tools/build_gyroid_native.py', 'tools/build_lica.py',
                  'tools/run_native_channel.py', 'src/gyroid_native_api.f90'])
    folder.mkdir(exist_ok=False, parents=True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always', RuntimeWarning)
        cases = [evaluate(folder/str(n), n, source, compiler) for n in (4, 8, 12)]
    # Do not store local installation or compiler paths in the comparison.
    issue = 'invalid value encountered in scalar divide'
    for w in caught:
        if (not issubclass(w.category, RuntimeWarning) or str(w.message) != issue
                or not w.filename.endswith('_nonlin.py')):
            raise RuntimeError('Unexpected warning during native comparison')
    for case in cases:
        if case['threads'] != 1:
            raise AssertionError('Unexpected thread allocation')
        for row in case['runs']:
            if (row['residual'] > 1.e-7 or max(row['mass_error'], row['flow_error']) > 1.e-8
                    or row['wall_error_m_s'] > 1.e-10):
                raise AssertionError('Physical or nonlinear check failed')
        for label in ('physical_impulse', 'physical_impulse_variable_mu'):
            a, b = [r for r in case['runs'] if r['case'] == label]
            for key in ('gradient_relative_to_discrete', 'force_defect', 'velocity_change_over_bulk'):
                if not b[key] < .35*a[key] or b[key] > .003:
                    raise AssertionError('Duct steady increment check failed')
    record = dict(scope='Native steady residual diagnostic, constant density, aligned square duct only.',
                  side_m=SIDE, length_m=2.*SIDE, flow_kg_s=RATE, density_kg_m3=WATER['rho_kg_m3'],
                  native_mu_Pa_s=MU, cases=cases,
                  scipy_scalar_divide_warning=bool(caught), source_sha256=source_hashes(files))
    with (folder/'comparison.json').open('x', encoding='utf8', newline='\n') as out:
        json.dump(record, out, indent=2, allow_nan=False)
        out.write('\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ('out', 'source', 'compiler'):
        parser.add_argument('--'+option, type=Path, required=True)
    args = parser.parse_args()
    run(args.out, args.source.resolve(), args.compiler.resolve())
