"""Run an input-driven native LICA/SST channel without a benchmark reference.

The current application geometry is a rectangular channel: x inlet/outlet,
no-slip y walls, periodic z. General IBM, EARSM and variable-density coupling
remain separate implementation tasks. Runtime success is not accuracy validation.
"""
from pathlib import Path
import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time

os.environ.update(OMP_NUM_THREADS='2', OMP_DYNAMIC='FALSE', OMP_STACKSIZE='32M',
                  OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import psutil
from lica_thermal.runner import atomic_json
from run_native_open_sst import build
from run_native_sst_entrance import archive_checkpoint


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def positive(value, name):
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f'{name} must be positive and finite')
    return value


def integer(value, name, minimum):
    if isinstance(value, bool) or int(value) != value or value < minimum:
        raise ValueError(f'{name} must be an integer >= {minimum}')
    return int(value)


def validate(spec):
    if spec['schema_version'] != 1 or spec['units'] != 'SI':
        raise ValueError('Explicit SI schema version 1 required')
    if spec['model'] != 'SST-2003m':
        raise NotImplementedError('This native application currently implements SST-2003m only; EARSM is pending')
    if spec['geometry']['type'] != 'rectangular_channel':
        raise NotImplementedError('General shared-surface IBM geometry is pending')
    if spec.get('density_coupling', 'constant') != 'constant':
        raise NotImplementedError('Variable-density mass/momentum coupling is pending')
    if spec.get('energy') is not None or spec.get('bodies'):
        raise NotImplementedError('Native application energy and solid-region connection are pending')
    mesh, geo, fluid, inlet, solve = (spec[k] for k in ('mesh', 'geometry', 'fluid', 'inlet', 'solve'))
    nx, ny, nz = [integer(v, 'mesh.cells', 4) for v in mesh['cells']]
    if ny % 2 or nz != 4 or nx*ny*nz > 2_000_000:
        raise ValueError('Current build requires even Ny, Nz=4 and <=2 million cells')
    length, height, span = [positive(geo[k], k) for k in ('length_m', 'height_m', 'span_m')]
    stretch = float(mesh.get('y_stretch', 0))
    if not math.isfinite(stretch) or not 0 <= stretch <= 4:
        raise ValueError('y_stretch must be finite within [0,4]')
    for source, keys in [(fluid, ('nu_m2_s', 'rho_kg_m3')),
                         (inlet, ('velocity_m_s', 'k_m2_s2', 'omega_1_s')),
                         (solve, ('dt_s', 'wall_seconds', 'change_tolerance'))]:
        for key in keys:
            positive(source[key], key)
    for key, minimum in [('max_steps', 1), ('stable_steps', 1), ('minimum_steps', 0)]:
        integer(solve[key], key, minimum)
    if solve['mode'] not in ('steady', 'transient'):
        raise ValueError('solve.mode must be steady or transient')
    if spec['outlet']['type'] != 'modified_pressure_zero':
        raise NotImplementedError('Current native outlet has zero modified pressure increment')
    if spec['walls'] != 'no_slip_y' or spec['span_boundary'] != 'periodic':
        raise NotImplementedError('Current native fixture requires no-slip y and periodic z')
    back = spec['outlet'].get('backflow')
    if back is not None:
        positive(back['k_m2_s2'], 'backflow k'); positive(back['omega_1_s'], 'backflow omega')
    r = np.linspace(-1., 1., ny+1)
    y = height*(1 + (r if stretch == 0 else np.tanh(stretch*r)/np.tanh(stretch)))/2
    return [np.linspace(0, length, nx+1), y, np.linspace(0, span, nz+1)]


def execute(spec_path, source, compiler, out):
    proc = psutil.Process(); proc.cpu_affinity(proc.cpu_affinity()[:2])
    if os.name == 'nt': proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    for filename in ('active_run.json', 'active_entrance_verification.json', 'active_matched_bulk.json'):
        p = ROOT/'runs'/filename
        if not p.exists(): continue
        owner = load(p)
        if owner.get('active'):
            try: other = psutil.Process(owner['runner_pid'])
            except psutil.NoSuchProcess: continue
            if abs(other.create_time()-owner['runner_create_time']) < .001:
                raise RuntimeError('Another native runner/controller owns the project')
    spec = load(spec_path); edges = validate(spec)
    nx, ny, nz = spec['mesh']['cells']; inlet = spec['inlet']; solve = spec['solve']; fluid = spec['fluid']
    out.mkdir(parents=True, exist_ok=False)
    owner = dict(active=True, run=str(out), runner_pid=proc.pid, runner_create_time=proc.create_time())
    active = ROOT/'runs/active_run.json'; atomic_json(active, owner)
    env = os.environ.copy(); env['PATH'] = str(Path(compiler).parent)+os.pathsep+env.get('PATH', '')
    started = time.monotonic()
    try:
        atomic_json(out/'input.json', spec)
        atomic_json(out/'status.json', dict(state='building', active_solvers=0, cpu_limit=2))
        exe = build(source, compiler, out/'build', env, nx, ny//2)
        folder = out/'case'; folder.mkdir()
        with (folder/'grid.dat').open('w') as f:
            f.write(f'{nx+1} {ny+1} {nz+1}\n')
            f.write(' '.join(f'{e[-1]/.02:.17g}' for e in edges)+'\n')
            for edge in edges: f.write(' '.join(f'{v/.02:.17g}' for v in edge)+'\n')
        np.savetxt(folder/'inlet.dat', np.full(ny, inlet['velocity_m_s']), fmt='%.17g')
        np.savetxt(folder/'turbulence_inlet.dat', np.tile([inlet['k_m2_s2'], inlet['omega_1_s']], (ny, 1)), fmt='%.17g')
        inputs = ['grid.dat', 'inlet.dat', 'turbulence_inlet.dat', 'run_control.in', 'convergence_scales.in']
        back = spec['outlet'].get('backflow')
        if back is not None:
            np.savetxt(folder/'outlet_turbulence.dat', np.tile([back['k_m2_s2'], back['omega_1_s']], (ny, 1)), fmt='%.17g')
            inputs.append('outlet_turbulence.dat')
        (folder/'run_control.in').write_text(f"{solve['mode']}\n{solve['change_tolerance']:.17g} {solve['stable_steps']} {solve['minimum_steps']}\n")
        scales = [inlet['velocity_m_s'], inlet['k_m2_s2'], inlet['omega_1_s'], fluid['rho_kg_m3']*inlet['velocity_m_s']**2]
        (folder/'convergence_scales.in').write_text(' '.join(f'{v:.17g}' for v in scales)+'\n')
        # This positive scale is used only by the legacy initializer. fp=0 means
        # zero initial pressure; no forcing or analytic pressure loss is supplied.
        initial_scale = inlet['velocity_m_s']**2/spec['geometry']['height_m']
        config = dict(spec, shape=[nx, ny, nz], dt_s=solve['dt_s'], checkpoint_build_layout=[nx+1, ny+1, nz+1],
                      reference_solution_required=False, initial_pressure_Pa=0, body_acceleration_applied=False,
                      convergence_scales=scales, input_sha256={n:sha(folder/n) for n in inputs},
                      compiled_source_sha256=load(out/'build/provenance.json')['compiled_source_sha256'])
        atomic_json(folder/'case.json', config)
        signature = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
        (folder/'benchmark.in').write_text(f"{solve['dt_s']:.17g} {solve['max_steps']} {fluid['nu_m2_s']:.17g} {fluid['rho_kg_m3']:.17g} 1 1 1 0 {initial_scale:.17g}\n{signature}\n")
        atomic_json(out/'command.json', dict(executable=str(exe), cwd=str(folder), cpu_limit=2, priority='below_normal'))
        atomic_json(out/'status.json', dict(state='running', active_solvers=1, cpu_limit=2, analysis_mode=solve['mode']))
        with (folder/'solver.log').open('w') as log, subprocess.Popen([str(exe)], cwd=folder, env=env, stdout=log, stderr=subprocess.STDOUT) as child:
            atomic_json(active, dict(owner, solver_pid=child.pid, case_folder=str(folder)))
            deadline = time.monotonic()+solve['wall_seconds']
            while True:
                remaining = deadline-time.monotonic()
                if remaining <= 0:
                    (folder/'STOP_AFTER_STEP').write_text('Runtime watchdog: save state, not convergence.\n')
                    try: child.wait(timeout=60)
                    except subprocess.TimeoutExpired: child.kill(); child.wait()
                    raise RuntimeError('Runtime watchdog expired; checkpoint retained')
                try: code = child.wait(timeout=min(30, remaining)); break
                except subprocess.TimeoutExpired: archive_checkpoint(folder)
            if code: raise subprocess.CalledProcessError(code, str(exe))
        archive_checkpoint(folder)
        fields = np.loadtxt(folder/'open_sst_fields.csv', delimiter=',', skiprows=1)
        if fields.shape != (nx*ny*nz, 11) or not np.isfinite(fields).all():
            raise RuntimeError('Incomplete or nonfinite native fields')
        c = (folder/'completion.dat').read_text().split()
        integrity = (float(c[3]) < 1e-7 and float(c[4]) < 1e-8 and float(c[5]) < 1e-8
                     and fields[:,8:10].min() > 0)
        converged = c[0] == 'T'
        finished = converged if solve['mode'] == 'steady' else int(c[1]) == solve['max_steps']
        report = dict(state='complete' if integrity and finished else 'step_limit_reached' if integrity else 'failed',
                      analysis_mode=solve['mode'], execution_integrity_passed=bool(integrity), requested_run_complete=finished,
                      steady_converged=converged, steps=int(c[1]), max_step_change=float(c[2]),
                      max_divergence_1_s=float(c[3]), relative_flux_defect=float(c[4]), scalar_flux_defect=float(c[5]),
                      minimum_k_m2_s2=float(fields[:,8].min()), minimum_omega_1_s=float(fields[:,9].min()),
                      active_solvers=0, elapsed_s=time.monotonic()-started,
                      model_accuracy_validated=False, reference_solution_used=False,
                      energy_implemented=False, variable_density_coupled=False, solids_coupled=False,
                      scope='Native LICA/SST rectangular-channel runtime. Pseudo-transient steady iteration or fixed-step transient. No benchmark agreement gate; no general IBM claim.')
        atomic_json(folder/'result.json', report); atomic_json(out/'status.json', report)
        return report
    except BaseException as exc:
        atomic_json(out/'status.json', dict(state='failed', active_solvers=0, error=str(exc)))
        raise
    finally:
        atomic_json(active, dict(owner, active=False, solver_pid=None))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--case', type=Path, required=True)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--compiler', required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    result = execute(a.case.resolve(), a.source.resolve(), a.compiler, a.output.resolve())
    print(json.dumps(result, indent=2), flush=True)
    if not result['execution_integrity_passed'] or not result['requested_run_complete']: sys.exit(2)


if __name__ == '__main__':
    main()
