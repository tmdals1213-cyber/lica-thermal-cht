"""Serial entrance verification, continuing only after each preceding check passes.

An existing x-refinement runner may finish first. This controller never kills or
restarts that process, and never marks literature/SST/IBM validation complete.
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
from datetime import datetime, timezone, timedelta

os.environ.update(OMP_NUM_THREADS='2', OMP_DYNAMIC='FALSE',
                  OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lica_thermal.runner import atomic_json


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def owner_alive(record):
    import psutil
    if not record.get('active') or not record.get('runner_pid'):
        return False
    try:
        return abs(psutil.Process(record['runner_pid']).create_time()
                   - record['runner_create_time']) < 1e-3
    except psutil.NoSuchProcess:
        return False


def grid_levels(value):
    try:
        levels = [int(n) for n in value.split(',')]
    except ValueError as exc:
        raise argparse.ArgumentTypeError('Use comma-separated even cell counts') from exc
    if len(levels) < 2 or len(set(levels)) != len(levels) or any(
            n < 8 or n % 2 for n in levels):
        raise argparse.ArgumentTypeError('Need at least two distinct even cell counts >= 8')
    return sorted(levels)


def make_jobs(a, out, xrun):
    common = ['--source', str(a.source.resolve()), '--compiler', a.compiler,
              '--re', str(a.re), '--wall-seconds', '21600']
    steady = common + ['--dt', str(a.dt)]
    run_script = 'run_native_entrance_channel.py'
    compare_script = 'compare_native_entrance.py'
    yrun = out / 'y_refinement'
    nx = max(a.x_grids)
    short = xrun / f'nx{nx}_ny64'
    jobs = [
        ('x_comparison', compare_script,
         [str(xrun / f'nx{n}_ny64') for n in a.x_grids]
         + ['--axis', 'x', '--output', str(out / 'x_comparison.json')]),
        ('y_cases', run_script, steady + ['--output', str(yrun), '--grids',
                                        ','.join(f'{nx}x{ny}' for ny in a.y_grids if ny != 64)]),
        ('y_comparison', compare_script,
         [str(short if ny == 64 else yrun / f'nx{nx}_ny{ny}') for ny in a.y_grids]
         + ['--axis', 'y', '--output', str(out / 'y_comparison.json')]),
    ]
    times = []
    for level in range(3):
        folder = out / f'time_level_{level}'
        times.append(str(folder / 'nx64_ny64'))
        jobs.append((f'time_case_{level}', run_script, common +
                     ['--output', str(folder), '--grids', '64x64',
                      '--dt', str(a.dt / 2**level), '--transient-end', '.02']))
    jobs += [
        ('time_comparison', compare_script, times +
         ['--axis', 'dt', '--output', str(out / 'time_comparison.json')]),
        ('long_domain', run_script, steady +
         ['--output', str(out / 'long_domain'), '--grids', f'{2 * nx}x64',
          '--length-heights', '40']),
        ('length_comparison', compare_script,
         [str(short), str(out / f'long_domain/nx{2 * nx}_ny64'),
          '--axis', 'length', '--output', str(out / 'length_comparison.json')]),
    ]
    return jobs


def main():
    import psutil
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--compiler', required=True)
    p.add_argument('--x-run', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--re', type=float, default=50.)
    p.add_argument('--dt', type=float, default=.0002)
    p.add_argument('--x-grids', type=grid_levels, default=grid_levels('64,128,256'))
    p.add_argument('--y-grids', type=grid_levels, default=grid_levels('32,64,128'))
    a = p.parse_args()
    if not all(math.isfinite(v) and v > 0 for v in (a.re, a.dt)):
        p.error('Reynolds number and timestep must be positive and finite')
    if 64 not in a.y_grids:
        p.error('The y sequence must reuse the upstream Ny=64 case')
    proc = psutil.Process()
    proc.cpu_affinity(proc.cpu_affinity()[:2])
    if os.name == 'nt':
        proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    queue_file = ROOT / 'runs/active_entrance_verification.json'
    if queue_file.exists() and owner_alive(read(queue_file)):
        raise RuntimeError('An entrance verification controller is already active')
    out = a.output.resolve()
    xrun = a.x_run.resolve()
    out.mkdir(parents=True, exist_ok=False)
    owner = dict(active=True, run=str(out), runner_pid=os.getpid(),
                 runner_create_time=proc.create_time())
    atomic_json(queue_file, owner)
    jobs = make_jobs(a, out, xrun)
    tag = '' if a.re == 50 else f're{a.re:g}_'
    receipt = f'verification/native_entrance_{tag}sensitivity.json'
    flag_prefix = f'native_laminar_entrance_{tag}'
    manifest = [{'stage': name, 'command': [sys.executable,
                 str(ROOT / 'tools' / script), *args]} for name, script, args in jobs]
    source_hashes = {str(f.relative_to(ROOT)): hashlib.sha256(f.read_bytes()).hexdigest()
                     for base in ('src', 'lica_thermal', 'tools')
                     for f in (ROOT / base).rglob('*') if f.suffix in ('.f90', '.py')}
    atomic_json(out / 'manifest.json', dict(stages=manifest, source_sha256=source_hashes,
                                          upstream=str(xrun), cpu_limit=2,
                                          Re_H=a.re, dt_s=a.dt,
                                          x_grids=a.x_grids, y_grids=a.y_grids))
    checks = []
    started = time.perf_counter()
    active_file = ROOT / 'runs/active_run.json'

    def stopped():
        if (out / 'STOP_AFTER_STAGE').exists():
            raise RuntimeError('STOP_AFTER_STAGE requested; no next stage launched')

    def snapshot(state, stage, resources=None):
        atomic_json(out / 'status.json', dict(state=state, current_stage=stage,
                    stages=checks, controller_pid=os.getpid(), cpu_limit=2,
                    Re_H=a.re, last_resource_check=resources, complete_entrance_gate=False))
        atomic_json(queue_file, dict(owner, state=state, current_stage=stage))

    def project_status(state, stage, resources=None):
        overall = read(ROOT / 'status.json')
        native = read(active_file) if active_file.exists() else {}
        live = owner_alive(native)
        overall.update(updated_KST=datetime.now(timezone(timedelta(hours=9))).isoformat(),
                       state='native_entrance_verification_' + state,
                       active_verification_pipeline=str(out.relative_to(ROOT)),
                       entrance_verification_Re_H=a.re,
                       verification_stage=stage,
                       active_solvers=int(live and bool(native.get('solver_pid'))),
                       active_run=str(Path(native['run']).relative_to(ROOT)) if live else None,
                       next_incomplete_step=f'Finish Re_H={a.re:g} laminar entrance sensitivity checks; '
                           'then matched independent entrance reference and SST entrance')
        if resources:
            overall['last_resource_check'] = resources
        for done in checks:
            if done['passed'] and done['stage'].endswith('_comparison'):
                axis = done['stage'].removesuffix('_comparison')
                overall[flag_prefix + axis + '_sensitivity_verified'] = True
                if axis == 'x':
                    overall[flag_prefix + 'xrefine_verified'] = True
        if state == 'complete':
            overall[flag_prefix + 'sensitivity_verified'] = True
            if receipt not in overall['results']:
                overall['results'].append(receipt)
        atomic_json(ROOT / 'status.json', overall)

    try:
        snapshot('waiting_for_upstream', 'x_refinement')
        project_status('waiting_for_upstream', 'x_refinement')
        while active_file.exists() and owner_alive(read(active_file)):
            active = read(active_file)
            if Path(active['run']).resolve() != xrun:
                raise RuntimeError('A different native runner is active; no jobs launched')
            stopped()
            time.sleep(5)
        if read(xrun / 'status.json').get('state') != 'complete':
            raise RuntimeError('Upstream x-refinement did not complete successfully')
        for nx in a.x_grids:
            cfg = read(xrun / f'nx{nx}_ny64/case.json')
            if (cfg['shape'] != [nx, 64, 4]
                    or not math.isclose(cfg['Re_H'], a.re, rel_tol=1e-12)
                    or not math.isclose(cfg['dt_s'], a.dt, rel_tol=1e-12)
                    or not math.isclose(cfg['length_m'] / cfg['height_m'], 20., rel_tol=1e-12)):
                raise RuntimeError('Upstream case does not match requested Re/dt/grid/domain')
        for job in manifest:
            stopped()
            if active_file.exists() and owner_alive(read(active_file)):
                raise RuntimeError('Another native runner became active; serial work stopped')
            # Recheck exact source identity between long stages. A future edit
            # requires a reviewed new campaign rather than silently mixed code.
            for relative, digest in source_hashes.items():
                if hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() != digest:
                    raise RuntimeError('Source changed during campaign: ' + relative)
            resource = dict(checked_KST=datetime.now(timezone(timedelta(hours=9))).isoformat(),
                            cpu_percent=psutil.cpu_percent(interval=1),
                            available_memory_GiB=psutil.virtual_memory().available / 2**30,
                            analysis_cpu_limit_used=2)
            if resource['available_memory_GiB'] < 8:
                raise RuntimeError('Less than 8 GiB available; no next stage launched')
            name = job['stage']
            snapshot('running', name, resource)
            project_status('running', name, resource)
            tick = time.perf_counter()
            with (out / (name + '.log')).open('w', encoding='utf-8') as log:
                child = subprocess.Popen(job['command'], cwd=ROOT, stdout=log,
                                         stderr=subprocess.STDOUT)
                atomic_json(queue_file, dict(owner, state='running', current_stage=name,
                            child_pid=child.pid,
                            child_create_time=psutil.Process(child.pid).create_time()))
                while True:
                    try:
                        code = child.wait(timeout=15)
                        break
                    except subprocess.TimeoutExpired:
                        project_status('running', name, resource)
            checks.append(dict(stage=name, passed=code == 0,
                               elapsed_s=time.perf_counter() - tick, returncode=code))
            if code:
                raise RuntimeError(f'{name} failed; later stages were not launched')
            print(json.dumps(checks[-1]), flush=True)
        receipts = {axis: read(out / f'{label}_comparison.json')
                    for axis, label in [('x', 'x'), ('y', 'y'), ('dt', 'time'),
                                        ('length', 'length')]}
        if not all(r.get('passed') for r in receipts.values()):
            raise RuntimeError('One sensitivity receipt did not pass')
        report = dict(passed=True, stages=checks, sensitivities=receipts,
                      elapsed_s=time.perf_counter() - started, cpu_limit=2, Re_H=a.re,
                      complete_entrance_gate=False,
                      scope=f'Native planar laminar Re_H={a.re:g}: independent x/y/time/domain sensitivity. '
                            'Matched independent entrance reference and SST entrance remain pending.')
        atomic_json(out / 'result.json', report)
        atomic_json(ROOT / receipt, report)
        snapshot('complete', None)
        project_status('complete', None)
    except BaseException as exc:
        atomic_json(out / 'status.json', dict(state='failed', error=str(exc),
                    stages=checks, complete_entrance_gate=False, cpu_limit=2))
        project_status('failed', None)
        raise
    finally:
        atomic_json(queue_file, dict(owner, active=False))


if __name__ == '__main__':
    main()
