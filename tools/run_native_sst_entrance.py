"""Uniform-inlet SST development using the unchanged verified native open driver.

Inlet k and omega are explicit verification assumptions. The accepted periodic
solution supplies the target bulk flow and far-field comparison, not the inlet
velocity profile. Single-case success does not accept the complete RANS gate.
"""
from pathlib import Path
import argparse
import hashlib
import json
import math
import os
import struct
import subprocess
import sys
import time

os.environ.update(OMP_NUM_THREADS='2', OMP_DYNAMIC='FALSE', OMP_STACKSIZE='32M',
                  OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from lica_thermal.runner import atomic_json
from lica_thermal.native_channel_audit import audit_channel
from run_native_open_sst import build


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare_reference(source, half_grid, requested_bulk=None):
    """Verify native reference balance and retain an exact requested inlet Ub."""
    original = load(source/'case.json'); result = load(source/'result.json')
    if not result.get('passed') or not result.get('converged'):
        raise ValueError('Periodic reference is not accepted and converged')
    if original['model'] != 'SST-2003m' or original['ny'] != 2*half_grid:
        raise ValueError('Periodic reference model/grid differs')
    if sha(source/'grid.dat') != original['grid_sha256']:
        raise ValueError('Periodic reference grid changed')
    provenance = load(source.parent/'build/provenance.json')
    for name, digest in provenance['compiled_source_sha256'].items():
        if sha(source.parent/'build'/f'{name}.f90') != digest:
            raise ValueError(f'Periodic reference source changed: {name}')
    reference = np.loadtxt(source/'rans_profile.csv', delimiter=',', skiprows=1)
    y = np.fromstring((source/'grid.dat').read_text().splitlines()[3], sep=' ') * .02
    if (len(y) != 2*half_grid+1 or reference.shape != (2*half_grid,5)
            or not np.isfinite(y).all() or np.any(np.diff(y) <= 0) or y[0] != 0
            or not np.isfinite(reference).all() or np.any(reference[:,1:4] <= 0)
            or np.any(reference[:,4] < 0)):
        raise ValueError('Invalid periodic reference fields or grid')
    balance = audit_channel(y, reference, np.loadtxt(source/'rans_closure.csv', delimiter=','),
                            original['nu_m2_s'], original['acceleration_m_s2'],
                            np.loadtxt(source/'profile_symmetry.dat'))
    if not balance['passed']:
        raise ValueError('Periodic reference fails recomputed stationary balance')
    reference_bulk = float(np.average(reference[:,1], weights=np.diff(y)))
    if abs(reference_bulk/result['bulk_velocity_m_s']-1) > 1e-12:
        raise ValueError('Periodic bulk receipt differs from actual fields')
    bulk = reference_bulk if requested_bulk is None else requested_bulk
    if not math.isfinite(bulk) or bulk <= 0:
        raise ValueError('Requested bulk velocity must be positive and finite')
    mismatch = abs(reference_bulk/bulk-1)
    if mismatch > 1e-6:
        raise ValueError('Periodic reference does not match requested bulk velocity within 1e-6')
    metadata = dict(inlet_bulk_source='periodic reference' if requested_bulk is None else 'explicit fixed operating point',
        periodic_bulk_velocity_m_s=reference_bulk, reference_bulk_relative_mismatch=mismatch,
        reference_bulk_mismatch_limit=1e-6, reference_profile_scaled=False,
        periodic_stationary_balance=balance,
        periodic_evidence_sha256={name:sha(source/name) for name in
            ['case.json','result.json','grid.dat','rans_profile.csv','rans_closure.csv','profile_symmetry.dat']})
    return original, reference, y, bulk, metadata


def archive_checkpoint(folder):
    """Copy stable complete generations; never change the live restart file."""
    path = folder/'open_sst_checkpoint.bin'
    if not path.exists(): return
    before=path.stat();data=path.read_bytes();after=path.stat()
    if (before.st_size,before.st_mtime_ns)!=(after.st_size,after.st_mtime_ns) or len(data)<136:return
    cfg=load(folder/'case.json');dims=struct.unpack_from('<6q',data,72)
    if data[:8]!=b'SSTOPN01' or list(dims)!=cfg['shape']+cfg['checkpoint_build_layout']:return
    signature=(folder/'benchmark.in').read_text().splitlines()[1].strip()
    if data[8:72].decode('ascii').strip()!=signature:return
    nc=math.prod(dims[:3]);nv=math.prod(m+1 for m in dims[3:])
    if len(data)!=136+8*(3*nv+3*nc):return
    values=np.frombuffer(data,dtype='<f8',offset=136)
    if not np.isfinite(values).all():return
    kfield=values[-2*nc:-nc];omega=values[-nc:]
    if cfg.get('geometry',{}).get('type')=='whole_cell_solid':
        mask=np.loadtxt(folder/'native_geometry.dat',skiprows=1)[:,0].astype(bool)
        if mask.size!=nc or not mask.any() or kfield[mask].min()<=0 or kfield.min()<0 or omega.min()<=0:return
    elif kfield.min()<=0 or omega.min()<=0:return
    step,native_time=struct.unpack_from('<qd',data,120)
    if step<1 or abs(native_time*.1-step*cfg['dt_s'])>1e-8:return
    archive=folder/'checkpoint_archive';archive.mkdir(exist_ok=True)
    target=archive/f'step{step:06}.bin'
    if target.exists():return
    temp=target.with_suffix('.tmp');temp.write_bytes(data);temp.replace(target)
    atomic_json(target.with_suffix('.json'),dict(step=step,time_s=native_time*.1,
        sha256=hashlib.sha256(data).hexdigest(),signature=signature,dimensions=list(dims),
        scope='Validated stable checkpoint generation; this monitor does not exercise restoration.'))


def audit(folder):
    cfg = load(folder / 'case.json')
    nx, ny, nz = cfg['shape']
    raw = np.loadtxt(folder / 'open_sst_fields.csv', delimiter=',', skiprows=1)
    if raw.shape != (nx * ny * nz, 11) or not np.isfinite(raw).all():
        raise ValueError('Incomplete or nonfinite native SST fields')
    field = raw.reshape(nx, ny, nz, 11, order='F')
    planar = field.mean(axis=2)
    reference = np.loadtxt(folder / 'reference_profile.csv', delimiter=',', skiprows=1)
    dy = np.diff(np.array((folder / 'grid.dat').read_text().splitlines()[3].split(), float) * .02)
    x, y = planar[:, 0, 0], planar[0, :, 1]
    bulk, length, h = (cfg[k] for k in ('bulk_velocity_m_s', 'length_m', 'height_m'))
    if not np.allclose(y, reference[:, 0], rtol=0, atol=1e-12 * h):
        raise ValueError('Periodic reference and entrance wall-normal grids differ')
    downstream = (x >= .8 * length) & (x <= .9 * length)
    fit = (x >= .6 * length) & (x <= .9 * length)
    if downstream.sum() < 2 or fit.sum() < 2:
        raise ValueError('Insufficient downstream comparison stations')
    metrics, profiles = {}, {}
    for col, rc, name in ((3, 1, 'velocity'), (8, 2, 'k'), (9, 3, 'omega'), (10, 4, 'eddy_viscosity')):
        expected = reference[:, rc]
        scale = np.sum(dy * expected**2)
        profiles[name] = np.sqrt(np.sum(dy * (planar[:, :, col] - expected)**2, axis=1) / scale)
        metrics[name] = float(np.sqrt(np.sum(dy * (planar[downstream, :, col].mean(axis=0) - expected)**2) / scale))
    section_bulk = np.average(planar[:, :, 3], weights=dy, axis=1)
    section_p = np.average(planar[:, :, 6], weights=dy, axis=1)
    gradient = -float(np.polyfit(x[fit], section_p[fit], 1)[0])
    target_gradient = cfg['rho_kg_m3'] * cfg['reference_pressure_acceleration_m_s2']
    wall_distance = np.array([y[0], h - y[-1]])
    wall_tau_over_rho = cfg['nu_m2_s'] * planar[:, [0, -1], 3] / wall_distance
    wall_yplus = wall_distance * np.sqrt(abs(wall_tau_over_rho)) / cfg['nu_m2_s']
    identity = float(abs(raw[:, 6] - raw[:, 7] - 2 * cfg['rho_kg_m3'] * raw[:, 8] / 3).max())
    complete = (folder / 'completion.dat').read_text().split()
    with (folder / 'open_sst_checkpoint.bin').open('rb') as f:
        head = f.read(136)
    if (head[:8] != b'SSTOPN01'
            or head[8:72].decode().strip() != (folder / 'benchmark.in').read_text().splitlines()[1].strip()
            or list(struct.unpack_from('<6q', head, 72)) != cfg['shape'] + cfg['checkpoint_build_layout']):
        raise ValueError('Checkpoint does not match the entrance case')
    step, native_time = struct.unpack_from('<qd', head, 120)
    result = dict(converged=complete[0] == 'T', steps=int(complete[1]), time_s=native_time * .1,
        max_step_change=float(complete[2]), max_divergence_1_s=float(complete[3]),
        max_relative_flux_defect=float(complete[4]), max_scalar_flux_defect=float(complete[5]),
        minimum_k_m2_s2=float(complete[6]), minimum_omega_1_s=float(complete[7]),
        extra_pressure_defect_corrections=int(complete[8]),
        minimum_outlet_velocity_during_run_m_s=float(complete[9]),
        steps_with_outlet_backflow=int(complete[10]),
        maximum_reverse_outlet_flux_over_inlet_flux=float(complete[11]),
        final_minimum_outlet_velocity_m_s=float(complete[12]),
        bulk_relative_error_max=float(abs(section_bulk / bulk - 1).max()),
        farfield_profile_relative_L2=metrics,
        farfield_modified_pressure_gradient_Pa_m=gradient,
        reference_modified_pressure_gradient_Pa_m=target_gradient,
        farfield_pressure_gradient_relative_error=abs(gradient / target_gradient - 1),
        maximum_first_cell_yplus=float(wall_yplus.max()),
        farfield_wall_Cf= (2 * wall_tau_over_rho[downstream].mean(axis=0) / bulk**2).tolist(),
        wall_metric_method='First-cell velocity divided by wall distance; molecular wall stress',
        pressure_static_modified_identity_error_Pa=identity,
        max_transverse_velocity_m_s=float(abs(planar[:, :, 4]).max()),
        streamwise_velocity_variation_over_bulk=float(np.max(np.sqrt(np.average(
            (planar[:, :, 3] - planar[-1, :, 3])**2, weights=dy, axis=1))) / bulk),
        velocity_symmetry_error_over_bulk=float(abs(planar[:, :, 3] - planar[:, ::-1, 3]).max() / bulk),
        spanwise_velocity_variation_over_bulk=float(np.ptp(field[:, :, :, 3:6], axis=2).max() / bulk),
        shape=cfg['shape'], Re_H=cfg['Re_H'], analysis_mode=cfg['analysis_mode'],
        native_momentum_pressure_k_omega_executed=True, complete_entrance_gate=False)
    if step != result['steps'] or not math.isclose(result['time_s'], step * cfg['dt_s'], rel_tol=1e-11):
        raise ValueError('Checkpoint and actual end time differ')
    conserved = (result['max_divergence_1_s'] < 1e-7 and result['max_relative_flux_defect'] < 1e-8
                 and result['max_scalar_flux_defect'] < 1e-8 and result['bulk_relative_error_max'] < 1e-8)
    integrity = (conserved and result['minimum_k_m2_s2'] > 0 and result['minimum_omega_1_s'] > 0
                 and identity < 1e-9 and result['velocity_symmetry_error_over_bulk'] < 1e-7
                 and result['spanwise_velocity_variation_over_bulk'] < 1e-7)
    development = (result['max_transverse_velocity_m_s'] > 1e-6 * bulk
                   and result['streamwise_velocity_variation_over_bulk'] > .001)
    farfield = (metrics['velocity'] < .02 and max(metrics[k] for k in ('k', 'omega', 'eddy_viscosity')) < .1
                and result['farfield_pressure_gradient_relative_error'] < .05
                and result['maximum_first_cell_yplus'] < 1)
    result.update(integrity_passed=bool(integrity), spatial_development_detected=bool(development),
                  steady_farfield_passed=bool(result['converged'] and farfield),
                  scope='Single native SST developing entrance case; x/y/time/domain and inlet-turbulence '
                        'sensitivity remain separate. Three-dimensional storage is a planar verification fixture.')
    if cfg['analysis_mode'] == 'fixed_time_transient':
        result['passed'] = bool(integrity and not result['converged']
                                and abs(result['time_s'] - cfg['transient_end_s']) < 1e-12)
        result['scope'] = 'Native uniform-inlet SST integration snapshot: positivity, conservation, symmetry and fixed end time only; not steady entrance acceptance.'
    else:
        result['passed'] = bool(integrity and development and result['steady_farfield_passed'])
    table = np.column_stack((x, x / h, section_bulk / bulk, section_p,
                              *(profiles[name] for name in ('velocity', 'k', 'omega', 'eddy_viscosity'))))
    np.savetxt(folder / 'entrance_sections.csv', table, delimiter=',', comments='', fmt='%.15g',
               header='x_m,x_over_H,bulk_over_inlet,modified_pressure_Pa,U_profile_error,k_profile_error,omega_profile_error,nut_profile_error')
    return result


def main():
    import psutil
    proc = psutil.Process(); proc.cpu_affinity(proc.cpu_affinity()[:2])
    if os.name == 'nt': proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, required=True); p.add_argument('--compiler', required=True)
    p.add_argument('--periodic-run', type=Path, required=True); p.add_argument('--output', type=Path, required=True)
    p.add_argument('--half-grid', type=int, default=64); p.add_argument('--nx', type=int, default=32)
    p.add_argument('--length-heights', type=float, default=40.)
    p.add_argument('--inlet-k', type=float, required=True); p.add_argument('--inlet-omega', type=float, required=True)
    p.add_argument('--dt', type=float, default=.00005); p.add_argument('--max-steps', type=int, default=10000)
    p.add_argument('--transient-end', type=float); p.add_argument('--wall-seconds', type=float, default=43200)
    p.add_argument('--outlet-backflow-reference', action='store_true')
    p.add_argument('--bulk-velocity', type=float, help='Exact inlet mean speed; accepted periodic reference must match within 1e-6, without scaling its fields')
    a = p.parse_args()
    if (a.nx < 20 or a.half_grid < 8 or a.max_steps < 1
            or not all(math.isfinite(v) and v > 0 for v in (a.dt, a.length_heights, a.inlet_k, a.inlet_omega, a.wall_seconds))):
        p.error('Invalid positive controls or insufficient resolution')
    if a.transient_end is not None:
        if not math.isfinite(a.transient_end) or a.transient_end <= 0: p.error('Invalid transient end time')
        a.max_steps = round(a.transient_end / a.dt)
        if a.max_steps < 1 or abs(a.max_steps * a.dt - a.transient_end) > 1e-12: p.error('End time requires integral steps')
    for name in ('active_run.json', 'active_entrance_verification.json', 'active_matched_bulk.json'):
        path = ROOT / 'runs' / name
        if path.exists():
            old = load(path)
            if old.get('active'):
                try: other = psutil.Process(old['runner_pid'])
                except psutil.NoSuchProcess: continue
                if abs(other.create_time() - old['runner_create_time']) < 1e-3:
                    raise RuntimeError('Another native runner/controller is active')
    source = a.periodic_run.resolve() / f'half_ny{a.half_grid}'
    original, reference, y, bulk, reference_metadata = prepare_reference(source, a.half_grid, a.bulk_velocity)
    h = float(y[-1] - y[0])
    length = h * a.length_heights
    out = a.output.resolve(); out.mkdir(parents=True, exist_ok=False)
    active = ROOT / 'runs/active_run.json'
    owner = dict(active=True, run=str(out), runner_pid=proc.pid, runner_create_time=proc.create_time())
    atomic_json(active, owner)
    env = os.environ.copy(); env['PATH'] = str(Path(a.compiler).parent) + os.pathsep + env.get('PATH', '')
    start = time.perf_counter()
    try:
        atomic_json(out / 'status.json', dict(state='building', active_solvers=0, cpu_limit=2))
        exe = build(a.source, a.compiler, out / 'build', env, a.nx, a.half_grid)
        provenance = load(out / 'build/provenance.json')
        folder = out / f'nx{a.nx}_halfny{a.half_grid}'; folder.mkdir()
        (folder / 'reference_profile.csv').write_bytes((source / 'rans_profile.csv').read_bytes())
        np.savetxt(folder / 'inlet.dat', np.full(len(y) - 1, bulk), fmt='%.17g')
        np.savetxt(folder / 'turbulence_inlet.dat', np.tile([a.inlet_k, a.inlet_omega], (len(y) - 1, 1)), fmt='%.17g')
        inputs = ['grid.dat', 'inlet.dat', 'turbulence_inlet.dat', 'reference_profile.csv']
        if a.outlet_backflow_reference:
            np.savetxt(folder / 'outlet_turbulence.dat', reference[:, 2:4], fmt='%.17g'); inputs.append('outlet_turbulence.dat')
        edges = [np.linspace(0, length, a.nx + 1), y, np.linspace(0, h, 5)]
        with (folder / 'grid.dat').open('w') as f:
            f.write(f'{a.nx+1} {len(y)} 5\n{length/.02:.17g} {h/.02:.17g} {h/.02:.17g}\n')
            for edge in edges: f.write(' '.join(f'{v/.02:.17g}' for v in edge) + '\n')
        cfg = dict(model='SST-2003m', mode='uniform_entrance', shape=[a.nx, len(y)-1, 4],
            height_m=h, length_m=length, span_m=h, bulk_velocity_m_s=bulk,
            nu_m2_s=original['nu_m2_s'], rho_kg_m3=original['rho_kg_m3'],
            Re_H=bulk*h/original['nu_m2_s'], dt_s=a.dt, inlet_k_m2_s2=a.inlet_k, inlet_omega_1_s=a.inlet_omega,
            inlet_turbulence_scope='Explicit uniform verification assumptions, not measurements or universal defaults',
            reference_pressure_acceleration_m_s2=original['acceleration_m_s2'], body_acceleration_applied=False,
            initialization='Uniform inlet-compatible U/k/omega, zero V/W, developed linear pressure estimate only',
            analysis_mode='steady' if a.transient_end is None else 'fixed_time_transient', transient_end_s=a.transient_end,
            pressure_variable='p_modified = p_static + 2*rho*k/3',
            boundary_scope='Uniform U/k/omega inlet; no-slip y; periodic z; modified-pressure outlet, zero scalar diffusive outlet flux',
            outlet_backflow_reference_prescribed=a.outlet_backflow_reference,
            periodic_reference=str(source), periodic_reference_sha256=sha(source/'rans_profile.csv'),
            runner_sha256=sha(Path(__file__)),
            input_sha256={name: sha(folder/name) for name in inputs},
            checkpoint_build_layout=[a.nx+1, len(y), 5], compiled_source_sha256=provenance['compiled_source_sha256'])
        cfg.update(reference_metadata)
        atomic_json(folder / 'case.json', cfg)
        signature = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()
        (folder / 'benchmark.in').write_text(f"{a.dt} {a.max_steps} {cfg['nu_m2_s']} {cfg['rho_kg_m3']} 1 1 1 1 {cfg['reference_pressure_acceleration_m_s2']}\n{signature}\n")
        atomic_json(out / 'status.json', dict(state='running', active_solvers=1, cpu_limit=2, case=folder.name))
        with (folder / 'solver.log').open('w') as log, subprocess.Popen([str(exe)], cwd=folder, env=env, stdout=log, stderr=subprocess.STDOUT) as child:
            atomic_json(active, dict(owner, solver_pid=child.pid, case_folder=str(folder)))
            deadline = time.monotonic()+a.wall_seconds
            try:
                while True:
                    remaining = deadline-time.monotonic()
                    if remaining <= 0:raise subprocess.TimeoutExpired(str(exe),a.wall_seconds)
                    try:code = child.wait(timeout=min(30,remaining));break
                    except subprocess.TimeoutExpired:archive_checkpoint(folder)
            except subprocess.TimeoutExpired:
                (folder / 'STOP_AFTER_STEP').write_text('Watchdog: checkpoint is not acceptance.\n')
                try: child.wait(timeout=60)
                except subprocess.TimeoutExpired: child.kill(); child.wait()
                raise RuntimeError('SST entrance watchdog reached; case retained')
            if code: raise subprocess.CalledProcessError(code, str(exe))
        archive_checkpoint(folder)
        result = audit(folder); atomic_json(folder / 'result.json', result)
        print(json.dumps(result, indent=2), flush=True)
        if not result['passed']: raise RuntimeError('Single-case SST entrance checks failed; fields retained')
        atomic_json(out / 'status.json', dict(state='complete', active_solvers=0, cpu_limit=2,
            elapsed_s=time.perf_counter()-start, result=result, complete_entrance_gate=False))
    except BaseException as exc:
        atomic_json(out / 'status.json', dict(state='failed', active_solvers=0, cpu_limit=2, error=str(exc), complete_entrance_gate=False))
        raise
    finally:
        atomic_json(active, dict(owner, active=False, solver_pid=None))


if __name__ == '__main__':
    main()
