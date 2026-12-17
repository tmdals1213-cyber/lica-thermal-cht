"""Locate entrance-pilot discrepancies in saved native fields; never accept a run.

This postprocessor does not change inputs, native fields or acceptance receipts.
All color maps represent computed quantities, and diagnostics retain their scope.
"""
from pathlib import Path
import argparse
import hashlib
import json
import os

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '2')
import numpy as np


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def diagnose(case, output):
    cfg = json.loads((case / 'case.json').read_text(encoding='utf-8'))
    result = json.loads((case / 'result.json').read_text(encoding='utf-8'))
    for name, digest in cfg['input_sha256'].items():
        if sha(case / name) != digest:
            raise ValueError(f'Changed case input: {name}')
    for name, digest in cfg['compiled_source_sha256'].items():
        if sha(case.parent / 'build' / f'{name}.f90') != digest:
            raise ValueError(f'Changed compiled source: {name}')
    nx, ny, nz = cfg['shape']
    raw = np.loadtxt(case / 'open_sst_fields.csv', delimiter=',', skiprows=1)
    ref = np.loadtxt(case / 'reference_profile.csv', delimiter=',', skiprows=1)
    if raw.shape != (nx * ny * nz, 11) or not np.isfinite(raw).all():
        raise ValueError('Incomplete or nonfinite native fields')
    field = raw.reshape(nx, ny, nz, 11, order='F').mean(axis=2)
    edges = [np.fromstring(line, sep=' ') * .02
             for line in (case / 'grid.dat').read_text().splitlines()[2:5]]
    dy = np.diff(edges[1]); x = field[:, 0, 0]; y = field[0, :, 1]
    h = cfg['height_m']; length = cfg['length_m']; nu = cfg['nu_m2_s']
    if ref.shape != (ny, 5) or not np.allclose(y, ref[:, 0], atol=1e-14, rtol=1e-12):
        raise ValueError('Reference coordinates do not match')
    errors = {}
    downstream = (x >= .8 * length) & (x <= .9 * length)
    for name, col, rc in [('velocity', 3, 1), ('k', 8, 2), ('omega', 9, 3), ('eddy_viscosity', 10, 4)]:
        scale = np.sum(dy * ref[:, rc] ** 2)
        errors[name] = np.sqrt(np.sum(dy * (field[:, :, col] - ref[:, rc]) ** 2, axis=1) / scale)
        check = np.sqrt(np.sum(dy * (field[downstream, :, col].mean(axis=0) - ref[:, rc]) ** 2) / scale)
        if not np.isclose(check, result['farfield_profile_relative_L2'][name], atol=1e-14, rtol=1e-11):
            raise ValueError(f'Saved result differs from actual fields: {name}')
    wall_d = np.array([y[0] - edges[1][0], edges[1][-1] - y[-1]])
    yplus = np.sqrt(abs(nu * field[:, [0, -1], 3] / wall_d)) * wall_d / nu
    # The full omega L2 norm is strongly weighted by the imposed near-wall scale.
    # This additional central-band metric is diagnostic and changes no gate.
    core = (y >= .1 * h) & (y <= .9 * h)
    omega_core = np.sqrt(np.sum(dy[core] * (field[:, core, 9] - ref[core, 3]) ** 2, axis=1)
                         / np.sum(dy[core] * ref[core, 3] ** 2))
    if not np.isclose(yplus.max(), result['maximum_first_cell_yplus'], atol=1e-12):
        raise ValueError('Saved wall metric differs from actual fields')
    failed = []
    for name, threshold in [('velocity', .02), ('k', .1), ('omega', .1), ('eddy_viscosity', .1)]:
        if result['farfield_profile_relative_L2'][name] >= threshold:
            failed.append(dict(metric=name + '_farfield_L2', value=result['farfield_profile_relative_L2'][name], limit=threshold))
    for name, threshold in [('farfield_pressure_gradient_relative_error', .05), ('maximum_first_cell_yplus', 1.)]:
        if result[name] >= threshold:
            failed.append(dict(metric=name, value=result[name], limit=threshold))
    if not result['converged']:
        failed.append(dict(metric='steady_convergence', value=False, required=True))
    report = dict(case=str(case.resolve()), converged=result['converged'], accepted=result['passed'],
                  complete_entrance_gate=False, failed_pilot_criteria=failed,
                  first_station_x_over_H=float(x[0]/h),
                  maximum_yplus_first_station=float(yplus[0].max()),
                  maximum_yplus_after_first_station=float(yplus[1:].max()),
                  outlet_profile_relative_L2={k: float(v[-1]) for k, v in errors.items()},
                  core_omega_outlet_relative_L2=float(omega_core[-1]),
                  source_sha256={n: sha(case/n) for n in ['case.json','result.json','open_sst_fields.csv','reference_profile.csv','grid.dat']},
                  interpretation='Discrepancies are located from computed fields. Controlled domain, wall-normal, streamwise and timestep comparisons are recorded separately; this single-case plot cannot establish their sensitivity or the cause of a discrepancy. Failed criteria above retain their original thresholds.',
                  scope='Diagnostics of one converged planar native SST case; not a new acceptance receipt or proof of the failure cause.')
    output.mkdir(parents=True, exist_ok=False)
    (output/'diagnosis.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    table = np.column_stack([x/h, *errors.values(), omega_core, yplus])
    np.savetxt(output/'development_diagnostics.csv', table, delimiter=',', comments='',
               header='x_over_H,U_relative_L2,k_relative_L2,omega_relative_L2,nut_relative_L2,core_omega_relative_L2,yplus_lower,yplus_upper')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    fig, axes = plt.subplots(2, 2, figsize=(13, 7), layout='constrained')
    a = axes[0,0].pcolormesh(edges[0]/h, edges[1]/h, (field[:,:,3]/cfg['bulk_velocity_m_s']).T, shading='flat', cmap='viridis')
    fig.colorbar(a, ax=axes[0,0], label='U / inlet bulk velocity [-]')
    axes[0,0].set(title='Computed streamwise velocity', xlabel='x / H', ylabel='y / H')
    ratio = field[:,:,10] / nu
    if np.any(ratio <= 0):
        raise ValueError('Nonpositive eddy viscosity cannot use the diagnostic log scale')
    a = axes[0,1].pcolormesh(edges[0]/h, edges[1]/h, ratio.T, shading='flat', cmap='magma', norm=LogNorm(vmin=float(ratio.min()), vmax=float(ratio.max())))
    fig.colorbar(a, ax=axes[0,1], label='Eddy / molecular viscosity [-], log scale')
    axes[0,1].set(title='Computed turbulent viscosity', xlabel='x / H', ylabel='y / H')
    for name in ['velocity', 'k', 'eddy_viscosity']:
        axes[1,0].semilogy(x/h, errors[name], label=name)
    axes[1,0].semilogy(x/h, omega_core, '--', label='omega, central 80% of gap')
    axes[1,0].axvspan(.8*length/h, .9*length/h, color='grey', alpha=.15, label='original audit window')
    axes[1,0].set(title='Difference from same-grid periodic reference', xlabel='x / H', ylabel='Weighted relative L2 [-]')
    axes[1,0].legend(fontsize=8); axes[1,0].grid(alpha=.2)
    axes[1,1].plot(x/h, yplus[:,0], 'o-', ms=3, label='lower wall')
    axes[1,1].plot(x/h, yplus[:,1], '--', label='upper wall')
    axes[1,1].axhline(1, color='red', linestyle=':', label='unchanged pilot limit')
    axes[1,1].set(title='First-cell wall resolution', xlabel='x / H', ylabel='y+ [-]')
    axes[1,1].legend(fontsize=8); axes[1,1].grid(alpha=.2)
    fig.suptitle('Native SST entrance pilot: converged, acceptance failed' if result['converged'] and not result['passed'] else 'Native SST entrance diagnostics')
    fig.savefig(output/'diagnosis.png', dpi=170); plt.close(fig)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(diagnose(args.case, args.output), indent=2))
