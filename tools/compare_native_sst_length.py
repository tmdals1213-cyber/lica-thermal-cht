"""Compare conserved steady SST fields at identical stations in two domains.

Uses the predeclared length-diagnostic contract. Passing this sensitivity check
does not accept either case's wall resolution or the complete entrance gate.
"""
from pathlib import Path
import argparse, json, os, sys
os.environ.update(OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from lica_thermal.runner import atomic_json
from compare_native_sst_implementation import checked, sha


def compare(short, long, plan_path):
    plan = json.loads(plan_path.read_text(encoding='utf-8'))
    contract = plan['domain_comparison_contract']
    a, ra, fa = checked(short); b, rb, fb = checked(long)
    for key in ['model', 'mode', 'height_m', 'span_m', 'bulk_velocity_m_s',
                'nu_m2_s', 'rho_kg_m3', 'Re_H', 'dt_s', 'inlet_k_m2_s2',
                'inlet_omega_1_s', 'reference_pressure_acceleration_m_s2',
                'body_acceleration_applied', 'initialization', 'analysis_mode',
                'pressure_variable', 'boundary_scope', 'outlet_backflow_reference_prescribed',
                'periodic_reference_sha256', 'runner_sha256']:
        if a[key] != b[key]: raise ValueError(f'Unmatched physics/algorithm: {key}')
    if a['analysis_mode'] != 'steady' or b['length_m'] <= a['length_m']:
        raise ValueError('Requires a short and a longer converged steady domain')
    if set(a['compiled_source_sha256']) != set(b['compiled_source_sha256']):
        raise ValueError('Source sets differ')
    for key, value in a['compiled_source_sha256'].items():
        if key != 'mod_common' and b['compiled_source_sha256'][key] != value:
            raise ValueError(f'Algorithm changed: {key}')
    for case, stage in zip([short, long], plan['stages']):
        cmd = stage['command']
        if Path(cmd[cmd.index('--output') + 1]).resolve() != case.parent.resolve():
            raise ValueError('Cases do not belong to the predeclared plan')
    edges = [[np.fromstring(line, sep=' ') * .02
              for line in (case/'grid.dat').read_text().splitlines()[2:5]] for case in [short, long]]
    nx = a['shape'][0]
    if (a['shape'][1:] != b['shape'][1:]
            or not np.array_equal(edges[0][0], edges[1][0][:nx+1])
            or any(not np.array_equal(edges[0][i], edges[1][i]) for i in (1, 2))):
        raise ValueError('Meshes do not have exactly identical upstream cells')
    aa = fa.reshape(*a['shape'], 11, order='F')
    bb = fb.reshape(*b['shape'], 11, order='F')[:nx]
    if not np.array_equal(aa[..., :3], bb[..., :3]): raise ValueError('Coordinates differ')
    x = aa[:, 0, 0, 0]; h = a['height_m']; bulk = a['bulk_velocity_m_s']
    lo, hi = contract['overlap_window_x_over_H']; mask = (x/h >= lo) & (x/h <= hi)
    if mask.sum() < 3: raise ValueError('Insufficient overlap stations')
    weights = np.prod(np.meshgrid(*(np.diff(e) for e in edges[0]), indexing='ij'), axis=0)[mask]
    av, bv = aa[mask], bb[mask]
    rms = lambda value: float(np.sqrt(np.average(value**2, weights=weights)))
    limits = contract['field_RMS_limits']; metrics = {}
    for name, col, limit in [('U',3,limits['velocity_scaled_by_inlet_bulk']),
                             ('V',4,limits['velocity_scaled_by_inlet_bulk']),
                             ('W',5,limits['velocity_scaled_by_inlet_bulk']),
                             ('k',8,limits['k_relative']), ('omega',9,limits['omega_relative']),
                             ('nu_t',10,limits['eddy_viscosity_relative'])]:
        scale = bulk if col < 6 else rms(bv[..., col])
        if scale <= 0: raise ValueError('Zero relative comparison scale')
        value = rms(av[..., col] - bv[..., col]) / scale
        metrics[name] = dict(weighted_RMS_difference=value, limit=limit, passed=value < limit,
                             scale='inlet bulk speed' if col < 6 else 'long-case weighted RMS')
    pressure = {}
    for name, col in [('modified',6), ('static',7)]:
        am = float(np.average(av[..., col], weights=weights))
        bm = float(np.average(bv[..., col], weights=weights))
        delta = (av[..., col]-am) - (bv[..., col]-bm)
        pressure[name] = dict(short_datum_Pa=am, long_datum_Pa=bm,
                             aligned_RMS_difference_Pa=rms(delta),
                             aligned_max_difference_Pa=float(abs(delta).max()))
    lower, upper = contract['pressure_gradient_window_x_over_H']
    fit = (x/h >= lower) & (x/h <= upper)
    if fit.sum() < 3: raise ValueError('Insufficient gradient stations')
    area = np.outer(np.diff(edges[0][1]), np.diff(edges[0][2]))
    slopes = [-float(np.polyfit(x[fit], np.average(f[fit,...,6], axis=(1,2), weights=np.broadcast_to(area, f[fit,...,6].shape)), 1)[0]) for f in [aa,bb]]
    slope_change = abs(slopes[0]/slopes[1]-1)
    slope_limit = contract['pressure_gradient_relative_change_limit']
    core_lo, core_hi = contract['central_band_y_over_H']; y = aa[0,:,0,1]
    core = (y/h >= core_lo) & (y/h <= core_hi)
    core_a = av[...,9][:,core,:]; core_b = bv[...,9][:,core,:]
    core_diff = float(np.sqrt(np.average((core_a-core_b)**2, weights=weights[:,core,:])
                             / np.average(core_b**2, weights=weights[:,core,:])))
    return dict(passed=all(m['passed'] for m in metrics.values()) and slope_change<slope_limit,
        short=str(short.resolve()), long=str(long.resolve()), contract=contract,
        matched_physics_and_upstream_cells=True, overlap_stations=int(mask.sum()),
        fields=metrics, pressure=pressure, central_band_omega_relative_RMS=core_diff,
        pressure_gradient=dict(short_Pa_m=slopes[0],long_Pa_m=slopes[1],relative_change=slope_change,
                               limit=slope_limit,passed=slope_change<slope_limit),
        farfield={name:{k:r[k] for k in ['farfield_profile_relative_L2',
            'farfield_pressure_gradient_relative_error','maximum_first_cell_yplus','converged','integrity_passed','passed']}
            for name,r in [('short',ra),('long',rb)]},
        complete_entrance_gate=False,
        evidence_sha256={str(c.resolve()):{n:sha(c/n) for n in ['case.json','result.json','open_sst_fields.csv','grid.dat','completion.dat']} for c in [short,long]},
        plan_sha256=sha(plan_path), tool_sha256=sha(Path(__file__)),
        scope='Controlled length sensitivity only. Original per-case acceptance is unchanged; small time updates are not independent stationary-equation balance or grid convergence.')


if __name__ == '__main__':
    import psutil
    proc=psutil.Process(); proc.cpu_affinity(proc.cpu_affinity()[:2])
    if os.name=='nt': proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--short',type=Path,required=True);p.add_argument('--long',type=Path,required=True)
    p.add_argument('--plan',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();report=compare(a.short,a.long,a.plan);atomic_json(a.output,report)
    print(json.dumps(report,indent=2))
    if not report['passed']:raise SystemExit(1)
