"""Recheck the connected Re_H=100 numerical evidence and literature comparison.

This accepts only the planar laminar entrance fixture. It does not accept SST
entrance, immersed geometry, or arbitrary three-dimensional CFD.
"""
from pathlib import Path
import argparse
import hashlib
import json
import math
import os
import subprocess
import sys

os.environ.update(OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lica_thermal.runner import atomic_json
from compare_native_entrance_reference import checked_case, load


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_graph(receipts):
    if set(receipts) != {'x', 'y', 'dt', 'length'}:
        raise ValueError('All four independent axes are required')
    paths = {}
    for axis, receipt in receipts.items():
        if receipt.get('axis') != axis or not receipt.get('passed'):
            raise ValueError('Missing or failed sensitivity axis: ' + axis)
        paths[axis] = [Path(c['folder']).resolve() for c in receipt['cases']]
        if len(set(paths[axis])) != len(paths[axis]) or len(paths[axis]) < (3 if axis == 'dt' else 2):
            raise ValueError('Insufficient distinct sensitivity levels')
    anchor = paths['x'][-1]
    if anchor not in paths['y'] or anchor != paths['length'][0]:
        raise ValueError('Spatial and outlet evidence must share the finest x case')
    if paths['y'][-1] == anchor:
        raise ValueError('A finer wall-normal case is required')
    return paths, anchor


def physics(cfg):
    values = {k: cfg[k] for k in ('model', 'height_m', 'span_m', 'nu_m2_s',
              'rho_kg_m3', 'bulk_velocity_m_s', 'Re_H', 'boundary_scope',
              'body_acceleration_applied')}
    values['algorithm'] = {k: v for k, v in cfg['compiled_source_sha256'].items()
                           if k != 'mod_common'}
    return values


def main():
    import psutil
    proc = psutil.Process()
    proc.cpu_affinity(proc.cpu_affinity()[:2])
    if os.name == 'nt':
        proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--campaign', type=Path, required=True)
    p.add_argument('--audit-dir', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    campaign = a.campaign.resolve()
    aggregate = load(campaign / 'result.json')
    if not aggregate.get('passed') or aggregate.get('Re_H') != 100:
        raise ValueError('A passed Re_H=100 sensitivity campaign is required')
    if load(campaign / 'status.json').get('state') != 'complete':
        raise ValueError('Campaign has not completed')
    labels = {'x': 'x', 'y': 'y', 'dt': 'time', 'length': 'length'}
    receipts = {axis: load(campaign / f'{label}_comparison.json')
                for axis, label in labels.items()}
    if aggregate['sensitivities'] != receipts:
        raise ValueError('Aggregate and individual sensitivity receipts differ')
    paths, anchor = validate_graph(receipts)
    baseline = load(anchor / 'case.json')
    expected = physics(baseline)
    inventory = {}
    for folder in sorted(set(sum(paths.values(), []))):
        cfg, result = load(folder / 'case.json'), load(folder / 'result.json')
        if physics(cfg) != expected or cfg['Re_H'] != 100:
            raise ValueError('Mixed physical conditions or compiled algorithm')
        if cfg.get('analysis_mode', 'steady') == 'steady':
            checked_case(folder)
        else:
            if (folder not in paths['dt'] or not result.get('passed')
                    or result.get('converged') or cfg['analysis_mode'] != 'fixed_time_transient'
                    or not math.isclose(result['time_s'], cfg['transient_end_s'], rel_tol=1e-12)
                    or not math.isclose(result['steps'] * cfg['dt_s'], result['time_s'], rel_tol=1e-12)):
                raise ValueError('Invalid fixed-time transient evidence')
        for name, digest in cfg['input_sha256'].items():
            if sha(folder / name) != digest:
                raise ValueError('Changed input: ' + str(folder / name))
        if folder not in paths['dt'] and cfg['dt_s'] != baseline['dt_s']:
            raise ValueError('Spatial/outlet cases changed the timestep')
        if folder not in paths['length'][1:] and cfg['length_m'] != baseline['length_m']:
            raise ValueError('Non-domain cases changed the domain length')
        inventory[str(folder)] = {name: sha(folder / name)
                                 for name in ('case.json', 'result.json', 'flow.csv',
                                              *cfg['input_sha256'])}
    a.audit_dir.mkdir(parents=True, exist_ok=False)
    rebuilt = {}
    # Recompute from the saved native fields rather than trusting pass booleans.
    for axis in labels:
        output = a.audit_dir.resolve() / f'{axis}_comparison.json'
        command = [sys.executable, str(ROOT / 'tools/compare_native_entrance.py'),
                   *map(str, paths[axis]), '--axis', axis, '--output', str(output)]
        with (a.audit_dir / f'{axis}.log').open('w', encoding='utf-8') as log:
            subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                           check=True, timeout=120)
        rebuilt[axis] = load(output)
        if rebuilt[axis] != receipts[axis]:
            raise ValueError('Recomputed sensitivity differs from saved evidence: ' + axis)
    for folder, hashes in inventory.items():
        if any(sha(Path(folder) / name) != digest for name, digest in hashes.items()):
            raise ValueError('Case changed during combined audit')
    descriptor = ROOT / 'reference/entrance_2019/source.json'
    source = load(descriptor)
    if sha(ROOT / source['private_copy']) != source['sha256']:
        raise ValueError('Reference manuscript digest differs from inspected source')
    target = source['table_1_Re100']['L_over_gap_Richardson']
    reference_rows = []
    for folder in (anchor, paths['y'][-1]):
        cfg, result = checked_case(folder)
        value = result['L99_m'] / cfg['height_m']
        reference_rows.append(dict(case=str(folder), shape=cfg['shape'],
            L99_over_gap=value, relative_discrepancy=abs(value / target - 1)))
    passed = all(r['relative_discrepancy'] < .02 for r in reference_rows)
    report = dict(passed=passed, Re_H=100, matched_reference_validation_complete=passed,
        complete_entrance_gate=False, scope='Planar laminar Re_H=100 uniform-entry L99/gap, '
            'with independently recomputed x/y/time/domain checks and a 2% project '
            'comparison limit. SST entrance and arbitrary 3D/IBM validation are not included.',
        independent_axes=rebuilt, case_sha256=inventory, reference_cases=reference_rows,
        reference_L99_over_gap=target, reference_url=source['url'],
        reference_descriptor_sha256=sha(descriptor), project_relative_discrepancy_limit=.02,
        reference_is_exact_solution=False, limit_is_published_uncertainty=False,
        outlet_conditions_identical=False,
        outlet_difference='Reference zero axial gradients versus fixed modified/physical '
            'pressure and velocity extrapolation/projection; separate domain extension '
            'has negligible influence on this laminar development metric.',
        campaign=str(campaign), campaign_result_sha256=sha(campaign / 'result.json'),
        audit_tool_sha256=sha(Path(__file__)), remaining=['Native SST entrance development'])
    atomic_json(a.output, report)
    print(json.dumps({k: report[k] for k in ('passed', 'Re_H', 'reference_cases',
          'matched_reference_validation_complete', 'complete_entrance_gate')}, indent=2))
    if not passed:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
