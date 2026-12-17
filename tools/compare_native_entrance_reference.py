"""Compare computed Re_H=100 entrance lengths with the inspected 2019 source.

This comparison requires a passed x-sensitivity receipt for exactly these cases.
It does not replace independent wall-normal/time/domain checks at Re_H=100.
"""
from pathlib import Path
import argparse
import hashlib
import json
import math
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lica_thermal.runner import atomic_json


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def checked_case(folder):
    cfg = load(folder / 'case.json')
    result = load(folder / 'result.json')
    if not result.get('passed') or not result.get('converged'):
        raise ValueError('Reference comparison requires an accepted steady case')
    if cfg.get('analysis_mode', 'steady') != 'steady' or cfg['model'] != 'laminar':
        raise ValueError('Reference is for steady laminar flow')
    h, bulk, nu = (float(cfg[k]) for k in ('height_m', 'bulk_velocity_m_s', 'nu_m2_s'))
    if not all(math.isfinite(v) and v > 0 for v in (h, bulk, nu)):
        raise ValueError('Invalid dimensional reference inputs')
    calculated_re = bulk * h / nu
    if abs(calculated_re - 100) > 1e-10 or abs(cfg['Re_H'] - calculated_re) > 1e-10:
        raise ValueError('The selected literature row requires full-gap Re_H=100')
    boundary = ('Uniform prescribed U, zero transverse inlet velocity; stationary '
                'no-slip y walls; periodic z; pressure outlet')
    if cfg['boundary_scope'] != boundary or cfg['body_acceleration_applied']:
        raise ValueError('Reference inlet/wall/driving conditions do not match')
    if result['shape'] != cfg['shape'] or cfg['shape'][2] < 1:
        raise ValueError('Result and case grid differ')
    length = result['L99_m']
    if length is None or not math.isfinite(length) or length <= 0:
        raise ValueError('The 99-percent development length is unresolved')
    if not result['L98_m'] < length < cfg['length_m']:
        raise ValueError('Inconsistent development-length definitions')
    for name, digest in cfg['input_sha256'].items():
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != digest:
            raise ValueError('Case input changed after calculation: ' + name)
    return cfg, result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('cases', type=Path, nargs='+')
    p.add_argument('--x-comparison', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if len(a.cases) < 2:
        raise ValueError('At least two independently resolved x meshes required')
    records = []
    for folder in a.cases:
        folder = folder.resolve()
        cfg, result = checked_case(folder)
        records.append((folder, cfg, result))
    records.sort(key=lambda row: row[1]['shape'][0])
    receipt = load(a.x_comparison)
    compared = {Path(c['folder']).resolve() for c in receipt['cases']}
    if receipt.get('axis') != 'x' or not receipt.get('passed') or compared != {r[0] for r in records}:
        raise ValueError('Passed x sensitivity must refer to exactly these cases')
    descriptor_path = ROOT / 'reference/entrance_2019/source.json'
    source = load(descriptor_path)
    target = source['table_1_Re100']['L_over_gap_Richardson']
    rows = []
    for folder, cfg, result in records:
        predicted = result['L99_m'] / cfg['height_m']
        rows.append(dict(case=str(folder), shape=cfg['shape'], Re_H=cfg['Re_H'],
                         L99_over_gap=predicted,
                         relative_difference_from_reference=abs(predicted / target - 1),
                         case_sha256=hashlib.sha256((folder / 'case.json').read_bytes()).hexdigest(),
                         result_sha256=hashlib.sha256((folder / 'result.json').read_bytes()).hexdigest()))
    # Fixed beforehand in ENTRANCE_VALIDATION_PLAN.md, not a fitted uncertainty.
    limit = .02
    within = rows[-1]['relative_difference_from_reference'] < limit
    report = dict(passed=within, comparison='Finest accepted x mesh versus reference L99/full gap',
                  cases=rows, reference_L99_over_gap=target,
                  reference_finest_mesh_L99_over_gap=source['table_1_Re100']['L_over_gap_M3'],
                  reference_url=source['url'], reference_table='Table 1, r=0, Re=100',
                  reference_descriptor_sha256=hashlib.sha256(descriptor_path.read_bytes()).hexdigest(),
                  project_relative_discrepancy_limit=limit,
                  limit_is_published_uncertainty=False, reference_is_exact_solution=False,
                  x_sensitivity_receipt=str(a.x_comparison.resolve()),
                  complete_entrance_gate=False, matched_reference_validation_complete=False,
                  remaining=['Re_H=100 independent y/time/domain checks', 'SST entrance development'],
                  scope='Scalar literature agreement plus x sensitivity only. The reference uses '
                        'zero axial outlet gradients; this solver uses fixed pressure with velocity '
                        'extrapolation/projection. Do not call the outlet conditions identical.')
    atomic_json(a.output, report)
    print(json.dumps(report, indent=2))
    if not within:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
