"""Run once after component jobs end; missing/failed CFD remains explicit."""
from pathlib import Path
import argparse
import datetime
import json
import os
import sys

os.environ.update(OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', OMP_NUM_THREADS='1')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lica_thermal.cpu_system_analysis import connect, digest, export_fields


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--campaign', type=Path, required=True)
    p.add_argument('--cases', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--fields', action='store_true')
    a = p.parse_args()
    config = json.loads(a.cases.read_text())
    a.output.mkdir(parents=True, exist_ok=True)
    report = {'observed_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
              'configuration_sha256': digest(a.cases), 'systems': [],
              'state': 'processing', 'sources_modified': False}
    for case in config['cases']:
        mapping=config.get('component_runs',{})
        cp = Path(mapping[case['cp']]) if case['cp'] in mapping else a.campaign / case['cp'] / 'runs/result'
        hx = Path(mapping[case['hx']]) if case['hx'] in mapping else a.campaign / case['hx'] / 'runs/result'
        try:
            item = connect(cp / 'result.json', hx / 'result.json', case, config)
            if a.fields and item['state'] == 'coupled':
                item['fields'] = export_fields(item, cp, hx, a.output / case['name'])
        except (ValueError, KeyError, OSError) as exc:
            item = dict(case, state='blocked_by_component', reason=str(exc))
        report['systems'].append(item)
    count = sum(v['state'] == 'coupled' for v in report['systems'])
    report.update(state='complete' if count == len(config['cases']) else 'partial_or_blocked',
                  coupled_systems=count, expected_systems=len(config['cases']))
    temp = a.output / ('summary.%s.tmp' % os.getpid())
    temp.write_text(json.dumps(report, indent=2, allow_nan=False))
    temp.replace(a.output / 'summary.json')
    print(json.dumps({'state': report['state'], 'coupled_systems': count,
                      'output': str(a.output)}, indent=2))


if __name__ == '__main__':
    main()
