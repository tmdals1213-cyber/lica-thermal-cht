"""Combine compatible native grids without rerunning already verified cases."""
from pathlib import Path
import argparse,hashlib,json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from lica_thermal.runner import atomic_json


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('runs',nargs='+',type=Path)
    p.add_argument('--require-complete',action='store_true',help='Reject incomplete spatial refinement or missing strict stationary audits');a=p.parse_args()
    physics_names=('thermal_core','scalar_transport','sst2003m_core','lica_rans_channel','channel_pressure','lica_operators','lica_stress_operators')
    expected_physics=None;expected_settings=None;cases={}
    for run in a.runs:
        hashes={name:hashlib.sha256((run/'build'/(name+'.f90')).read_bytes()).hexdigest() for name in physics_names}
        if expected_physics is not None and expected_physics!=hashes:raise ValueError('Physics/operator source differs across campaigns; do not mix refinement evidence')
        expected_physics=hashes
        for folder in run.glob('half_ny*'):
            if not (folder/'result.json').exists():continue
            result=json.loads((folder/'result.json').read_text());spec=json.loads((folder/'case.json').read_text())
            if not result.get('passed'):continue
            settings={key:spec[key] for key in ('model','dt_s','nu_m2_s','rho_kg_m3','acceleration_m_s2','flow_boundaries')}
            if expected_settings is not None and settings!=expected_settings:raise ValueError('Flow settings differ across refinement cases')
            expected_settings=settings;n=result['half_channel_cells']
            reference=json.loads((folder/'reference_result.json').read_text())
            # Read height from the native grid, rather than assuming a fixture size.
            y_edges=[float(v)*.02 for v in (folder/'grid.dat').read_text().splitlines()[3].split()]
            dy_height=.5*(y_edges[-1]-y_edges[0]);wall=spec['rho_kg_m3']*spec['acceleration_m_s2']*dy_height
            cf=2*wall/(spec['rho_kg_m3']*result['bulk_velocity_m_s']**2)
            cases[n]={'half_channel_cells':n,'bulk_velocity_m_s':result['bulk_velocity_m_s'],'Cf_from_imposed_gradient':cf,
                      'wall_shear_balance_relative_error':result['wall_shear_relative_error'],'first_cell_y_plus':reference['first_cell_y_plus'],
                      'stationary_balance_audit_passed':result.get('stationary_balance_audit',{}).get('passed',False),
                      'profile_L2_vs_reference':result['relative_profile_L2_vs_reference'],'case_folder':str(folder.resolve())}
    rows=[cases[n] for n in sorted(cases)];ub=None;cf=None
    if len(rows)>=2:
        ub=abs(rows[-1]['bulk_velocity_m_s']/rows[-2]['bulk_velocity_m_s']-1)
        cf=abs(rows[-1]['Cf_from_imposed_gradient']/rows[-2]['Cf_from_imposed_gradient']-1)
    complete=len(rows)>=3
    passed=complete and ub<.01 and cf<.02 and max(r['first_cell_y_plus'] for r in rows)<1
    report={'state':'passed' if passed else ('not_accepted' if complete else 'incomplete'),
            'passed':passed,'grid_count':len(rows),'cases':rows,'fine_pair_bulk_relative_change':ub,'fine_pair_Cf_relative_change':cf,
            'all_stationary_balance_audits_passed':bool(rows) and all(r['stationary_balance_audit_passed'] for r in rows),
            'acceptance':{'minimum_grids':3,'bulk_change_max':.01,'Cf_change_max':.02,'first_y_plus_max':1},
            'physics_source_sha256':expected_physics,'settings':expected_settings,
            'scope':'Native periodic-channel spatial refinement only. Timestep sensitivity, generic 3D geometry and experimental validation remain separate.'}
    atomic_json(ROOT/'verification/native_rans_refinement.json',report);print(json.dumps(report))
    if a.require_complete and (not passed or not report['all_stationary_balance_audits_passed']):raise SystemExit(1)

if __name__=='__main__':main()
