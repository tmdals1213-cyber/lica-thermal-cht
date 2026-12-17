"""Combine compatible laminar open-channel grids and unsteady/restart checks."""
from pathlib import Path
import argparse,hashlib,json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from lica_thermal.runner import atomic_json


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('runs',nargs='+',type=Path)
    p.add_argument('--dynamics-run',type=Path,required=True);a=p.parse_args()
    kernels=('thermal_core','pressure_projection','lica_open_channel','lica_operators')
    expected_hashes=None;expected_settings=None;cases={}
    for run in a.runs:
        hashes={name:hashlib.sha256((run/'build'/(name+'.f90')).read_bytes()).hexdigest() for name in kernels}
        if expected_hashes is not None and expected_hashes!=hashes:raise ValueError('Native physics kernels differ across open-channel campaigns')
        expected_hashes=hashes
        for folder in run.glob('n*_*'):
            if not (folder/'result.json').exists():continue
            result=json.loads((folder/'result.json').read_text());config=json.loads((folder/'case.json').read_text())
            if not result.get('passed'):continue
            settings={key:config[key] for key in ('model','length_m','height_m','span_m','nu_m2_s','rho_kg_m3','analytic_bulk_velocity_m_s','reference_pressure_acceleration_m_s2','dt_s','boundaries','pressure_method')}
            if expected_settings is not None and expected_settings!=settings:raise ValueError('Physical settings differ across open-channel grids')
            expected_settings=settings;key=(result['grid_n'],result['mode'])
            if key in cases:raise ValueError('Duplicate grid/mode; choose a single accepted case')
            cases[key]={**result,'case_folder':str(folder.resolve())}
    grid=sorted({n for n,mode in cases})
    complete=len(grid)>=3 and all((n,mode) in cases for n in grid for mode in ('preserve','recover'))
    recovery=[cases[(n,'recover')] for n in grid if (n,'recover') in cases]
    errors=[r['velocity_L2_vs_analytic_profile'] for r in recovery]
    orders=[float(np.log(errors[i]/errors[i+1])/np.log(recovery[i+1]['grid_n']/recovery[i]['grid_n'])) for i in range(len(recovery)-1)]
    dynamics=json.loads((a.dynamics_run/'status.json').read_text())
    dynamics_hashes={name:hashlib.sha256((a.dynamics_run/'build'/(name+'.f90')).read_bytes()).hexdigest() for name in kernels}
    checks={'three_grids_with_preservation_and_recovery':complete,
        'analytic_velocity_second_order':bool(orders) and min(orders)>1.8,
        'finest_analytic_velocity_error':bool(errors) and errors[-1]<.003,
        'finest_analytic_bulk_error':bool(recovery) and recovery[-1]['analytic_bulk_relative_error']<.003,
        'pressure_loss':bool(recovery) and max(r['pressure_drop_relative_error'] for r in recovery)<1e-4,
        'flux_conservation':bool(recovery) and max(r['maximum_relative_flux_defect'] for r in recovery)<1e-8,
        'compatible_dynamics_and_pressure_restart':dynamics.get('state')=='complete' and dynamics.get('passed') is True and dynamics_hashes==expected_hashes}
    report={'passed':all(checks.values()),'checks':checks,'grid_n':grid,'observed_velocity_spatial_orders':orders,
        'cases':[cases[key] for key in sorted(cases)],'physics_source_sha256':expected_hashes,'settings':expected_settings,
        'dynamics_run':str(a.dynamics_run.resolve()),
        'scope':'Laminar native LICA open-channel Poiseuille preservation/recovery, analytic refinement, compatible transient timestep refinement and same-build physical-pressure restart.',
        'remaining':['Open-boundary SST transport and inlet stress treatment','Developing inlet flow/entrance profiles','EARSM','Native turbulent heat transfer','General IBM and CHT']}
    atomic_json(ROOT/'verification/native_open_acceptance.json',report);print(json.dumps({'passed':report['passed'],'checks':checks,'spatial_orders':orders,'grid_n':grid}))
    if not report['passed']:raise SystemExit(1)


if __name__=='__main__':main()
