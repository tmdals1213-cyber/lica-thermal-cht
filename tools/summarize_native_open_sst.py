"""Combine completed, source-compatible open SST transfer and dynamics evidence."""
from pathlib import Path
import argparse,json,os,sys
os.environ.update(OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from lica_thermal.runner import atomic_json


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('runs',nargs='+',type=Path);p.add_argument('--dynamics-run',type=Path,required=True);a=p.parse_args()
    cases={};identity=None;rows=[]
    for run in a.runs:
        for result_path in sorted(run.glob('half_ny*/result.json')):
            folder=result_path.parent;result=json.loads(result_path.read_text());cfg=json.loads((folder/'case.json').read_text())
            if not result.get('passed'):raise ValueError('Unaccepted transfer case: '+str(folder))
            key=(result['half_channel_cells'],result['mode'])
            if key in cases:raise ValueError('Duplicate mesh/mode evidence: '+str(key))
            same={name:cfg[name] for name in ('model','nu_m2_s','rho_kg_m3','reference_pressure_acceleration_m_s2','dt_s','compiled_source_sha256','checkpoint_build_layout','outlet_backflow_reference_prescribed')}
            if identity is None:identity=same
            if same!=identity:raise ValueError('Compiled source, layout or physics mismatch')
            cases[key]=(folder,result,cfg)
    required={(n,mode) for n in (64,128,256) for mode in ('preserve','recover')}
    if not required.issubset(cases):raise ValueError('Missing transfer cases: '+str(sorted(required-set(cases))))
    dyn=json.loads((a.dynamics_run/'status.json').read_text())
    if not dyn.get('passed') or dyn.get('state')!='complete':raise ValueError('Dynamics report has not passed')
    build=json.loads((a.dynamics_run/'build/provenance.json').read_text())
    if build['compiled_source_sha256']!=identity['compiled_source_sha256']:raise ValueError('Dynamics source differs from transfer campaign')
    replay=json.loads((a.dynamics_run/'baseline_replay/case.json').read_text())
    if {name:replay[name] for name in identity}!=identity:
        raise ValueError('Dynamics baseline physics, layout or boundary policy differs from transfer campaign')
    for half in (64,128,256):
        folder,result,cfg=cases[half,'recover'];nx,ny,nz=cfg['shape']
        field=np.loadtxt(folder/'open_sst_fields.csv',delimiter=',',skiprows=1).reshape(nx,ny,nz,11,order='F')
        edges=np.array([float(v)*.02 for v in (folder/'grid.dat').read_text().splitlines()[3].split()]);dy=np.diff(edges)
        # Molecular wall viscosity and half-cell distance match the no-slip FV
        # face convention; average both walls, x and spanwise directions.
        shear_bottom=cfg['rho_kg_m3']*cfg['nu_m2_s']*field[:,0,:,3]/(.5*dy[0])
        shear_top=cfg['rho_kg_m3']*cfg['nu_m2_s']*field[:,-1,:,3]/(.5*dy[-1])
        shear=float(.5*(shear_bottom.mean()+shear_top.mean()));bulk=result['bulk_velocity_m_s']
        cf=2*shear/(cfg['rho_kg_m3']*bulk**2)
        rows.append({'half_grid':half,'bulk_velocity_m_s':bulk,'mean_wall_shear_Pa':shear,'Cf':cf,
                     'pressure_drop_relative_error':result['pressure_drop_relative_error'],
                     'max_divergence_1_s':result['max_divergence_1_s'],'source':str(folder)})
    bulk_change=abs(rows[-1]['bulk_velocity_m_s']-rows[-2]['bulk_velocity_m_s'])/rows[-1]['bulk_velocity_m_s']
    cf_change=abs(rows[-1]['Cf']-rows[-2]['Cf'])/rows[-1]['Cf']
    report={'passed':bool(bulk_change<.01 and cf_change<.02),'half_grids':[64,128,256],
            'transfer_cases':[{**r,'folder':str(f)} for f,r,c in cases.values()],
            'spatial_metrics':rows,'fine_pair_bulk_relative_change':bulk_change,'fine_pair_Cf_relative_change':cf_change,
            'dynamics_run':str(a.dynamics_run),'dynamics_passed':True,'compiled_source_sha256':identity['compiled_source_sha256'],
            'scope':'Planar fully-developed SST transfer/recovery, wall-normal mesh sensitivity, transient self-convergence and same-build restart. Developing entrance/streamwise refinement and immersed RANS remain unverified.',
            'complete_open_rans_gate':False}
    atomic_json(ROOT/'verification/native_open_sst_acceptance.json',report);print(json.dumps(report,indent=2))
    if not report['passed']:raise SystemExit(1)


if __name__=='__main__':main()
