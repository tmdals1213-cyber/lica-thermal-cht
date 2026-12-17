"""Compare identical-physics SST fields across explicitly declared code changes.

A passed comparison only verifies implementation agreement. Neither source case
is promoted to physically accepted, and a failed pilot retains its failed state.
"""
from pathlib import Path
import argparse, hashlib, json, os, sys
os.environ.update(OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from lica_thermal.runner import atomic_json


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checked(case):
    cfg=json.loads((case/'case.json').read_text(encoding='utf-8'))
    result=json.loads((case/'result.json').read_text(encoding='utf-8'))
    if not result['integrity_passed']:
        raise ValueError('Comparison requires conserved, finite native fields')
    if cfg['analysis_mode']=='steady' and not result['converged']:
        raise ValueError('A steady comparison requires converged cases')
    for name,digest in cfg['input_sha256'].items():
        if sha(case/name)!=digest:raise ValueError(f'Changed input: {name}')
    for name,digest in cfg['compiled_source_sha256'].items():
        if sha(case.parent/'build'/f'{name}.f90')!=digest:
            raise ValueError(f'Changed archived source: {name}')
    fields=np.loadtxt(case/'open_sst_fields.csv',delimiter=',',skiprows=1)
    if fields.shape!=(int(np.prod(cfg['shape'])),11) or not np.isfinite(fields).all():
        raise ValueError('Invalid field array')
    return cfg,result,fields


def compare(baseline,candidate,allowed):
    a,ra,fa=checked(baseline);b,rb,fb=checked(candidate)
    keys=['model','mode','shape','height_m','length_m','span_m','bulk_velocity_m_s',
          'nu_m2_s','rho_kg_m3','Re_H','dt_s','inlet_k_m2_s2','inlet_omega_1_s',
          'reference_pressure_acceleration_m_s2','body_acceleration_applied',
          'initialization','analysis_mode','transient_end_s','pressure_variable',
          'boundary_scope','outlet_backflow_reference_prescribed','periodic_reference_sha256',
          'input_sha256','checkpoint_build_layout']
    for key in keys:
        if a[key]!=b[key]:raise ValueError(f'Comparison physics/layout differ: {key}')
    if ra['steps']!=rb['steps'] or abs(ra['time_s']-rb['time_s'])>1e-12:
        raise ValueError('Actual physical times/steps differ')
    if set(a['compiled_source_sha256'])!=set(b['compiled_source_sha256']):
        raise ValueError('Compiled source sets differ')
    changed=[k for k,v in a['compiled_source_sha256'].items() if b['compiled_source_sha256'][k]!=v]
    if set(changed)!=set(allowed):raise ValueError(f'Unexpected source changes: {changed}')
    if not np.array_equal(fa[:,:3],fb[:,:3]):raise ValueError('Output coordinates differ')
    edges=[np.fromstring(s,sep=' ')*.02 for s in (baseline/'grid.dat').read_text().splitlines()[2:5]]
    weights=np.prod(np.meshgrid(*(np.diff(e) for e in edges),indexing='ij'),axis=0).ravel(order='F')
    metrics={}
    for col,name in [(3,'U'),(4,'V'),(5,'W'),(6,'modified_pressure'),(7,'static_pressure'),(8,'k'),(9,'omega'),(10,'nu_t')]:
        scale=a['bulk_velocity_m_s'] if col in (3,4,5) else max(float(np.sqrt(np.average(fa[:,col]**2,weights=weights))),1e-30)
        rms=float(np.sqrt(np.average((fa[:,col]-fb[:,col])**2,weights=weights))/scale)
        metrics[name]=dict(scaled_weighted_RMS=rms,absolute_max=float(abs(fa[:,col]-fb[:,col]).max()),limit=1e-7,passed=rms<1e-7)
    return dict(passed=all(m['passed'] for m in metrics.values()),baseline=str(baseline.resolve()),candidate=str(candidate.resolve()),
        steps=ra['steps'],time_s=ra['time_s'],changed_compiled_sources=changed,metrics=metrics,
        baseline_physical_acceptance=ra['passed'],candidate_physical_acceptance=rb['passed'],complete_entrance_gate=False,
        evidence_sha256={str(c.resolve()):{name:sha(c/name) for name in ['case.json','result.json','open_sst_fields.csv','grid.dat','completion.dat']} for c in [baseline,candidate]},
        scope='Matched input/time field agreement after declared implementation changes; no physical acceptance, grid convergence or full entrance validation is inferred.')


if __name__=='__main__':
    import psutil
    proc=psutil.Process();proc.cpu_affinity(proc.cpu_affinity()[:2])
    if os.name=='nt':proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline',type=Path,required=True);parser.add_argument('--candidate',type=Path,required=True)
    parser.add_argument('--allowed-source-changes',nargs='+',required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();report=compare(args.baseline,args.candidate,args.allowed_source_changes)
    atomic_json(args.output,report);print(json.dumps(report,indent=2))
    if not report['passed']:raise SystemExit(1)
