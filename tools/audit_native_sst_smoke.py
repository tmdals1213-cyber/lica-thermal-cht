"""Audit a native SST transient integration before its steady refinement run.

This is an integration/provenance check, not steady or grid acceptance.
"""
from pathlib import Path
import argparse, json, math, os, struct, sys
os.environ.update(OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from lica_thermal.runner import atomic_json
from compare_native_sst_implementation import checked,sha
from run_native_sst_entrance import audit,prepare_reference


def verify(case,baseline,plan_path):
    plan=json.loads(plan_path.read_text(encoding='utf-8'))
    cfg,saved,fields=checked(case);coarse,_,_=checked(baseline)
    if baseline.resolve()!=(ROOT/plan['baseline']).resolve():
        raise ValueError('Baseline differs from predeclared refinement pair')
    if cfg['analysis_mode']!='fixed_time_transient' or cfg['transient_end_s']!=.001:
        raise ValueError('Requires the predeclared t=0.001 s integration snapshot')
    if cfg['shape']!=[plan['nx'],plan['ny'][1],plan['nz']]:
        raise ValueError('Unexpected smoke mesh')
    for key,expected in [('bulk_velocity_m_s',plan['inlet_bulk_m_s']),('Re_H',plan['Re_H']),
                         ('dt_s',plan['dt_s']),('inlet_k_m2_s2',plan['inlet_k_m2_s2']),
                         ('inlet_omega_1_s',plan['inlet_omega_1_s'])]:
        if cfg[key]!=expected:raise ValueError(f'Operating point differs: {key}')
    for key in ['height_m','length_m','span_m','model','mode','nu_m2_s','rho_kg_m3',
                'body_acceleration_applied','initialization','pressure_variable',
                'boundary_scope','outlet_backflow_reference_prescribed']:
        if cfg[key]!=coarse[key]:raise ValueError(f'Changed physics or boundary: {key}')
    if cfg['length_m']/cfg['height_m']!=plan['length_over_height']:
        raise ValueError('Length differs from plan')
    if cfg['runner_sha256']!=plan['runner_sha256'] or sha(ROOT/'tools/run_native_sst_entrance.py')!=plan['runner_sha256']:
        raise ValueError('Runner differs from predeclared implementation')
    if set(cfg['compiled_source_sha256'])!=set(coarse['compiled_source_sha256']):
        raise ValueError('Native source set differs')
    changed=[k for k,v in cfg['compiled_source_sha256'].items() if v!=coarse['compiled_source_sha256'][k]]
    if set(changed)-{'mod_common'}:raise ValueError(f'Changed native algorithm: {changed}')
    reference=Path(cfg['periodic_reference'])
    original,ref,y,bulk,metadata=prepare_reference(reference,cfg['shape'][1]//2,plan['inlet_bulk_m_s'])
    if (sha(reference/'rans_profile.csv')!=sha(case/'reference_profile.csv')
            or cfg['reference_profile_scaled'] or cfg['reference_pressure_acceleration_m_s2']!=original['acceleration_m_s2']):
        raise ValueError('Reference profile/gradient changed')
    if not np.all(np.loadtxt(case/'inlet.dat')==bulk):raise ValueError('Inlet data differs from exact bulk')
    result=audit(case)  # Refreshes only the derived section table, never fields/receipts.
    if result!=saved:raise ValueError('Recomputed field audit differs from saved result')
    if not result['passed'] or result['converged'] or result['steps']!=20:
        raise ValueError('Twenty-step transient integration did not pass')
    cp=case/'open_sst_checkpoint.bin';data=cp.read_bytes()
    dims=struct.unpack_from('<6q',data,72);step,native_time=struct.unpack_from('<qd',data,120)
    nc=math.prod(dims[:3]);nv=math.prod(m+1 for m in dims[3:])
    if len(data)!=136+8*(3*nv+3*nc):raise ValueError('Incomplete checkpoint')
    values=np.frombuffer(data,dtype='<f8',offset=136)
    if not np.isfinite(values).all() or np.any(values[-2*nc:]<=0):raise ValueError('Invalid checkpoint fields')
    archived=case/'checkpoint_archive'/f'step{step:06}.bin'
    receipt=json.loads(archived.with_suffix('.json').read_text())
    if sha(cp)!=sha(archived) or sha(archived)!=receipt['sha256']:raise ValueError('Archived generation differs')
    if abs(native_time*.1-result['time_s'])>1e-12:raise ValueError('Checkpoint time differs')
    return dict(passed=True,case=str(case.resolve()),baseline=str(baseline.resolve()),steps=result['steps'],time_s=result['time_s'],
        max_divergence_1_s=result['max_divergence_1_s'],max_scalar_flux_defect=result['max_scalar_flux_defect'],
        exact_inlet_bulk_preserved=True,reference_profile_unscaled=True,reference_bulk_relative_mismatch=metadata['reference_bulk_relative_mismatch'],
        algorithm_matches_coarse_except_allocation=True,changed_compiled_sources=changed,archived_checkpoint_binary_identical=True,
        checkpoint_bytes=len(data),plan_sha256=sha(plan_path),tool_sha256=sha(Path(__file__)),runner_sha256=cfg['runner_sha256'],
        evidence_sha256={name:sha(case/name) for name in ['case.json','result.json','open_sst_fields.csv','grid.dat','completion.dat','open_sst_checkpoint.bin']},
        complete_entrance_gate=False,scope='Actual twenty-step native integration, input/source identity and checkpoint-copy integrity only; no steady/grid acceptance or interrupted-write recovery is inferred.')


if __name__=='__main__':
    import psutil
    proc=psutil.Process();proc.cpu_affinity(proc.cpu_affinity()[:2])
    if os.name=='nt':proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--case',type=Path,required=True);p.add_argument('--baseline',type=Path,required=True)
    p.add_argument('--plan',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();report=verify(a.case,a.baseline,a.plan);atomic_json(a.output,report);print(json.dumps(report,indent=2))
