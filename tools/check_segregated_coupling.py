"""Actual short-batch restart, cache guards, and final application regression."""
from pathlib import Path
import argparse,json,os,shutil,sys
os.environ.update(OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from lica_thermal.cht import sha
from lica_thermal.runner import atomic_json
from native_build_cache import NativeBuildCache
from build_native_lowmach import build_lowmach


def main():
    p=argparse.ArgumentParser();p.add_argument('--final',action='store_true');a=p.parse_args()
    study=ROOT/'runs/heatsink_segregated_001';out=ROOT/'verification/segregated_coupling_001'
    if a.final:
        ref=ROOT/'runs/heatsink_application_001/ideal';new=study/'ideal'
        r=json.loads((ref/'result.json').read_text());n=json.loads((new/'result.json').read_text())
        old=np.load(ref/'fields.npz');current=np.load(new/'fields.npz')
        thresholds={'temperature_K':.01,'density_kg_m3':1e-5,'u_m_s':2e-5,'v_m_s':2e-5,'w_m_s':2e-5,'p_dynamic_Pa':2e-5,'nu_t_m2_s':1e-8}
        diff={k:float(np.max(abs(old[k]-current[k]))) for k in thresholds}
        checks={k:diff[k]<=limit for k,limit in thresholds.items()}
        baseline=json.loads((ROOT/'cases/cht_three_fin_ideal_001.json').read_text())
        variant=json.loads((ROOT/'cases/cht_three_fin_ideal_segregated_001.json').read_text())
        variant['coupling'].pop('algorithm');variant['coupling'].pop('inner_steps')
        variant['coupling']['max_outer_iterations']=baseline['coupling']['max_outer_iterations']
        checks['same_physics_initial_conditions_mesh_dt_and_final_tolerances']=baseline==variant
        checks['same_compiled_native_equations']=(json.loads((ref/'flow_001/build/provenance.json').read_text())['compiled_source_sha256']==json.loads((new/'flow_001/build/provenance.json').read_text())['compiled_source_sha256'])
        checks.update(reference_converged=r['passed'],new_converged=n['passed'],
            final_flow_converged=n['metrics']['flow_steady_converged'],only_one_compilation=n['native_builds']==1,
            fewer_native_steps=n['total_flow_iterations']<sum(h['flow_iterations'] for h in json.loads((ref/'history.json').read_text())),
            mass_balance=n['metrics']['relative_boundary_mass_defect']<1e-8,
            heat_balance=n['metrics']['relative_energy_imbalance']<1e-8)
        result=dict(passed=all(checks.values()),checks=checks,max_absolute_field_differences=diff,absolute_thresholds=thresholds,
            reference_elapsed_s=r['elapsed_s'],new_elapsed_s=n['elapsed_s'],wall_speedup=r['elapsed_s']/n['elapsed_s'],
            reference_native_steps=sum(h['flow_iterations'] for h in json.loads((ref/'history.json').read_text())),new_native_steps=n['total_flow_iterations'],
            scope='Same cold initial condition, physical inputs, mesh, pseudo-dt and final tolerances; wall time is host-load dependent. Algorithm regression, not mesh/experimental accuracy validation.')
        atomic_json(out/'final_regression.json',result);print(json.dumps(result,indent=2))
        if not result['passed']:raise SystemExit(1)
        return
    first=study/'pilot';replay=study/'pilot_replay'
    with np.load(first/'fields.npz') as x,np.load(replay/'fields.npz') as y:
        same={k:bool(np.array_equal(x[k],y[k],equal_nan=True)) for k in x.files}
    r=json.loads((first/'result.json').read_text());history=json.loads((first/'history.json').read_text())
    checks=dict(restart_all_fields_bitwise=all(same.values()),partial_batches_not_marked_converged=not r['passed'] and not r['coupled_steady_converged'],
        native_batched=[h['flow_iterations'] for h in history]==[50,50],
        intermediate_flow_not_fully_converged=all(not h['flow_steady_converged'] for h in history),
        one_build_then_reuse=r['native_builds']==1 and r['native_build_reuses']==1,
        identical_cached_binary=sha(first/'flow_001/build/native_solid_sst.exe')==sha(first/'flow_002/build/native_solid_sst.exe'),
        intermediate_mass_heat_preserved=all(h['relative_boundary_mass_defect']<1e-8 and h['relative_energy_imbalance']<1e-8 for h in history))
    local=json.loads((ROOT/'private/local_environment.json').read_text());original=first/'native_build_cache'
    copied=out/'tamper_cache';shutil.copytree(original,copied)
    cache=NativeBuildCache(ROOT,copied,local['lica_source'],local['compiler'],[24,14,16],build_lowmach)
    cache.manifest=json.loads((copied/'manifest.json').read_text())
    with (copied/'build/native_solid_sst.exe').open('ab') as f:f.write(b'intentional isolated integrity probe')
    try:cache(Path(local['lica_source']),local['compiler'],out/'tampered_build',os.environ.copy(),[24,14,16]);checks['corrupt_cached_executable_rejected']=False
    except ValueError as exc:checks['corrupt_cached_executable_rejected']='payload changed' in str(exc)
    try:cache(Path(local['lica_source']),local['compiler'],out/'wrong_shape',os.environ.copy(),[48,14,16]);checks['wrong_grid_cache_rejected']=False
    except ValueError as exc:checks['wrong_grid_cache_rejected']='identity differs' in str(exc)
    result=dict(passed=all(checks.values()),checks=checks,restart_fields=same,
        input_checks=json.loads((out/'input_checks.json').read_text()),pilot_elapsed_s=r['elapsed_s'],
        scope='Two actual 50-step native batches, split restart, conservation and cache payload guards; not steady performance acceptance.')
    atomic_json(out/'component_checks.json',result);print(json.dumps(result,indent=2))
    if not result['passed']:raise SystemExit(1)


if __name__=='__main__':main()
