"""Re-solve exact archived flow/geometry with a different sparse ordering.

No geometry regeneration, velocity recomputation, stabilization, equation or
tolerance change. This can read finalized flow checkpoints while the original
thermal solve is still running, without modifying that run.
"""
from pathlib import Path
from types import SimpleNamespace
import os,sys,json,time,argparse,hashlib
os.environ.update(OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='8')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,psutil
from lica_thermal.gyroid_cut_cht import solve


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--ordering',choices=['COLAMD','MMD_AT_PLUS_A'],default='COLAMD');a=p.parse_args()
    process=psutil.Process();process.cpu_affinity(list(range(16,24)));process.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    if psutil.virtual_memory().available<16*2**30:raise RuntimeError('Insufficient available memory')
    source=a.run;geom=np.load(source/'geometry.npz');audit=json.loads((source/'geometry_audit.json').read_text())
    g=SimpleNamespace(shape=tuple(audit['shape']),h=audit['spacing_m'],volume=geom['volume'],phase_centroids=geom['centroids'],
        faces=[geom['area_'+str(d)] for d in range(3)],patches={k[6:]:geom[k] for k in geom.files if k.startswith('patch_')})
    flows=[]
    for name in ('hot','cold'):
        last=json.loads((source/(name+'_history.json')).read_text())[-1]
        if last['flow_fraction']!=1 or last['nonlinear_residual']>1e-7 or last['relative_local_mass_defect']>1e-8:
            raise ValueError('Only finalized converged flow checkpoints are eligible')
        data=np.load(source/(name+'_checkpoint.npz'));flows.append([data['volume_flux_'+str(d)] for d in range(3)])
    out=a.output;out.mkdir(parents=True,exist_ok=False);start=time.perf_counter()
    T,r=solve(g,*flows,ordering=a.ordering);r['total_thermal_seconds']=time.perf_counter()-start
    np.savez_compressed(out/'temperature.npz',temperature_K=T)
    if (source/'temperature.npz').exists():
        old=np.load(source/'temperature.npz')['temperature_K']
        if not np.array_equal(np.isfinite(old),np.isfinite(T)):raise RuntimeError('Phase support changed')
        delta=float(np.nanmax(abs(T-old)));r['reference_temperature_max_difference_K']=delta
        if delta>1e-6:raise RuntimeError('Reordered temperature field differs from reference')
    r.update(passed=True,flow_source=str(source.resolve()),geometry=audit,
        flow_geometry_sha256={n:hashlib.sha256((source/n).read_bytes()).hexdigest() for n in ['geometry.npz','hot_checkpoint.npz','cold_checkpoint.npz']},
        thermal_source_sha256=hashlib.sha256((ROOT/'lica_thermal/gyroid_cut_cht.py').read_bytes()).hexdigest(),
        scope='Sparse permutation only; identical archived geometry, mass flux, equations and acceptance tolerances')
    (out/'result.json').write_text(json.dumps(r,indent=2));print(json.dumps({k:r[k] for k in ['heat_transfer_W','linear_solve_seconds','total_thermal_seconds','thermal_unknowns','thermal_matrix_nnz','relative_heat_balance','reference_temperature_max_difference_K'] if k in r},indent=2))


if __name__=='__main__':main()
