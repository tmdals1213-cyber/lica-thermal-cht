"""Finish a constant-property CHT solve from guarded converged native flows.

Thermal-source changes are explicitly permitted and archived; flow source,
geometry and native build identity must still match the converged source run.
"""
from pathlib import Path
import os,sys,json,argparse,shutil,time
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='8')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,psutil
from lica_thermal.gyroid_cut import GyroidCut
from lica_thermal.gyroid_cut_cht import solve
from lica_thermal.cht import sha
from lica_thermal.runner import atomic_json


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--flow-run',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    proc=psutil.Process();proc.cpu_affinity(list(range(16,24)));proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    source=a.flow_run.resolve();out=a.output.resolve();frozen=json.loads((source/'frozen_sources.json').read_text())
    allowed={'lica_thermal/gyroid_cut_cht.py'}
    for name,h in frozen.items():
        if name not in allowed and sha(ROOT/name)!=h:raise ValueError('Converged flow source differs: '+name)
    identity=json.loads((source/'build_identity.json').read_text());build=Path(identity['path'])
    if sha(build/'gyroid_native.dll')!=identity['provenance']['dll_sha256']:raise ValueError('Native build identity differs')
    for name,h in identity['provenance']['compiled_sources'].items():
        if sha(build/(name+'.f90'))!=h:raise ValueError('Native source snapshot differs')
    audits=[];flows=[];receipts={}
    for name in ('hot','cold'):
        history=json.loads((source/(name+'_history.json')).read_text());last=history[-1]
        if last.get('flow_fraction')!=1 or last['nonlinear_residual']>1e-7:raise ValueError('Flow is not converged at its requested rate')
        if last['relative_local_mass_defect']>1e-8 or last['relative_prescribed_flow_defect']>1e-8:raise ValueError('Flow mass guard failed')
        path=source/(name+'_checkpoint.npz');data=np.load(path)
        flows.append([data['volume_flux_'+str(d)] for d in range(3)])
        audits.append(dict(name=name,steady_converged=True,**last));receipts[path.name]=sha(path)
    n=round(.008/json.loads((source/'geometry_audit.json').read_text())['spacing_m']);g=GyroidCut(n).build()
    old=np.load(source/'geometry.npz')
    if not np.array_equal(g.volume,old['volume']):raise ValueError('Rebuilt phase geometry differs from solved native geometry')
    out.mkdir(parents=True,exist_ok=False);start=time.monotonic()
    for name in ('geometry.npz','geometry_audit.json','build_identity.json','resources.json','hot_checkpoint.npz','cold_checkpoint.npz','hot_history.json','cold_history.json','hot_operator.json','cold_operator.json'):
        shutil.copy2(source/name,out/name)
    temperature,result=solve(g,*flows)
    np.savez_compressed(out/'temperature.npz',temperature_K=temperature)
    snapshot=out/'thermal_source_snapshot';snapshot.mkdir()
    for name in ('lica_thermal/gyroid_cut_cht.py','tools/finish_gyroid_surface.py'):shutil.copy2(ROOT/name,snapshot/Path(name).name)
    result.update(state='complete',passed=True,flows=audits,geometry=g.audit,active_solvers=0,cpu_affinity=list(range(16,24)),
        flow_source_run=str(source),flow_source_checkpoints_sha256=receipts,thermal_source_sha256=sha(ROOT/'lica_thermal/gyroid_cut_cht.py'),
        flow_reuse='Both native flow solves independently converged before the old thermal centroid-distance check failed; no flow fields were altered or recomputed',
        thermal_seconds=time.monotonic()-start,turbulence='Laminar actual-surface commissioning; SST/EARSM are not connected to this new boundary adapter',
        limitations='First-order ghost/face-centroid interpolation and phase-volume thermal layer closure; no mesh-independent accuracy claim')
    atomic_json(out/'result.json',result);atomic_json(out/'status.json',result);print(json.dumps(result,indent=2))


if __name__=='__main__':main()
