"""New thermal solve from immutable, converged native flow/geometry records."""
from pathlib import Path
import os,sys,json,argparse,time,shutil
os.environ.update(OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,psutil
from lica_thermal.gyroid_cut import GyroidCut
from lica_thermal.gyroid_cut_cht import solve
from lica_thermal.cht import sha
from lica_thermal.runner import atomic_json


def main():
    p=argparse.ArgumentParser();p.add_argument('--flow-run',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    proc=psutil.Process();proc.cpu_affinity(list(range(16,24)) if os.name=='nt' else proc.cpu_affinity()[:16]);proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if os.name=='nt' else 5)
    source=a.flow_run.resolve();out=a.output.resolve();out.mkdir(parents=True,exist_ok=False);start=time.monotonic()
    def status(state,**kw):atomic_json(out/'status.json',dict(state=state,active_solvers=1,elapsed_s=time.monotonic()-start,**kw))
    try:
        status('verifying_saved_flows');frozen=json.loads((source/'frozen_sources.json').read_text())
        for name,h in frozen.items():
            if sha(source/'source_snapshot'/name)!=h:raise ValueError('Archived source changed: '+name)
        metadata=json.loads((source/'build_identity.json').read_text());build=Path(metadata['path']);native=metadata['provenance']
        if sha(build/native.get('library_file','gyroid_native.dll'))!=native['dll_sha256']:raise ValueError('Archived native library changed')
        flows=[];audits=[];receipts={}
        for name in ('hot','cold'):
            saved=source/(name+'_checkpoint.npz');complete=json.loads((source/(name+'_complete.json')).read_text());report=complete['report']
            if sha(saved)!=complete['checkpoint_sha256']:raise ValueError('Flow checkpoint hash differs')
            if not report['steady_converged'] or report['flow_fraction']!=1 or report['nonlinear_residual']>1e-7:raise ValueError('Flow is not independently converged')
            if max(report['relative_local_mass_defect'],report['relative_prescribed_flow_defect'])>1e-8:raise ValueError('Mass guard failed')
            with np.load(saved) as f:flows.append([f['volume_flux_'+str(d)].copy() for d in range(3)])
            audits.append(report);receipts[saved.name]=sha(saved)
        g=GyroidCut.load(source/'geometry.npz',json.loads((source/'geometry_audit.json').read_text()))
        receipts['geometry.npz']=sha(source/'geometry.npz')
        for name in ('geometry.npz','geometry_audit.json','case_config.json','build_identity.json','hot_checkpoint.npz','cold_checkpoint.npz','hot_complete.json','cold_complete.json','hot_history.json','cold_history.json'):
            shutil.copy2(source/name,out/name)
        snapshots={}
        for name in ('lica_thermal/gyroid_cut_cht.py','lica_thermal/thermal_linear.py','tools/recover_gyroid_thermal.py'):
            dest=out/'thermal_source_snapshot'/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/name,dest);snapshots[name]=sha(ROOT/name)
        def notify(record):
            if any(sha(ROOT/name)!=h for name,h in snapshots.items()):raise RuntimeError('Thermal source changed while solving')
            status('solving_joint_embedded_temperature',**record);print(json.dumps(dict(stream='thermal',**record)),flush=True)
        T,result=solve(g,*flows,solver='ilu_lgmres',callback=notify)
        np.savez_compressed(out/'temperature.npz',temperature_K=T,temperature_defined=np.isfinite(T))
        comparison={}
        if (source/'temperature.npz').exists():
            with np.load(source/'temperature.npz') as f:old=f['temperature_K']
            ref=json.loads((source/'result.json').read_text());diff=float(np.nanmax(abs(T-old)));qerr=abs(result['heat_transfer_W']/ref['heat_transfer_W']-1)
            if diff>1e-4 or qerr>1e-7:raise RuntimeError('Saved direct-reference comparison failed')
            comparison=dict(max_temperature_difference_K=diff,relative_heat_difference=qerr)
        result.update(state='complete',passed=True,active_solvers=0,elapsed_s=time.monotonic()-start,flows=audits,geometry=g.audit,
            flow_source_run=str(source),source_data_sha256=receipts,thermal_source_sha256=snapshots,direct_comparison=comparison,
            flow_reuse='Exact archived geometry and hash-checked, independently converged native flow fields; coupled nonzero energy equations unchanged; isolated zero-equation handling is reported',
            limitations='Steady laminar constant-property CHT; first-order embedded thermal interface')
        atomic_json(out/'result.json',result);atomic_json(out/'status.json',result);print(json.dumps(result,indent=2))
    except BaseException as e:atomic_json(out/'status.json',dict(state='failed',active_solvers=0,error=str(e)[:1000]));raise


if __name__=='__main__':main()
