"""Re-solve energy on verified stored flow fields using mixed outlet re-entry."""
from pathlib import Path
import os,sys,json,argparse,hashlib,shutil,gc
os.environ.update(OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from lica_thermal.gyroid_cut import GyroidCut
from lica_thermal.gyroid_cut_cht import solve as hx_energy
from lica_thermal.cpu_stack import solve as plate_energy
from lica_thermal.cpu_system_analysis import digest,read_accepted

def recover(src,dest):
    d=json.loads((src/'result.json').read_text())
    if not d.get('passed') or d.get('state')!='complete':raise ValueError('Incomplete flow/thermal case')
    names={'cold_plate':['water'],'exchanger':['hot','cold']}[d['component']]
    flows=[];evidence={}
    for name in names:
        f=src/(name+'_checkpoint.npz');receipt=json.loads((src/(name+'_complete.json')).read_text())
        stored=receipt['report']
        if not stored.get('steady_converged') or stored!=next(v for v in d['flows'] if v['name']==name) or not 0<=stored['nonlinear_residual']<=1e-7:
            raise ValueError('Unverified momentum data')
        if digest(f)!=receipt['checkpoint_sha256']:raise ValueError('Flow checkpoint digest differs')
        evidence[name]=receipt['checkpoint_sha256']
        with np.load(f,allow_pickle=False) as z:flows.append([z['volume_flux_'+str(i)] for i in range(3)])
    g=GyroidCut.load(src/'geometry.npz',d['geometry'])
    dest.mkdir(parents=True,exist_ok=False)
    if names==['water']:
        if not d.get('layers'):raise ValueError('Layered plate inputs required')
        layers=[{k:v[k] for k in ('name','width_mm','thickness_mm','ny','k_W_mK','heated')} for v in d['layers']]
        T,stack,r=plate_energy(g,flows[0],d['heater_power_W'],inlet_K=d['streams']['water']['inlet_K'],layers=layers,mixed_outlet=True)
        np.savez_compressed(dest/'stack_temperature.npz',**stack)
    else:
        T,r=hx_energy(g,*flows,hot_K=d['streams']['hot']['inlet_K'],cold_K=d['streams']['cold']['inlet_K'],
            solver='ilu_lgmres',mixed_outlet=True)
    np.savez_compressed(dest/'temperature.npz',temperature_K=T,temperature_defined=np.isfinite(T))
    shutil.copy2(src/'geometry.npz',dest/'geometry.npz')
    updated={k:d[k] for k in ('component','flows','geometry','pressure','input','accuracy_scope')}
    updated.update(r,passed=True,state='complete',active_solvers=0,flow_source=str(src.resolve()),
        source_result_sha256=digest(src/'result.json'),flow_checkpoint_sha256=evidence,
        scope='Stored steady LICA flow, new conservative CHT solve with mixed outlet re-entry. No momentum feedback.')
    tmp=dest/'candidate.json';tmp.write_text(json.dumps(updated,indent=2,allow_nan=False))
    read_accepted(tmp,d['component']);tmp.replace(dest/'result.json')
    return dict(state='complete',heat_W=r['heat_transfer_W'],original_heat_W=d['heat_transfer_W'],balance=r['relative_heat_balance'],
        peak_K=r.get('heater_region_peak_K'),original_peak_K=d.get('heater_region_peak_K'),streams=r['streams'])

def main():
    p=argparse.ArgumentParser();p.add_argument('--cases',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if os.name=='nt':
        import psutil
        proc=psutil.Process();proc.cpu_affinity(proc.cpu_affinity()[:2]);proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if os.name=='nt' else 5)
    config=json.loads(a.cases.read_text());a.output.mkdir(parents=True,exist_ok=False)
    records={};used={row[k] for row in config['cases'] for k in ('hx','cp')}
    for tag in sorted(used):
        src=Path(config['component_runs'][tag]);dest=a.output/tag
        try:
            d=json.loads((src/'result.json').read_text())
            if any(s.get('total_boundary_reverse_inflow_kg_s',0)>s['prescribed_port_net_kg_s']*1e-12 for s in d['streams'].values()):
                records[tag]=recover(src,dest);config['component_runs'][tag]=str(dest.resolve())
            else:
                read_accepted(src/'result.json',d['component']);records[tag]=dict(state='unchanged_no_backflow')
        except (OSError,ValueError,RuntimeError,KeyError,StopIteration) as e:
            records[tag]=dict(state='blocked',reason=str(e));config['component_runs'][tag]=str((a.output/'blocked'/tag).resolve())
        gc.collect();print(json.dumps({tag:records[tag]}),flush=True)
        (a.output/'port_audit.json').write_text(json.dumps(records,indent=2))
    (a.output/'cases.json').write_text(json.dumps(config,indent=2))

if __name__=='__main__':main()
