"""Independent SI viscosity and clock guards for the native moving SST API."""
from pathlib import Path
import os,sys,argparse,json,shutil,time
os.environ.update(OMP_NUM_THREADS='2',OMP_STACKSIZE='64M',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,psutil
from lica_thermal.live_fan import LiveFan
from lica_thermal.fan_system import load,read_snapshot
from lica_thermal.moving_checkpoint import check_components
from lica_thermal.runner import atomic_json
from lica_thermal.cht import sha


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['checkpoint','build','output']:p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();proc=psutil.Process();proc.cpu_affinity([4,5]);proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    for name in ['active_physical_development','active_physical_verification']:
        owner=load(ROOT/'runs'/f'{name}.json')
        try:alive=abs(psutil.Process(owner['runner_pid']).create_time()-owner['runner_create_time'])<.001
        except psutil.NoSuchProcess:alive=False
        if owner.get('active') and alive:raise RuntimeError('Wait for owned physical sequence to finish')
    audit,state=check_components(a.checkpoint,a.checkpoint/'case/state.fld');_,edges,_,_,_,_=read_snapshot(a.checkpoint,a.checkpoint/'case/state.fld')
    a.output.mkdir(parents=True,exist_ok=False);case=a.output/'case';shutil.copytree(a.checkpoint/'case',case)
    shutil.copy2(case/'state.fld',case/'initial.fld');(case/'density_initialization.in').write_text('restart\n')
    lines=(case/'lica.in').read_text().splitlines();flags=lines[1].split();flags[2]='1';lines[1]=' '.join(flags);lines[14]='initial.fld';(case/'lica.in').write_text('\n'.join(lines)+'\n')
    dx,dy,dz=[np.diff(e) for e in edges];cell=dx[:,None,None]*(dy[None,:,None]*dz[None,None,:])
    fan=LiveFan(a.build,case);fan.enable_moving_geometry(state['phase_volume_m3'][0]/cell)
    nu_t=np.full(cell.shape,2.5e-6);fan.set_sst_viscosity(nu_t,audit['time_s']);dynamic,meta=fan.sst_viscosity()
    full_fluid=state['phase_volume_m3'][0]==cell;expected=state['density_kg_m3']*nu_t
    error=float(np.max(abs(dynamic[full_fluid]-expected[full_fluid])));checks=dict(SI_dynamic_viscosity_matches_rho_nut=error<1e-18,active_api=meta['active']==1,clock_matches=meta['time_s']==audit['time_s'])
    try:fan.set_sst_viscosity(nu_t,audit['time_s']+.01)
    except ValueError:checks['wrong_physical_clock_rejected']=True
    else:checks['wrong_physical_clock_rejected']=False
    after,_=fan.sst_viscosity();checks['rejected_update_leaves_state_unchanged']=np.array_equal(dynamic,after)
    fan.set_sst_viscosity(np.zeros_like(nu_t),audit['time_s']);zero,zero_meta=fan.sst_viscosity();checks['explicit_zero_stress']=np.max(abs(zero))==0
    fan.close()
    result=dict(passed=all(checks.values()),checks={k:bool(v) for k,v in checks.items()},max_dynamic_viscosity_error_Pa_s=error,full_fluid_cells=int(full_fluid.sum()),source_sha256={n:sha(ROOT/n) for n in ['tools/verify_moving_sst_api.py','lica_thermal/live_fan.py','src/fan_sst_api.inc']},native_build_sha256=sha(a.build/'fan_live.dll'),scope='Native SI eddy stress conversion and physical clock guards; no new flow/time advance')
    atomic_json(a.output/'result.json',result);print(json.dumps(result,indent=2))
    if not result['passed']:raise SystemExit(1)


if __name__=='__main__':main()
