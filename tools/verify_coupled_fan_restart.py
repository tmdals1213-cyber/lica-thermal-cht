"""Compare an uninterrupted coupled run with its actual split-state replay."""
from pathlib import Path
import argparse,json,sys,shutil,struct
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from lica_thermal.fan_system import load
from lica_thermal.fan_checkpoint import load_checkpoint,check_components
from lica_thermal.runner import atomic_json


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--reference',type=Path,required=True);p.add_argument('--replay',type=Path,required=True);p.add_argument('--build',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    reference=a.reference.resolve();replay=a.replay.resolve();out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
    ri,si=load(reference/'identity.json'),load(replay/'identity.json');rr,sr=load(reference/'result.json'),load(replay/'result.json')
    if not rr['passed'] or not sr['passed']:raise ValueError('Both coupled calculations must pass before a restart comparison')
    checkpoint=Path(si['resume_checkpoint']).resolve();manifest=load(checkpoint/'checkpoint.json')
    if Path(manifest['source_run']).resolve()!=reference:raise ValueError('Replay does not descend from the reference calculation')
    load_checkpoint(checkpoint,a.build,ri['source_sha256'],ri['control'])
    if si['source_sha256']!=ri['source_sha256'] or si['control']!=ri['control'] or si['live_build']['dll_sha256']!=ri['live_build']['dll_sha256']:
        raise ValueError('Reference/replay implementation or controls differ')
    if abs(sr['start_time_s']-manifest['time_s'])>1e-12 or abs(rr['end_time_s']-sr['end_time_s'])>1e-12:
        raise ValueError('Split restart physical times differ')
    tolerances={'u':2e-8,'v':2e-8,'w':2e-8,'pressure_Pa':2e-6,'temperature_K':2e-10,'density_kg_m3':1e-12,'time_s':1e-12,'rotor_angle_rad':1e-12}
    differences={};checks={};bitwise={}
    with np.load(reference/'fields.npz') as ref,np.load(replay/'fields.npz') as resumed:
        for name,tol in tolerances.items():
            if ref[name].shape!=resumed[name].shape:raise ValueError('Restart field shape differs')
            differences[name]=float(np.max(abs(ref[name]-resumed[name])));checks[name]=differences[name]<=tol
            bitwise[name]=bool(np.array_equal(ref[name],resumed[name]))
    ref_runtime=(reference/'case/fan_coupling_runtime.bin').read_bytes();replay_runtime=(replay/'case/fan_coupling_runtime.bin').read_bytes()
    checks['native_geometry_history_equal']=ref_runtime[64:]==replay_runtime[64:]
    ref_times=struct.unpack_from('<3dq',ref_runtime,32);replay_times=struct.unpack_from('<3dq',replay_runtime,32)
    checks['native_adaptive_clock_equal']=max(abs(x-y) for x,y in zip(ref_times[:3],replay_times[:3]))<1e-12 and ref_times[3]==replay_times[3]
    # Negative cases exercise guards without launching or altering a live solver.
    bad=dict(ri['control']);bad['dt_limit_s']*=.5
    try:load_checkpoint(checkpoint,a.build,ri['source_sha256'],bad)
    except ValueError:checks['changed_controls_rejected']=True
    else:checks['changed_controls_rejected']=False
    bad=dict(ri['source_sha256']);bad[next(iter(bad))]='0'*64
    try:load_checkpoint(checkpoint,a.build,bad,ri['control'])
    except ValueError:checks['changed_source_rejected']=True
    else:checks['changed_source_rejected']=False
    broken=out/'mismatched_clock';shutil.copytree(checkpoint,broken)
    with np.load(broken/'thermal_checkpoint.npz') as f:state={n:f[n].copy() for n in f.files}
    state['time_s']=state['time_s']+.001;np.savez_compressed(broken/'thermal_checkpoint.npz',**state)
    try:check_components(broken,broken/'case/state.fld')
    except ValueError as error:checks['mismatched_clocks_rejected']='clocks differ' in str(error)
    else:checks['mismatched_clocks_rejected']=False
    try:load_checkpoint(broken,a.build,ri['source_sha256'],ri['control'])
    except ValueError as error:checks['changed_bytes_rejected']='integrity check' in str(error)
    else:checks['changed_bytes_rejected']=False
    result=dict(passed=all(checks.values()),checks=checks,max_absolute_differences=differences,tolerances=tolerances,bitwise_equal=bitwise,reference=str(reference),replay=str(replay),checkpoint=str(checkpoint),scope='Same-build physical split restart of native momentum, density, thermal state, time-step and moving-pressure geometry history; fixed downstream thermal crop, no full moving thermal/SST claim')
    atomic_json(out/'result.json',result);print(json.dumps(result,indent=2))
    if not result['passed']:raise SystemExit(1)


if __name__=='__main__':main()
