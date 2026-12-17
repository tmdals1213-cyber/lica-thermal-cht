"""Check full native fan/heat-exchanger phase partitions and moving apertures."""
from pathlib import Path
import argparse, os, sys, json, time, struct, hashlib
os.environ.update(OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='2')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,psutil
from lica_thermal.fan_phase_geometry import FanPhaseGeometry
from lica_thermal.runner import atomic_json


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    proc=psutil.Process();cpus=proc.cpu_affinity();proc.cpu_affinity(cpus[4:6] if len(cpus)>5 else cpus[:2]);proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    owner_path=ROOT/'runs/active_physical_development.json'
    if owner_path.exists():
        prior=json.loads(owner_path.read_text(encoding='utf-8'))
        try:alive=abs(psutil.Process(prior['runner_pid']).create_time()-prior['runner_create_time'])<.001
        except psutil.NoSuchProcess:alive=False
        if prior.get('active') and alive:raise RuntimeError('Physical-development owner is still active')
    a.output.mkdir(parents=True,exist_ok=False);start=time.monotonic()
    owner=dict(active=True,role='full_moving_phase_geometry_component',runner_pid=proc.pid,runner_create_time=proc.create_time(),run=str(a.output.resolve()),cpu_limit=2)
    atomic_json(owner_path,owner)
    try:
        spec=json.loads((a.checkpoint/'input.json').read_text(encoding='utf-8'));saved=json.loads((a.checkpoint/'checkpoint.json').read_text(encoding='utf-8'))
        edges=[np.linspace(lo,hi,n+1)*.001 for lo,hi,n in zip(spec['mesh']['lower_mm'],spec['mesh']['upper_mm'],spec['mesh']['cells'])]
        dt=struct.unpack_from('<d',(a.checkpoint/'case/fan_coupling_runtime.bin').read_bytes(),40)[0]*60/(abs(spec['rotor']['rpm'])*np.pi)
        model=FanPhaseGeometry(spec,edges);state=model.interval(saved['time_s'],dt)
        old,new=state['old']['volume_m3'],state['new']['volume_m3'];area=state['mean_fluid_face_area_m2'];checks={}
        checks['all_phase_volumes_nonnegative']=bool(old.min()>=0 and new.min()>=0)
        defect=max(float(np.max(abs(v.sum(axis=0)-model.cell_volume))) for v in [old,new])
        checks['cell_volume_partition']=defect<1e-20
        checks['fluid_apertures_bounded']=all(np.min(q)>=0 and np.max(q/a)<=1+1e-12 for q,a in zip(area,model.face_area))
        checks['stationary_bodies_stay_fixed']=bool(np.array_equal(old[1],new[1]) and np.array_equal(old[3:],new[3:]))
        checks['fluid_rotor_storage_equal_opposite']=float(np.max(abs((new[0]-old[0])+(new[2]-old[2]))))<1e-23
        checks['rotor_GCL']=state['rotor_sweep']['max_local_GCL_defect_m3']<state['rotor_sweep']['absolute_GCL_tolerance_m3']
        contacts=0
        for d,a_face in enumerate(model.face_area):
            count=sum(m[d].astype(int) for m in model.box_face_masks);shared=count>1;contacts+=int(np.count_nonzero(shared))
            if np.any(shared) and np.any(area[d][shared]!=0):raise RuntimeError('Shared stationary contact face leaked fluid')
        checks['stationary_contacts_union_once']=contacts>0
        # The same body cannot change total mass simply by changing rotor phase.
        volume_change=(new-old).sum(axis=(1,2,3));checks['every_body_total_volume_constant']=bool(np.max(abs(volume_change))<1e-20)
        arrays=dict(volume_old_m3=old,volume_new_m3=new,dt_s=dt,time_s=saved['time_s'],phase_names=np.array(model.names),cell_volume_m3=model.cell_volume)
        for d,e in enumerate(edges):arrays[f'edge_{d}_m']=e
        for d,q in enumerate(area):arrays[f'fluid_mean_area_{d}_m2']=q
        for d,q in enumerate(state['swept_phase_solid_volume_m3']):arrays[f'solid_swept_volume_{d}_m3']=q
        np.savez_compressed(a.output/'geometry.npz',**arrays)
        sources=['lica_thermal/fan_phase_geometry.py','lica_thermal/fan_cut_geometry.py','lica_thermal/moving_volume.py','tools/verify_full_fan_phase_geometry.py']
        result=dict(passed=all(checks.values()),checks={k:bool(v) for k,v in checks.items()},phase_names=model.names,old=state['old']['audit'],new=state['new']['audit'],rotor_sweep=state['rotor_sweep'],max_volume_partition_defect_m3=defect,phase_total_volume_changes_m3=volume_change.tolist(),shared_stationary_contact_faces=contacts,
                    source_checkpoint=str(a.checkpoint.resolve()),source_sha256={s:hashlib.sha256((ROOT/s).read_bytes()).hexdigest() for s in sources},elapsed_s=time.monotonic()-start,scope='Full material partition and time-integrated fluid aperture for actual native fan, casing and aligned heatsink. No fluid pressure projection, thermal exchange or moving SST integration yet.')
        atomic_json(a.output/'result.json',result);print(json.dumps(result,indent=2))
        if not result['passed']:raise RuntimeError('Full moving phase geometry check failed')
    except BaseException as exc:
        atomic_json(a.output/'failure.json',dict(passed=False,error=str(exc),elapsed_s=time.monotonic()-start));raise
    finally:atomic_json(owner_path,dict(owner,active=False))


if __name__=='__main__':main()
