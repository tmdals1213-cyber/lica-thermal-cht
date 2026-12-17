"""Synchronized accepted-state restart bundles for the rotating thermal driver.

A thermal NPZ alone is not a restart. Native flow, density, averaging, adaptive
time-step state, pressure geometry history and thermal storage must share one
physical time, configuration and implementation identity.
"""
from pathlib import Path, PurePosixPath
import os, shutil, struct
import numpy as np
from .fan_system import load, read_snapshot, fixed_model
from .cht import sha
from .runner import atomic_json


CASE_INPUTS=['grid.dat','lica.in','rotor.in','fan_geometry.in','observer.in']
NATIVE_STATES=['fan_density_restart.bin','fan_average_restart.bin','fan_coupling_runtime.bin']
ROOT_STATES=['input.json','thermal_model.json','identity.json','thermal_checkpoint.npz']


def _flow_clock(path):
    with Path(path).open('rb') as f:
        records=[]
        for _ in range(2):
            marker=f.read(4)
            if len(marker)!=4:raise ValueError('Truncated native flow header')
            n,=struct.unpack('<i',marker);data=f.read(n)
            if len(data)!=n or f.read(4)!=marker:raise ValueError('Invalid native flow record')
            records.append(data)
    _,_,t,dt=struct.unpack('<2q2d',records[1])
    return t,dt


def check_components(directory, flow_file):
    directory=Path(directory);case=directory/'case';spec=load(directory/'input.json');identity=load(directory/'identity.json')
    _,edges,velocity,pressure,_,meta=read_snapshot(directory,flow_file)
    if not all(np.isfinite(v).all() for v in [*velocity,pressure]):raise ValueError('Nonfinite native flow checkpoint')
    shape=tuple(spec['mesh']['cells']);count=int(np.prod(shape));time_s=meta['snapshot_time_s']
    model,start=fixed_model(spec,edges)
    with np.load(directory/'thermal_checkpoint.npz') as state:
        temp=state['temperature_K'].copy();rho=state['density'].copy();thermal_time=float(state['time_s']);step=int(state['step'])
        if not np.array_equal(state['body_ids'],model.labels) or int(state['thermal_crop_start'])!=start:
            raise ValueError('Thermal geometry/material history differs')
        phase=float(state['rotor_angle_rad'])
    if temp.shape!=model.shape or rho.shape!=model.shape or not np.isfinite(temp).all() or not np.isfinite(rho).all() or np.any(temp<=0) or np.any(rho<=0):
        raise ValueError('Invalid thermal restart state')
    raw=(case/'fan_density_restart.bin').read_bytes()
    if len(raw)!=48+8*count or raw[:8]!=b'FANDEN01' or struct.unpack_from('<3q',raw,8)!=shape:
        raise ValueError('Invalid native density checkpoint')
    density_time,reference=struct.unpack_from('<2d',raw,32)
    if reference!=spec['fluid']['rho_kg_m3']:raise ValueError('Reference density changed')
    fullrho=np.frombuffer(raw,dtype='<f8',offset=48).reshape(shape,order='F')*reference
    if not np.isfinite(fullrho).all() or np.any(fullrho<=0) or np.max(abs(fullrho[start:]-rho))>1e-13:
        raise ValueError('Native and thermal densities differ')
    if not identity['feedback'] and np.max(abs(fullrho-reference))>1e-13:
        raise ValueError('Feedback-disabled checkpoint has nonconstant density')
    raw=(case/'fan_average_restart.bin').read_bytes()
    avg_count=(shape[0]+1)*shape[1]*shape[2]+shape[0]*(shape[1]+1)*shape[2]+shape[0]*shape[1]*(shape[2]+1)+2*count
    if len(raw)!=48+8*avg_count or raw[:8]!=b'FANSUM01' or struct.unpack_from('<3q',raw,8)!=shape:
        raise ValueError('Invalid native averaging checkpoint')
    average_time,weight=struct.unpack_from('<2d',raw,32)
    if not np.isfinite(np.frombuffer(raw,dtype='<f8',offset=32)).all() or weight<0:raise ValueError('Invalid averaging storage')
    raw=(case/'fan_coupling_runtime.bin').read_bytes()
    if len(raw)!=64+4*count or raw[:8]!=b'FANRT001' or struct.unpack_from('<3q',raw,8)!=shape:
        raise ValueError('Missing or invalid coupled runtime/geometry history')
    runtime_time,dt,dtt,native_step=struct.unpack_from('<3dq',raw,32)
    geometry_history=np.frombuffer(raw,dtype='<i4',offset=64)
    native_time,native_dt=_flow_clock(flow_file)
    if not np.isfinite([dt,dtt]).all() or min(dt,dtt)<=0 or abs(dt-native_dt)>1e-12 or native_step<0 or np.any((geometry_history!=0)&(geometry_history!=1)):
        raise ValueError('Invalid adaptive time-step or moving-geometry history')
    if max(abs(v-time_s) for v in [thermal_time,density_time,average_time,runtime_time])>1e-12:
        raise ValueError('Flow, density, averaging, runtime and thermal clocks differ')
    rotor=spec['rotor'];omega=rotor['rpm']*2*np.pi/60;ramp=rotor['ramp_s']
    expected_phase=omega*.5*(time_s-ramp/np.pi*np.sin(np.pi*time_s/ramp)) if time_s<ramp else omega*(time_s-.5*ramp)
    if not np.isfinite(phase) or abs(phase-expected_phase)>1e-10:raise ValueError('Thermal and native rotor phases differ')
    mask=model.fluid.reshape(model.shape,order='F')
    eos_error=float(np.max(abs(rho[mask]-reference*spec['fluid']['inlet_temperature_K']/temp[mask]))) if identity['feedback'] else 0.
    if eos_error>1e-9:raise ValueError('Thermal/EOS state not converged at checkpoint')
    return dict(time_s=time_s,step=step,rotor_angle_rad=phase,native_step=native_step,EOS_density_error_kg_m3=eos_error),temp,rho


def archive_checkpoint(run, step):
    """Call only after native checkpoint and accepted thermal state are written."""
    run=Path(run).resolve();snapshots=list((run/'case').glob('fld[0-9]*'))
    if not snapshots:raise ValueError('Native accepted flow checkpoint missing')
    flow=max(snapshots,key=lambda f:_flow_clock(f)[0]);audit,_,_=check_components(run,flow)
    if audit['step']!=step:raise ValueError('Thermal checkpoint step differs')
    parent=run/'checkpoints';parent.mkdir(exist_ok=True);final=parent/f'step_{step:06d}';pending=parent/f'.step_{step:06d}.pending'
    if final.exists() or pending.exists():raise FileExistsError('Checkpoint already exists; do not overwrite an accepted state')
    (pending/'case').mkdir(parents=True)
    for name in ROOT_STATES:
        shutil.copy2(run/name,pending/name)
    for name in [*CASE_INPUTS,*NATIVE_STATES]:shutil.copy2(run/'case'/name,pending/'case'/name)
    shutil.copy2(flow,pending/'case/state.fld')
    project=Path(__file__).resolve().parents[1]
    for name,digest in load(run/'identity.json')['source_sha256'].items():
        rel=PurePosixPath(name)
        if rel.is_absolute() or '..' in rel.parts or ':' in name or sha(project/name)!=digest:
            raise ValueError('Running implementation changed before checkpoint: '+name)
        target=pending/'sources'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(project/name,target)
    check_components(pending,pending/'case/state.fld')
    hashes={p.relative_to(pending).as_posix():sha(p) for p in pending.rglob('*') if p.is_file()}
    manifest=dict(schema_version=1,accepted=True,source_run=str(run),files_sha256=hashes,**audit)
    atomic_json(pending/'checkpoint.json',manifest);os.replace(pending,final)
    atomic_json(run/'latest_checkpoint.json',dict(path=str(final),time_s=audit['time_s'],step=step,manifest_sha256=sha(final/'checkpoint.json')))
    return final


def load_checkpoint(path, build, source_hashes, control):
    """Reject incomplete, tampered, differently built or differently configured bundles."""
    path=Path(path).resolve();manifest=load(path/'checkpoint.json')
    if manifest.get('schema_version')!=1 or manifest.get('accepted') is not True:raise ValueError('Unaccepted checkpoint')
    identity=load(path/'identity.json')
    expected=set(ROOT_STATES)|{'case/'+n for n in [*CASE_INPUTS,*NATIVE_STATES,'state.fld']}|{'sources/'+n for n in identity['source_sha256']}
    if set(manifest.get('files_sha256',{}))!=expected:raise ValueError('Incomplete checkpoint manifest')
    for name,digest in manifest['files_sha256'].items():
        rel=PurePosixPath(name)
        if rel.is_absolute() or '..' in rel.parts or ':' in name or sha(path/name)!=digest:
            raise ValueError('Checkpoint integrity check failed: '+name)
    buildmeta=load(Path(build)/'live_provenance.json')
    if sha(Path(build)/'fan_live.dll')!=buildmeta['dll_sha256'] or identity['live_build']['dll_sha256']!=buildmeta['dll_sha256']:
        raise ValueError('Checkpoint native build differs')
    if identity['source_sha256']!=source_hashes:raise ValueError('Checkpoint Python implementation differs')
    if identity.get('control')!=control:raise ValueError('Checkpoint physical/iteration configuration differs')
    audit,temp,rho=check_components(path,path/'case/state.fld')
    if abs(audit['time_s']-manifest['time_s'])>1e-12 or audit['step']!=manifest['step']:
        raise ValueError('Checkpoint manifest clock differs')
    return path,audit,temp,rho
