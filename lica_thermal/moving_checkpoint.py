"""Accepted full-phase physical fan/CHT restart bundles.

The fixed-crop bundle is intentionally not accepted by this loader. Reuse its
native filenames/flow-clock reader, but validate every moving material state,
accepted fluid fraction and shared physical clock explicitly.
"""
from pathlib import Path, PurePosixPath
import os, shutil, struct
import numpy as np
from lica_thermal.fan_checkpoint import CASE_INPUTS, NATIVE_STATES, _flow_clock
from lica_thermal.fan_system import load, read_snapshot
from lica_thermal.cht import sha
from lica_thermal.runner import atomic_json

NATIVE=[*NATIVE_STATES,'fan_cut_geometry_restart.bin']
ROOT_FILES=['input.json','identity.json','phase_checkpoint.npz']


def check_components(directory,flow_file):
    directory=Path(directory);case=directory/'case';spec=load(directory/'input.json');identity=load(directory/'identity.json')
    _,edges,velocity,pressure,_,meta=read_snapshot(directory,flow_file)
    if not all(np.isfinite(q).all() for q in [*velocity,pressure]):raise ValueError('Nonfinite moving native flow')
    shape=tuple(spec['mesh']['cells']);nc=int(np.prod(shape));time_s=meta['snapshot_time_s']
    widths=[np.diff(q) for q in edges];cell_volume=widths[0][:,None,None]*widths[1][None,:,None]*widths[2][None,None,:]
    expected_names=['fluid','casing','rotor',*[b['name'] for b in spec['geometry']['heatsink_boxes_mm']]]
    with np.load(directory/'phase_checkpoint.npz') as saved:state={k:saved[k].copy() for k in saved.files}
    volume=state['phase_volume_m3'];temperature=state['temperature_K'];rho=state['density_kg_m3'];phase=float(state['rotor_angle_rad']);step=int(state['step'])
    if state['phase_names'].tolist()!=expected_names or volume.shape!=(len(expected_names),*shape) or temperature.shape!=volume.shape or rho.shape!=shape:
        raise ValueError('Moving material identities or dimensions differ')
    if not np.isfinite(volume).all() or volume.min()<0 or np.max(abs(volume.sum(axis=0)-cell_volume)/cell_volume)>1e-12:
        raise ValueError('Moving material volume partition differs')
    occupied=volume>0
    if not np.isfinite(temperature[occupied]).all() or np.any(temperature[occupied]<=0) or not np.isnan(temperature[~occupied]).all() or not np.isfinite(rho).all() or np.any(rho<=0):
        raise ValueError('Invalid moving temperature/density storage')
    wet_enabled = 'wet_case' in identity.get('control',{})
    if wet_enabled or any(name in state for name in ('vapor_Y','wet_time_s','net_condensed_kg','gross_condensed_kg','gross_evaporated_kg')):
        from .moving_wet import verify_checkpoint
        verify_checkpoint(state, volume[0]>0, time_s, wet_enabled)
    sst_names={'k_m2_s2','omega_s','nu_t_m2_s','sst_time_s'}
    use_sst=bool(identity.get('control',{}).get('sst',False))
    if use_sst:
        if not sst_names.issubset(state):raise ValueError('SST checkpoint state missing')
        fluid=volume[0]>0
        for name in ['k_m2_s2','omega_s']:
            q=state[name]
            if q.shape!=shape or not np.isfinite(q[fluid]).all() or not np.isnan(q[~fluid]).all():raise ValueError('Invalid SST phase storage')
        if np.any(state['k_m2_s2'][fluid]<0) or np.any(state['omega_s'][fluid]<=0):raise ValueError('Nonpositive SST restart')
        q=state['nu_t_m2_s']
        if q.shape!=shape or not np.isfinite(q).all() or np.any(q<0) or np.any(q[~fluid]!=0):raise ValueError('Invalid lagged SST viscosity')
        if abs(float(state['sst_time_s'])-time_s)>1e-12:raise ValueError('SST and native clocks differ')
    elif sst_names.intersection(state):raise ValueError('Laminar checkpoint contains unselected SST state')
    use_earsm=identity.get('control',{}).get('turbulence_model') in ('EARSMko2005','EARSMko2005a')
    if use_earsm:
        if not use_sst or 'tau_ex_m2_s2' not in state:raise ValueError('EARSM scalar/tensor checkpoint missing')
        tau=state['tau_ex_m2_s2']
        if tau.shape!=(*shape,3,3) or not np.isfinite(tau).all() or np.any(tau[~fluid]!=0):raise ValueError('Invalid EARSM tensor storage')
        scale=max(float(np.max(abs(tau))),1e-30)
        if np.max(abs(tau-np.swapaxes(tau,-1,-2)))>1e-12*scale or np.max(abs(np.trace(tau,axis1=-2,axis2=-1)))>1e-12*scale:raise ValueError('Invalid EARSM deviatoric symmetry')
    elif 'tau_ex_m2_s2' in state:raise ValueError('Unselected EARSM tensor in checkpoint')
    raw=(case/'fan_density_restart.bin').read_bytes()
    if raw[:8]!=b'FANDEN01' or len(raw)!=48+8*nc or struct.unpack_from('<3q',raw,8)!=shape:raise ValueError('Native density checkpoint differs')
    density_time,reference=struct.unpack_from('<2d',raw,32)
    native_rho=np.frombuffer(raw,dtype='<f8',offset=48).reshape(shape,order='F')*reference
    if reference!=spec['fluid']['rho_kg_m3'] or np.max(abs(native_rho-rho))>1e-13:raise ValueError('Full native/thermal density differs')
    raw=(case/'fan_cut_geometry_restart.bin').read_bytes()
    if raw[:8]!=b'FANCUT01' or len(raw)!=40+8*nc or struct.unpack_from('<3q',raw,8)!=shape:raise ValueError('Accepted moving geometry checkpoint differs')
    geometry_time=struct.unpack_from('<d',raw,32)[0];alpha=np.frombuffer(raw,dtype='<f8',offset=40).reshape(shape,order='F')
    if not np.isfinite(alpha).all() or np.max(abs(alpha-volume[0]/cell_volume))>1e-13:raise ValueError('Native accepted fluid volume differs')
    raw=(case/'fan_average_restart.bin').read_bytes()
    nface=sum(int(np.prod([shape[d]+(d==axis) for d in range(3)])) for axis in range(3))
    if raw[:8]!=b'FANSUM01' or len(raw)!=48+8*(nface+2*nc) or struct.unpack_from('<3q',raw,8)!=shape:raise ValueError('Native averaging checkpoint differs')
    average_time,weight=struct.unpack_from('<2d',raw,32)
    if not np.isfinite(np.frombuffer(raw,dtype='<f8',offset=32)).all() or weight<0:raise ValueError('Invalid averaging state')
    raw=(case/'fan_coupling_runtime.bin').read_bytes()
    if raw[:8]!=b'FANRT001' or len(raw)!=64+4*nc or struct.unpack_from('<3q',raw,8)!=shape:raise ValueError('Native time/geometry runtime differs')
    runtime_time,dt,dtt,native_step=struct.unpack_from('<3dq',raw,32);fluid_history=np.frombuffer(raw,dtype='<i4',offset=64)
    _,native_dt=_flow_clock(flow_file)
    if not np.isfinite([dt,dtt]).all() or min(dt,dtt)<=0 or abs(dt-native_dt)>1e-12 or native_step<0 or np.any((fluid_history!=0)&(fluid_history!=1)):
        raise ValueError('Invalid adaptive native time/history')
    if max(abs(q-time_s) for q in [float(state['time_s']),density_time,geometry_time,average_time,runtime_time])>1e-12:
        raise ValueError('Native/phase/density/heat clocks differ')
    if time_s<spec['rotor']['ramp_s']:raise ValueError('Ramp geometry restart is not implemented')
    expected_phase=spec['rotor']['rpm']*2*np.pi/60*(time_s-.5*spec['rotor']['ramp_s'])
    if not np.isfinite(phase) or abs(phase-expected_phase)>1e-10:raise ValueError('Rotor and thermal phases differ')
    mask=volume[0]>0;eos=0.
    if identity['feedback']:eos=float(np.max(abs(rho[mask]-reference*spec['fluid']['inlet_temperature_K']/temperature[0,mask])))
    elif np.max(abs(rho-reference))>1e-13:raise ValueError('Feedback-disabled density is not constant')
    if eos>1e-9:raise ValueError('Moving checkpoint EOS is unconverged')
    return dict(time_s=time_s,step=step,rotor_angle_rad=phase,native_step=native_step,EOS_residual_kg_m3=eos,moving_SST=use_sst and not use_earsm,moving_EARSM=use_earsm),state


def archive_checkpoint(run,step):
    run=Path(run).resolve();flows=list((run/'case').glob('fld[0-9]*'))
    if not flows:raise ValueError('Accepted native flow checkpoint missing')
    flow=max(flows,key=lambda q:_flow_clock(q)[0]);audit,_=check_components(run,flow)
    if audit['step']!=step:raise ValueError('Moving checkpoint step differs')
    parent=run/'checkpoints';parent.mkdir(exist_ok=True);final=parent/f'step_{step:06d}';pending=parent/f'.step_{step:06d}.pending'
    if final.exists() or pending.exists():raise FileExistsError('Never overwrite an accepted or pending checkpoint')
    (pending/'case').mkdir(parents=True)
    for name in ROOT_FILES:shutil.copy2(run/name,pending/name)
    for name in [*CASE_INPUTS,*NATIVE]:shutil.copy2(run/'case'/name,pending/'case'/name)
    shutil.copy2(flow,pending/'case/state.fld');project=Path(__file__).resolve().parents[1]
    for name,digest in load(run/'identity.json')['source_sha256'].items():
        rel=PurePosixPath(name)
        if rel.is_absolute() or '..' in rel.parts or ':' in name or sha(project/name)!=digest:raise ValueError('Running source changed before archive: '+name)
        dest=pending/'sources'/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(project/name,dest)
    check_components(pending,pending/'case/state.fld')
    hashes={p.relative_to(pending).as_posix():sha(p) for p in pending.rglob('*') if p.is_file()}
    atomic_json(pending/'checkpoint.json',dict(schema_version=3,full_moving_phases=True,accepted=True,source_run=str(run),files_sha256=hashes,**audit))
    os.replace(pending,final);atomic_json(run/'latest_checkpoint.json',dict(path=str(final),manifest_sha256=sha(final/'checkpoint.json'),**audit))
    return final


def load_checkpoint(path,build,source_hashes,control):
    path=Path(path).resolve();manifest=load(path/'checkpoint.json');identity=load(path/'identity.json')
    if manifest.get('schema_version')!=3 or manifest.get('full_moving_phases') is not True or manifest.get('accepted') is not True:raise ValueError('Not an accepted full moving phase checkpoint')
    expected=set(ROOT_FILES)|{'case/'+n for n in [*CASE_INPUTS,*NATIVE,'state.fld']}|{'sources/'+n for n in identity['source_sha256']}
    if set(manifest.get('files_sha256',{}))!=expected:raise ValueError('Incomplete moving checkpoint manifest')
    for name,digest in manifest['files_sha256'].items():
        rel=PurePosixPath(name)
        if rel.is_absolute() or '..' in rel.parts or ':' in name or sha(path/name)!=digest:raise ValueError('Moving checkpoint integrity differs: '+name)
    metadata=load(Path(build)/'live_provenance.json')
    if sha(Path(build)/'fan_live.dll')!=metadata['dll_sha256'] or identity['native_build']['dll_sha256']!=metadata['dll_sha256']:raise ValueError('Moving checkpoint native build differs')
    if identity['source_sha256']!=source_hashes:raise ValueError('Moving checkpoint implementation differs')
    if identity.get('control')!=control:raise ValueError('Moving checkpoint controls differ')
    audit,state=check_components(path,path/'case/state.fld')
    if abs(audit['time_s']-manifest['time_s'])>1e-12 or audit['step']!=manifest['step']:raise ValueError('Moving manifest clock differs')
    return path,audit,state
