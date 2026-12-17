"""Read actual rotating-IBM observations and prepare the fixed thermal region."""
from pathlib import Path
import json,struct
import numpy as np
from .model import build


def load(path):return json.loads(Path(path).read_text(encoding='utf-8'))


def analytic_fluid_mask(spec,edges,time_s):
    """Centre classification for inspecting the analytic native-IBM case.

    This plotting/audit mask does not replace original staggered IBM stencils.
    """
    centres=[.5*(a[:-1]+a[1:])*1000 for a in edges]
    x,y,z=np.meshgrid(*centres,indexing='ij');r=spec['rotor'];g=spec['geometry']
    omega=r['rpm']*2*np.pi/60; ramp=r['ramp_s'];t=max(0.,time_s)
    angle=omega*.5*(t-ramp/np.pi*np.sin(np.pi*t/ramp)) if t<ramp else omega*(t-.5*ramp)
    yr=np.cos(angle)*y+np.sin(angle)*z;zr=-np.sin(angle)*y+np.cos(angle)*z
    xx=x+62.86;radius=np.hypot(y,z)
    solid=(radius>=g['casing_radius_mm'])|((abs(xx)<=r['hub_half_length_mm'])&(radius<=r['hub_radius_mm']))
    beta=np.deg2rad(r['pitch_deg'])
    for n in range(r['blades']):
        a=2*np.pi*n/r['blades'];rad=yr*np.cos(a)+zr*np.sin(a);tan=-yr*np.sin(a)+zr*np.cos(a)
        chord=tan*np.cos(beta)+xx*np.sin(beta);normal=xx*np.cos(beta)-tan*np.sin(beta)
        solid|=(rad>=r['hub_radius_mm'])&(rad<=r['tip_radius_mm'])&(abs(chord)<=r['chord_mm']/2)&(abs(normal)<=r['thickness_mm']/2)
    for b in g['heatsink_boxes_mm']:
        inside=np.ones(solid.shape,dtype=bool)
        for v,lo,hi in zip([x,y,z],b['lower_mm'],b['upper_mm']):inside&=(v>=lo)&(v<=hi)
        solid|=inside
    return ~solid


def read_snapshot(run,field):
    """Actual saved native faces; use only for explicitly labeled startup checks."""
    run=Path(run);spec=load(run/'input.json');records=[]
    with Path(field).open('rb') as stream:
        while marker:=stream.read(4):
            size,=struct.unpack('<i',marker);data=stream.read(size)
            if len(data)!=size or stream.read(4)!=marker:raise ValueError('Incomplete native field record')
            records.append(data)
    nx,ny,nz,re=struct.unpack('<3qd',records[0]);shape=tuple(spec['mesh']['cells'])
    if (nx-1,ny-1,nz-1)!=shape or len(records)!=8:raise ValueError('Native field shape/layout mismatch')
    history,step,clock,dt=struct.unpack('<2q2d',records[1]);rotor=spec['rotor']
    speed=abs(rotor['rpm'])*np.pi*rotor['reference_diameter_m']/60.;tref=rotor['reference_diameter_m']/speed
    u=np.frombuffer(records[4],'<f8').reshape((nx,ny+1,nz+1),order='F')[:,1:ny,1:nz]*speed
    v=np.frombuffer(records[5],'<f8').reshape((nx+1,ny,nz+1),order='F')[1:nx,:,1:nz]*speed
    w=np.frombuffer(records[6],'<f8').reshape((nx+1,ny+1,nz),order='F')[1:nx,1:ny,:]*speed
    p=np.frombuffer(records[7],'<f8').reshape(shape,order='F')*spec['fluid']['rho_kg_m3']*speed**2
    if spec['model']!='laminar_commissioning':raise ValueError('Snapshot does not contain turbulence state')
    edges=[np.linspace(a,b,n+1)/1000 for a,b,n in zip(spec['mesh']['lower_mm'],spec['mesh']['upper_mm'],shape)]
    return spec,edges,[u,v,w],p,np.zeros(shape),dict(snapshot_time_s=clock*tref,sample_duration_s=0.,instantaneous_not_mean=True,source_field=str(field))


def read_average(run):
    run=Path(run);spec=load(run/'input.json');shape=tuple(spec['mesh']['cells'])
    raw=(run/'case/fan_average_restart.bin').read_bytes()
    if raw[:8]!=b'FANSUM01' or struct.unpack_from('<3q',raw,8)!=shape:raise ValueError('Invalid fan-average header')
    end,weight=struct.unpack_from('<2d',raw,32)
    if not np.isfinite([end,weight]).all() or weight<=0:raise ValueError('No completed physical-time averaging window')
    shapes=[(shape[0]+1,shape[1],shape[2]),(shape[0],shape[1]+1,shape[2]),(shape[0],shape[1],shape[2]+1),shape,shape]
    sizes=[int(np.prod(s)) for s in shapes]
    values=np.frombuffer(raw,dtype='<f8',offset=48)
    if values.size!=sum(sizes) or not np.isfinite(values).all():raise ValueError('Incomplete/nonfinite fan average')
    split=np.split(values,np.cumsum(sizes)[:-1]);arrays=[a.reshape(s,order='F')/weight for a,s in zip(split,shapes)]
    edges=[np.linspace(a,b,n+1)/1000 for a,b,n in zip(spec['mesh']['lower_mm'],spec['mesh']['upper_mm'],shape)]
    return spec,edges,arrays[:3],arrays[3],arrays[4],dict(sample_end_s=end,sample_duration_s=weight,sample_start_s=end-weight)


def fixed_model(spec,edges,crop_x=-.053):
    """Thermal region starts downstream of every swept rotor location.

    The unheated upstream fan is outside the thermal subdomain. All incoming
    thermal faces use the specified supply temperature; no rotor thermal storage
    or rotating-temperature remap is claimed by this first integration stage.
    """
    start=int(np.searchsorted(edges[0],crop_x));thermal_edges=[edges[0][start:],edges[1],edges[2]]
    if len(thermal_edges[0])<5:raise ValueError('Thermal crop leaves too few cells')
    if thermal_edges[0][0]<-.058:raise ValueError('Thermal crop overlaps the swept fan region')
    f=spec['fluid'];t=spec['thermal'];tin=f['inlet_temperature_K']
    solids={k:t[v] for k,v in [('rho_kg_m3','solid_rho_kg_m3'),('cp_J_kgK','solid_cp_J_kgK'),('k_W_mK','solid_k_W_mK')]}
    materials={'fluid':dict(phase='fluid',rho_kg_m3=f['rho_kg_m3'],cp_J_kgK=f['cp_J_kgK'],k_W_mK=f['k_W_mK'],initial_K=tin),
               'casing':dict(phase='solid',**solids,initial_K=tin)}
    bodies=[dict(name='casing',material='casing',geometry=dict(type='cylinder_exterior',axis=0,centre_m=[0,0,0],
        radius_m=spec['geometry']['casing_radius_mm']/1000,lower_m=thermal_edges[0][0],upper_m=thermal_edges[0][-1]+1e-12))]
    contacts=[]
    for b in spec['geometry']['heatsink_boxes_mm']:
        name=b['name'];lo=np.asarray(b['lower_mm'])/1000;hi=np.asarray(b['upper_mm'])/1000
        if lo[0]<thermal_edges[0][0] or hi[0]>thermal_edges[0][-1]:raise ValueError('Thermal crop cuts a heatsink body')
        material=dict(phase='solid',**solids,initial_K=tin)
        materials[name]=material;bodies.append(dict(name=name,material=name,geometry=dict(type='box',lower_m=lo.tolist(),upper_m=hi.tolist())))
        if name!='base':contacts.append(dict(bodies=['base',name],resistance_m2K_W=0.))
    boundaries={a+s:{'type':'adiabatic'} for a in 'xyz' for s in ('min','max')}
    boundaries.update(xmin=dict(type='advective',inflow_K=tin),xmax=dict(type='advective',inflow_K=tin))
    thermal=dict(schema_version=1,units='SI',name=spec['name']+' fixed thermal region',mesh=dict(edges_m=[e.tolist() for e in thermal_edges]),
        background=dict(name='fluid',material='fluid'),bodies=bodies,materials=materials,contacts=contacts,boundaries=boundaries)
    m=build(thermal);base_volume=m.audit['body_volumes_m3']['base']
    thermal['materials']['base']['heat_source_W_m3']=t['base_power_W']/base_volume
    return build(thermal),start


def joined_history(run,seen=None):
    run=Path(run).resolve();seen=set() if seen is None else seen
    if run in seen:raise ValueError('Cyclic fan restart lineage')
    seen.add(run);h=np.atleast_1d(np.genfromtxt(run/'case/fan_history.csv',delimiter=',',names=True))
    previous=load(run/'run_identity.json').get('resume')
    if previous:
        old=joined_history(previous,seen)
        if len(old) and len(h) and h['time_s'][0]<=old['time_s'][-1]:raise ValueError('Overlapping fan history times')
        h=np.concatenate([old,h])
    return h


def cycle_statistics(run):
    run=Path(run);spec=load(run/'input.json');h=joined_history(run)
    period=60/abs(spec['rotor']['rpm']);phase=np.floor(abs(h['angle_rad'])/(2*np.pi)).astype(int)
    rows=[]
    dt=np.diff(np.r_[0.,h['time_s']]);min_samples=5
    for n in np.unique(phase):
        chosen=(phase==n)&(h['time_s']>=spec['rotor']['ramp_s'])
        # Only fully sampled rotations, allowing <= two time steps of edge rounding.
        duration=dt[chosen].sum()
        if chosen.sum()<min_samples or duration<period-2*dt.max():continue
        qin=float(np.average(h['Q_inlet_m3_s'][chosen],weights=dt[chosen]));qout=float(np.average(h['Q_outlet_m3_s'][chosen],weights=dt[chosen]))
        rows.append(dict(rotation=int(n),duration_s=float(duration),inlet_m3_s=qin,outlet_m3_s=qout,
            boundary_flux_mismatch=abs(qin-qout)/max(abs(qin),abs(qout),1e-30)))
    change=max(abs(rows[-1]['outlet_m3_s']-r['outlet_m3_s'])/max(abs(rows[-1]['outlet_m3_s']),1e-30) for r in rows[-3:-1]) if len(rows)>=3 else None
    return dict(rotations=rows,last_three_rotation_relative_flow_change=change,
        periodic_flow_gate_passed=bool(change is not None and change<.02 and max(r['boundary_flux_mismatch'] for r in rows[-3:])<.01),
        scope='Integrated flow-rate repeatability only; not a full-field phase periodicity, turbulent statistics or accuracy certificate')


def static_pressure_stations(spec,edges,pressure):
    """Area-mean native static pressure at fixed unobstructed diagnostic planes."""
    xc=.5*(edges[0][:-1]+edges[0][1:]);yc=.5*(edges[1][:-1]+edges[1][1:]);zc=.5*(edges[2][:-1]+edges[2][1:])
    y,z=np.meshgrid(yc,zc,indexing='ij');mask=np.hypot(y,z)<spec['geometry']['casing_radius_mm']/1000
    area=np.diff(edges[1])[:,None]*np.diff(edges[2])[None,:];stations={}
    for name,target in [('fan_upstream',-.074),('fan_downstream',-.053),('sink_upstream',-.047),('sink_downstream',-.008)]:
        i=int(np.argmin(abs(xc-target)));stations[name]=dict(x_m=float(xc[i]),pressure_Pa=float(np.sum(pressure[i]*area*mask)/np.sum(area*mask)))
    return dict(stations=stations,fan_static_pressure_rise_Pa=stations['fan_downstream']['pressure_Pa']-stations['fan_upstream']['pressure_Pa'],
        sink_static_pressure_drop_Pa=stations['sink_upstream']['pressure_Pa']-stations['sink_downstream']['pressure_Pa'],
        scope='Area-mean static-pressure differences at stated planes, including intervening duct/development; not isolated component total-pressure loss or a measured fan curve')
