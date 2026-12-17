"""Consistent two-stream pressure/enthalpy flux diagnostics from saved fields."""
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from .gyroid_exchanger import WATER


def pressure_metrics(g,phase,data,station_offset_m=.002):
    local_centres=g.phase_centroids[phase].copy();areas=g.faces[0][phase];aperture_points=g.face_centroids[0][phase].copy()
    if phase==2:
        local_centres=local_centres[::-1].copy();local_centres[...,0]=g.edges[0][-1]-local_centres[...,0]
        areas=areas[::-1].copy();aperture_points=aperture_points[::-1].copy();aperture_points[...,0]=g.edges[0][-1]-aperture_points[...,0]
    pressure=data['pressure_Pa'];flow=data['volume_flux_0'];velocity=[data['velocity_'+str(i)] for i in range(3)];interpolators=[]
    for axis,v in enumerate(velocity):
        coords=g.centres.copy();coords[axis]=g.edges[axis];interpolators.append(RegularGridInterpolator(coords,v,bounds_error=True))
    stations=[]
    for face in (round(station_offset_m/g.h),g.shape[0]-round(station_offset_m/g.h)):
        keep=areas[face]>0;points=aperture_points[face][keep];q=flow[face][keep];xl=local_centres[face-1,...,0][keep];xr=local_centres[face,...,0][keep]
        if 'pressure_defined' in data:
            valid=data['pressure_defined'][face-1][keep]&data['pressure_defined'][face][keep]
            if np.any((~valid)&(q!=0)):raise ValueError('Pressure station intersects an unresolved pressure cell carrying flux')
        if np.any(xr<=xl):raise ValueError('Invalid pressure centroid distances')
        pf=(pressure[face-1][keep]*(xr-points[:,0])+pressure[face][keep]*(points[:,0]-xl))/(xr-xl)
        vel=np.column_stack([fn(points) for fn in interpolators]);kinetic=.5*WATER['rho_kg_m3']*np.sum(vel**2,axis=1)
        net=float(q.sum())
        if net<=0:raise ValueError('Nonpositive station throughflow')
        stations.append(dict(local_x_m=float(g.edges[0][face]),volume_flow_m3_s=net,
            static_pressure_flux_average_Pa=float(np.sum(pf*q)/net),kinetic_pressure_flux_average_Pa=float(np.sum(kinetic*q)/net),
            total_pressure_flux_average_Pa=float(np.sum((pf+kinetic)*q)/net),reverse_flow_fraction=float(-q[q<0].sum()/net)))
    if abs(stations[0]['volume_flow_m3_s']/stations[1]['volume_flow_m3_s']-1)>1e-8:raise ValueError('Station flux mismatch')
    drop=stations[0]['total_pressure_flux_average_Pa']-stations[1]['total_pressure_flux_average_Pa']
    static=stations[0]['static_pressure_flux_average_Pa']-stations[1]['static_pressure_flux_average_Pa']
    return dict(stations=stations,total_pressure_drop_Pa=drop,static_pressure_drop_Pa=static,
        hydraulic_power_W=drop*stations[0]['volume_flow_m3_s'],positive_loss=bool(drop>0),
        scope='Signed flux-weighted p+rho|u|^2/2 between internal stations 2 mm from each port; excludes remaining extensions, external manifolds and pump efficiency')


def performance(g,checkpoints,result):
    streams={name:pressure_metrics(g,phase,checkpoints[name]) for phase,name in ((1,'hot'),(2,'cold'))}
    power=sum(s['hydraulic_power_W'] for s in streams.values());dp=sum(s['total_pressure_drop_Pa'] for s in streams.values())
    if power<=0 or not all(s['positive_loss'] for s in streams.values()):raise ValueError('Nonpositive pressure loss')
    return dict(streams=streams,heat_W=result['heat_transfer_W'],effectiveness=result['effectiveness'],hydraulic_power_W=power,
        core_heat_density_W_cm3=result['heat_transfer_W']/(g.core_periods*.008*.008**2*1e6),
        sum_total_pressure_drop_Pa=dp,heat_per_pressure_W_Pa=result['heat_transfer_W']/dp,heat_per_hydraulic_power=result['heat_transfer_W']/power,
        accuracy_scope='Preliminary discrete-model comparison; square-duct pressure gradient error about10% at24 cells across. Require fine-grid ranking before design selection.',
        efficiency_scope='Heat moved per ideal fluid pumping work, not thermodynamic efficiency or electrical pump COP')
