"""Exact face-aligned cold-plate measures; no level-set zero-simplex ambiguity."""
import numpy as np


def build(g):
    h=g.h
    for distance in (.001,.003,.004,.005,.007,.035,.039):
        if abs(distance/h-round(distance/h))>1e-10:
            raise ValueError('Reference plate material planes must align with Cartesian cells')
    water=g.analytic(g.cell_centres)[0]>0
    g.volume=np.stack([~water,water,np.zeros(g.shape,dtype=bool)]).astype(float)*h**3
    g.phase_centroids=np.broadcast_to(g.cell_centres,(3,*g.shape,3)).copy()
    ids=np.arange(water.size).reshape(g.shape);patches=[];g.faces=[];g.face_centroids=[]
    for axis in range(3):
        shape=list(g.shape);shape[axis]+=1
        coords=g.centres.copy();coords[axis]=g.edges[axis]
        centres=np.stack(np.meshgrid(*coords,indexing='ij'),axis=-1)
        a=[slice(None)]*3;b=a.copy();a[axis]=slice(None,-1);b[axis]=slice(1,None)
        lo=water[tuple(a)];hi=water[tuple(b)]
        area=np.zeros((3,*shape));inside=[slice(None)]*3;inside[axis]=slice(1,-1)
        area[(1,*inside)]=(lo&hi)*h*h
        area[(0,*inside)]=(~lo&~hi)*h*h
        for cell_index,face_index in [(0,0),(-1,-1)]:
            cell=[slice(None)]*3;face=cell.copy();cell[axis]=cell_index;face[axis]=face_index
            area[(1,*face)]=water[tuple(cell)]*h*h
            area[(0,*face)]=(~water[tuple(cell)])*h*h
        g.faces.append(area);g.face_centroids.append(np.broadcast_to(centres,(3,*shape,3)).copy())
        changed=lo!=hi;point=centres[tuple(inside)][changed]
        low_id=ids[tuple(a)][changed];high_id=ids[tuple(b)][changed]
        high_water=hi[changed]
        fluid=np.where(high_water,high_id,low_id);solid=np.where(high_water,low_id,high_id)
        normal=np.zeros((len(point),3));normal[:,axis]=np.where(high_water,1.,-1.)
        tangents=[v for v in range(3) if v!=axis]
        offsets=np.zeros((4,3));offsets[:,tangents]=np.array([[-1,-1],[1,-1],[1,1],[-1,1]])*h/2
        vertices=point[:,None,:]+offsets
        for triangle in ([0,1,2],[0,2,3]):
            tri=vertices[:,triangle,:]
            patches.append(dict(phase=np.ones(len(point),dtype=int),fluid=fluid,solid=solid,
                area=np.full(len(point),h*h/2),point=tri.mean(axis=1),normal=normal,triangles=tri))
    g.patches={key:np.concatenate([v[key] for v in patches]) for key in patches[0]}
    volume=float(g.volume[1].sum());area=float(g.patches['area'].sum())
    if abs(volume/3.92e-6-1)>1e-12 or abs(area/.004584-1)>1e-12:
        raise ValueError('Exact rectangular plate differs from analytic volume/interface area')
    g.audit=dict(kind=g.kind,cells=water.size,shape=list(g.shape),spacing_m=h,design={'pitch_mm':g.pitch*1000},
        phase_volume_m3=g.volume.sum(axis=(1,2,3)).tolist(),partition_error_m3=0.,interface_area_m2=[area,0.],
        outer_surface='Adiabatic rectangular solid envelope',cold_plate_layout='rectangular_headers',
        scope='Exact face-aligned material cells and wall faces; analytic dimensions, no curved cut approximation',
        cold_plate_geometry_mm=dict(base_thickness=3,water_height=4,fin_height=4,fin_width=2,fins=9,fin_length=30,header_length=5,port_width=38,heater_footprint=[20,20]),
        port_scope='Full-width rectangular ports / ideal external distributors; separate reference geometry, fittings excluded')
    return g
