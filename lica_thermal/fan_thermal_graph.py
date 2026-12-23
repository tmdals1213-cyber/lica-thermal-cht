"""Geometry-derived, conservative thermal exchange on the full fan phase map.

Each material has one cell-average temperature. Same-material Cartesian faces
use FV conduction; embedded solid/fluid patches use a first-order volume-fraction
normal-distance closure. This resolves advection on the grid, but does not claim
sharp thermal-IBM accuracy or distinguish disconnected fluid pieces in one cell.
No empirical convection coefficient is imposed. Solid-solid contact resistance
must be supplied explicitly, including zero for ideal contact.
"""
from itertools import product
import numpy as np
from .moving_volume import HalfspaceCut
from .fan_cut_geometry import native_blade_boxes, _disk_rectangle


def _cell_index(edges,point):
    index=tuple(int(np.searchsorted(e,x,side='right')-1) for e,x in zip(edges,point))
    if any(i<0 or i>=len(e)-1 for i,e in zip(index,edges)):return None
    return index


def _box_patches(edges,box):
    c,r,h=box['centre'],box['axes'],box['half_widths'];tolerance=2e-13*max(np.ptp(e) for e in edges)
    for axis,side in product(range(3),[-1.,1.]):
        tangents=[d for d in range(3) if d!=axis];basis=r[:,tangents];normal=side*r[:,axis];centre=c+side*h[axis]*r[:,axis]
        vertices=centre+np.array(list(product([-1.,1.],repeat=2)))*h[tangents]@basis.T
        lower,upper=vertices.min(axis=0),vertices.max(axis=0)
        # A plane on a Cartesian face belongs to the solid-side cell only.
        epsilon=min(np.min(np.diff(e)) for e in edges)*1e-7
        starts=[max(0,np.searchsorted(e,lo-epsilon)-1) for e,lo in zip(edges,lower)]
        stops=[min(len(e)-1,np.searchsorted(e,hi+epsilon)+1) for e,hi in zip(edges,upper)]
        a=np.r_[basis,-basis];keep=np.linalg.norm(a,axis=1)>1e-12
        cut=HalfspaceCut(np.r_[a[keep],np.eye(2),-np.eye(2)],tolerance)
        for idx in product(*[range(lo,hi) for lo,hi in zip(starts,stops)]):
            lo=np.array([edges[d][idx[d]] for d in range(3)])-centre;hi=np.array([edges[d][idx[d]+1] for d in range(3)])-centre
            bound=np.r_[hi,-lo]
            if np.any(bound[~keep]<-tolerance):continue
            area,mid=cut.measure(np.r_[bound[keep],h[tangents],h[tangents]])
            if area<=0:continue
            point=centre+basis@mid
            if _cell_index(edges,point-epsilon*normal)!=idx:continue
            yield idx,area,point,normal


def _circle_arcs(radius,ylo,yhi,zlo,zhi):
    points=[0.,.5*np.pi,np.pi,1.5*np.pi,2*np.pi]
    for y in [ylo,yhi]:
        if abs(y)<radius:
            a=np.arccos(y/radius);points.extend([a,2*np.pi-a])
    for z in [zlo,zhi]:
        if abs(z)<radius:
            a=np.arcsin(z/radius);points.extend([a%(2*np.pi),(np.pi-a)%(2*np.pi)])
    points=sorted(set(points))
    for a,b in zip(points[:-1],points[1:]):
        mid=.5*(a+b);y,z=radius*np.cos(mid),radius*np.sin(mid)
        if ylo<=y<=yhi and zlo<=z<=zhi and b>a:yield a,b


def _cylinder_patches(edges,radius,lower_x,upper_x,*,exterior=False):
    epsilon=min(np.min(np.diff(e)) for e in edges)*1e-7
    xlo=np.maximum(edges[0][:-1],lower_x);xhi=np.minimum(edges[0][1:],upper_x)
    for j,k in product(range(len(edges[1])-1),range(len(edges[2])-1)):
        arcs=list(_circle_arcs(radius,edges[1][j],edges[1][j+1],edges[2][k],edges[2][k+1]))
        for i in np.flatnonzero(xhi>xlo):
            for a,b in arcs:
                mid=.5*(a+b);radial=np.array([0.,np.cos(mid),np.sin(mid)]);normal=(-1 if exterior else 1)*radial
                point=np.array([.5*(xlo[i]+xhi[i]),radius*np.cos(mid),radius*np.sin(mid)])
                cell=_cell_index(edges,point-epsilon*normal)
                yield cell,(xhi[i]-xlo[i])*radius*(b-a),point,normal
        if exterior:continue
        area,my,mz=_disk_rectangle(radius,edges[1][j],edges[1][j+1],edges[2][k],edges[2][k+1])
        if area<=0:continue
        for x,side in [(lower_x,-1.),(upper_x,1.)]:
            point=np.array([x,my/area,mz/area]);normal=np.array([side,0.,0.]);cell=_cell_index(edges,point-epsilon*normal)
            yield cell,area,point,normal


def assemble_fan_thermal_graph(geometry,state,angle_rad,*,contacts,phase_conductivity=None):
    """Return paired (node_i,node_j,G_W_K), per-node source and diagnostics.

    Embedded normal distances are alpha_phase * cell_support(normal) / 2.
    For a planar aligned cut this is the centroid distance of each layer.
    On oblique/curved/multiple-interface cells it is an explicit coarse FV
    closure; preserving energy does not establish local heat-flux accuracy.
    """
    spec=geometry.spec;edges=geometry.edges;shape=geometry.shape;volume=state['volume_m3'];count=len(volume);cells=int(np.prod(shape))
    ids=np.arange(count*cells).reshape(volume.shape);rho=np.array([spec['fluid']['rho_kg_m3']]+[spec['thermal']['solid_rho_kg_m3']]*(count-1))
    cp=np.array([spec['fluid']['cp_J_kgK']]+[spec['thermal']['solid_cp_J_kgK']]*(count-1));conductivity=np.array([spec['fluid']['k_W_mK']]+[spec['thermal']['solid_k_W_mK']]*(count-1))
    field=None
    if phase_conductivity is not None:
        field=np.asarray(phase_conductivity,dtype=float)
        if field.shape!=volume.shape or not np.isfinite(field[volume>0]).all() or np.any(field[volume>0]<=0):
            raise ValueError('Positive finite conductivity per occupied material cell required')
    walls={k:[] for k in ['cell','area_m2','point_m','normal','distance_m','solid_phase','velocity_m_s','solid_node','G_s_W_K','G_f_W_K']}
    if np.any(conductivity<=0):raise ValueError('Positive phase conductivities required')
    fractional=volume/geometry.cell_volume;rows=[];cols=[];values=[];surface_area={name:0. for name in geometry.names};patch_count=0;cross_pairs={};interface_node_indices=[]
    for d,areas in enumerate(state['phase_face_area_m2']):
        lo=[slice(None)]*4;hi=lo.copy();face=lo.copy();lo[d+1]=slice(None,-1);hi[d+1]=slice(1,None);face[d+1]=slice(1,-1)
        i,j=ids[tuple(lo)],ids[tuple(hi)];allowed=(volume[tuple(lo)]>0)&(volume[tuple(hi)]>0)
        distance=.5*(geometry.widths[d][:-1]+geometry.widths[d][1:]);dims=[1,1,1,1];dims[d+1]=len(distance)
        g=areas[tuple(face)]*conductivity[:,None,None,None]/distance.reshape(dims)
        if field is not None:
            left=tuple(lo);right=tuple(hi);ha=[1]*4;ha[d+1]=len(geometry.widths[d])-1
            dl=.5*geometry.widths[d][:-1].reshape(ha);dr=.5*geometry.widths[d][1:].reshape(ha)
            g=np.zeros_like(g);resistance=dl/np.where(volume[left]>0,field[left],1.)+dr/np.where(volume[right]>0,field[right],1.)
            uniform=(field[left]==conductivity[:,None,None,None])&(field[right]==conductivity[:,None,None,None])
            candidate=areas[tuple(face)]/resistance
            legacy=areas[tuple(face)]*conductivity[:,None,None,None]/distance.reshape(dims)
            g[allowed]=np.where(uniform,legacy,candidate)[allowed]
        allowed&=g>0
        rows.append(i[allowed]);cols.append(j[allowed]);values.append(g[allowed])
    rotor_boxes=native_blade_boxes(spec,angle_rad);epsilon=min(np.min(h) for h in geometry.widths)*1e-7
    stationary=[]
    for box in geometry.boxes:
        lo=np.asarray(box['lower_mm'])*.001;hi=np.asarray(box['upper_mm'])*.001
        stationary.append(dict(centre=.5*(lo+hi),axes=np.eye(3),half_widths=.5*(hi-lo)))
    def material_at(point):
        if np.hypot(point[1],point[2])>=spec['geometry']['casing_radius_mm']*.001:return 1
        for b,box in enumerate(stationary):
            if np.all(abs(point-box['centre'])<=box['half_widths']):return 3+b
        rotor=spec['rotor']
        if abs(point[0]+.06286)<=rotor['hub_half_length_mm']*.001 and np.hypot(point[1],point[2])<=rotor['hub_radius_mm']*.001:return 2
        for box in rotor_boxes:
            if np.all(abs(box['axes'].T@(point-box['centre']))<=box['half_widths']):return 2
        return 0
    def add_surface(phase,patches):
        nonlocal patch_count
        for cell,area,point,normal in patches:
            if cell is None:raise ValueError('A native solid surface leaves the thermal domain')
            other_point=point+epsilon*normal;other_cell=_cell_index(edges,other_point)
            if other_cell is None:continue # specified adiabatic outer solid boundary
            other=material_at(other_point)
            if other==phase:raise ValueError('Surface patch did not reach the neighboring material')
            surface_area[geometry.names[phase]]+=float(area)
            if other>0 and phase>other:continue # paired solid-solid contact counted once
            ii=(phase,)+cell;jj=(other,)+other_cell
            if volume[ii]<=0 or volume[jj]<=0:raise ValueError('Surface patch connects an absent phase')
            resistance=0.
            if other>0:
                key=tuple(sorted([geometry.names[phase],geometry.names[other]]))
                if key not in contacts:raise ValueError('Explicit solid contact resistance required: '+str(key))
                resistance=float(contacts[key])
                if not np.isfinite(resistance) or resistance<0:raise ValueError('Invalid solid contact resistance')
            h0=np.array([geometry.widths[d][cell[d]] for d in range(3)]);h1=np.array([geometry.widths[d][other_cell[d]] for d in range(3)])
            l0=.5*fractional[ii]*(abs(normal)@h0);l1=.5*fractional[jj]*(abs(normal)@h1)
            k0=conductivity[phase] if field is None else field[ii]
            k1=conductivity[other] if field is None else field[jj]
            if other==0 and field is not None:
                # Turbulent conductivity vanishes at the solid wall; harmonic
                # interpolation to its molecular value is explicit here.
                k1=2*k1*conductivity[0]/(k1+conductivity[0])
            g=area/(l0/k0+l1/k1+resistance)
            if other==0:
                if l1<=0:raise ValueError('Occupied cut fluid needs positive wall distance')
                velocity=np.zeros(3)
                if phase==2:velocity=np.cross([spec['rotor']['rpm']*2*np.pi/60,0.,0.],point-np.array([-.06286,0.,0.]))
                for key,value in zip(walls,[np.ravel_multi_index(other_cell,shape),area,point,normal,l1,phase,velocity,ids[ii],area*k0/l0,area*k1/l1]):walls[key].append(value)
            i,j=int(ids[ii]),int(ids[jj]);key=(min(i,j),max(i,j));cross_pairs[key]=cross_pairs.get(key,0.)+float(g);patch_count+=1
            interface_node_indices.extend([i,j])
    casing=spec['geometry']['casing_radius_mm']*.001
    add_surface(1,_cylinder_patches(edges,casing,edges[0][0],edges[0][-1],exterior=True))
    for box in rotor_boxes:add_surface(2,_box_patches(edges,box))
    rotor=spec['rotor'];hub_half=rotor['hub_half_length_mm']*.001
    add_surface(2,_cylinder_patches(edges,rotor['hub_radius_mm']*.001,-.06286-hub_half,-.06286+hub_half))
    for number,box in enumerate(stationary):add_surface(3+number,_box_patches(edges,box))
    if cross_pairs:
        rows.append(np.fromiter((i for i,j in cross_pairs),dtype=np.int64));cols.append(np.fromiter((j for i,j in cross_pairs),dtype=np.int64));values.append(np.fromiter(cross_pairs.values(),dtype=float))
    i,j,g=np.concatenate(rows),np.concatenate(cols),np.concatenate(values)
    source=np.zeros_like(volume);base=geometry.names.index('base');source[base]=spec['thermal']['base_power_W']*volume[base]/volume[base].sum()
    if not np.isfinite(g).all() or g.min()<0:raise RuntimeError('Invalid geometry-derived conductance')
    walls={key:np.asarray(value,dtype=np.int64 if key in ["cell","solid_phase","solid_node"] else float) for key,value in walls.items()}
    return dict(exchange=(i,j,g),power_W=source,rho_kg_m3=rho,cp_J_kgK=cp,fluid_walls=walls,
                audit=dict(spatial_conductivity=field is not None,fluid_wall_patch_count=len(walls['cell']),phase_names=geometry.names,conduction_edges=len(g),embedded_and_contact_patch_count=patch_count,unique_interface_node_pairs=len(cross_pairs),interface_surface_area_m2=surface_area,source_power_W=float(source.sum()),
                           closure='One temperature per material per cell; harmonic face conduction and geometric volume-fraction normal distance at embedded patches. First-order, not a sharp thermal IBM or an accuracy certificate; no empirical convection coefficient.'))
