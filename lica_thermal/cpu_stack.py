"""3D silicon / copper spreader / TIM conduction, joined to native-flow CHT.

Ideal material contact (R''=0); finite material thickness/conductivity retained.
Structured solid submeshes resolve thin layers without refining the water grid.
Example geometry/properties, not an identified CPU package or calibrated device.
"""
import numpy as np
from scipy.sparse import block_diag,coo_matrix
from .gyroid_cut_cht import solve as base_energy
from .thermal_linear import solve_iterative,isolated_null_equations
from .gyroid_exchanger import WATER

LAYERS=[dict(name='silicon',width_mm=20.,thickness_mm=.5,ny=2,k_W_mK=130.,heated=True),
        dict(name='spreader',width_mm=28.,thickness_mm=1.,ny=4,k_W_mK=390.,heated=False),
        dict(name='tim',width_mm=28.,thickness_mm=.1,ny=2,k_W_mK=5.,heated=False)]


def stack_grid(g,layers=None):
    specs=LAYERS if layers is None else layers
    bottom=-sum(v['thickness_mm'] for v in specs)*.001;grids=[];offset=0
    for spec in specs:
        width=spec['width_mm']*.001;dy=spec['thickness_mm']*.001/spec['ny'];k=spec['k_W_mK']
        if min(width,dy,k)<=0:raise ValueError('Invalid layer dimensions or conductivity')
        lower=(.04-width)/2;upper=(.04+width)/2
        ix=np.flatnonzero((g.centres[0]>lower)&(g.centres[0]<upper))
        iz=np.flatnonzero((g.centres[2]>lower)&(g.centres[2]<upper))
        if abs(len(ix)*g.h-width)>1e-12 or abs(len(iz)*g.h-width)>1e-12:
            raise ValueError('Lateral package boundaries must align with the plate grid')
        shape=(len(ix),spec['ny'],len(iz));size=int(np.prod(shape))
        ids=np.arange(offset,offset+size).reshape(shape);offset+=size
        coords=[g.centres[0][ix],bottom+(np.arange(spec['ny'])+.5)*dy,g.centres[2][iz]]
        grids.append(dict(spec=spec,shape=shape,ids=ids,x_indices=ix,z_indices=iz,coords=coords,
                          dy=dy,cell_volume=g.h*g.h*dy))
        bottom+=spec['thickness_mm']*.001
    if abs(bottom)>1e-12:raise ValueError('Stack does not meet plate bottom')
    return grids,offset


def conductance(area,da,ka,db,kb):
    return area/(da/ka+db/kb)


def solve(g,flux,heater_W=50.,inlet_K=303.15,layers=None,callback=None,mixed_outlet=False):
    if heater_W<=0:raise ValueError('Positive silicon heat required')
    _,base=base_energy(g,flux,[np.zeros_like(v) for v in flux],hot_K=inlet_K,cold_K=inlet_K,
        single_fluid=True,solid_k_W_mK=390.,assembly_only=True,mixed_outlet=mixed_outlet)
    grids,ns=stack_grid(g,layers);nb=len(base['active_ids']);count=base['phase_cell_count']
    total=nb+ns;rows=[];cols=[];values=[];interfaces=[]
    def pair(a,b,G):
        a=np.asarray(a).ravel();b=np.asarray(b).ravel();G=np.broadcast_to(G,a.shape).ravel()
        rows.extend([a,b,a,b]);cols.extend([a,b,b,a]);values.extend([G,G,-G,-G])
    rhs=np.r_[base['rhs'],np.zeros(ns)];volumes=np.r_[base['volumes'],np.zeros(ns)]
    phases=np.r_[base['active_ids']//count,np.zeros(ns,dtype=int)]
    source_ids=[]
    for layer in grids:
        ids=layer['ids']+nb;dy=layer['dy'];k=layer['spec']['k_W_mK']
        volumes[ids.ravel()]=layer['cell_volume']
        for axis,G in [(0,k*dy),(1,k*g.h*g.h/dy),(2,k*dy)]:
            a=[slice(None)]*3;b=a.copy();a[axis]=slice(None,-1);b[axis]=slice(1,None)
            pair(ids[tuple(a)],ids[tuple(b)],G)
        if layer['spec']['heated']:source_ids.extend(ids.ravel().tolist())
    source_ids=np.asarray(source_ids)
    if not len(source_ids):raise ValueError('No active heat-source material')
    rhs[source_ids]+=heater_W*volumes[source_ids]/volumes[source_ids].sum()
    for low,high in zip(grids[:-1],grids[1:]):
        xx=np.intersect1d(low['x_indices'],high['x_indices']);zz=np.intersect1d(low['z_indices'],high['z_indices'])
        lx=np.searchsorted(low['x_indices'],xx);hx=np.searchsorted(high['x_indices'],xx)
        lz=np.searchsorted(low['z_indices'],zz);hz=np.searchsorted(high['z_indices'],zz)
        a=low['ids'][np.ix_(lx,[low['shape'][1]-1],lz)].ravel()+nb
        b=high['ids'][np.ix_(hx,[0],hz)].ravel()+nb
        d1=low['dy']/2;k1=low['spec']['k_W_mK'];d2=high['dy']/2;k2=high['spec']['k_W_mK']
        G=conductance(g.h*g.h,d1,k1,d2,k2);pair(a,b,G)
        interfaces.append(dict(name=low['spec']['name']+'_'+high['spec']['name'],a=a,b=b,G=G,d1=d1,k1=k1,d2=d2,k2=k2))
    top=grids[-1];original=np.arange(3*count).reshape((3,*g.shape))[0]
    raw=original[np.ix_(top['x_indices'],[0],top['z_indices'])].ravel()
    mapping=np.full(3*count,-1,dtype=int);mapping[base['active_ids']]=np.arange(nb)
    b=mapping[raw];a=top['ids'][:,-1,:].ravel()+nb
    if np.any(b<0) or np.any(g.volume[0].ravel()[raw] < g.h**3*(1-1e-10)):
        raise ValueError('Package interface must connect full copper cells')
    d1=top['dy']/2;k1=top['spec']['k_W_mK'];d2=g.h/2;k2=390.
    G=conductance(g.h*g.h,d1,k1,d2,k2);pair(a,b,G)
    interfaces.append(dict(name=top['spec']['name']+'_cold_plate',a=a,b=b,G=G,d1=d1,k1=k1,d2=d2,k2=k2))
    matrix=block_diag((base['matrix'],coo_matrix((ns,ns))),format='csr')
    matrix+=coo_matrix((np.concatenate(values),(np.concatenate(rows),np.concatenate(cols))),shape=(total,total)).tocsr()
    keep,null_report=isolated_null_equations(matrix,rhs,volumes,phases)
    answer,linear=solve_iterative(matrix[keep][:,keep],rhs[keep],callback=callback)
    temperatures=np.full(total,np.nan);temperatures[keep]=answer+inlet_K
    if np.nanmin(temperatures)<inlet_K-1e-7:raise ValueError('Heated stack violates minimum principle')
    full=np.full(3*count,np.nan);full[base['active_ids']]=temperatures[:nb]
    received=0.;incoming=0.;outgoing=0.;weighted=0.
    for ph,side,indices,q,tin in base['boundary']:
        pos=q>0;neg=q<0
        received+=WATER['cp_J_kgK']*(np.sum(q[pos]*(full[indices[pos]]-inlet_K)))
        incoming-=q[neg].sum();outgoing+=q[pos].sum();weighted+=np.sum(q[pos]*full[indices[pos]])
    net=float(flux[0][0].sum()*WATER['rho_kg_m3'])
    if mixed_outlet:
        from .mixed_outlet import balance as mixed_balance
        port=mixed_balance(base['boundary'],1,full,inlet_K,WATER['cp_J_kgK'],net)
        received=port['heat_gained_W']
    mass_error=abs(incoming-outgoing)/incoming;balance=abs(received-heater_W)/heater_W
    interface_reports=[];max_interface_error=0.
    for v in interfaces:
        q=v['G']*(temperatures[v['a']]-temperatures[v['b']])
        ta=temperatures[v['a']]-q*v['d1']/(v['k1']*g.h*g.h)
        tb=temperatures[v['b']]+q*v['d2']/(v['k2']*g.h*g.h)
        err=abs(q.sum()-heater_W)/heater_W;max_interface_error=max(max_interface_error,err)
        if np.max(abs(ta-tb))>1e-8:raise ValueError('Ideal-contact interface temperature mismatch')
        interface_reports.append(dict(name=v['name'],heat_W=float(q.sum()),mean_face_K=float(ta.mean()),
            temperature_jump_max_K=float(np.max(abs(ta-tb))),contact_resistance_m2K_W=0.,relative_heat_error=float(err)))
    hot=temperatures[source_ids];peak=float(np.max(hot));means=[peak]+[v['mean_face_K'] for v in interface_reports]+[inlet_K]
    resistance=[dict(segment=name,delta_T_K=means[i]-means[i+1],K_W=(means[i]-means[i+1])/heater_W)
        for i,name in enumerate(['silicon_hotspot_to_exit','spreader','tim','cold_plate_to_water_inlet'])]
    fluid_interface=float(np.sum(base['interface_G']*(full[base['interface_i']]-full[base['interface_j']])))
    max_interface_error=max(max_interface_error,abs(fluid_interface-heater_W)/heater_W)
    if max(balance,max_interface_error)>1e-7 or mass_error>1e-8:raise ValueError('Layered CHT conservation failed')
    arrays={};layer_reports=[]
    for layer in grids:
        name=layer['spec']['name'];t=temperatures[nb+layer['ids']]
        arrays[name+'_K']=t
        for axis in range(3):arrays[name+'_coordinate_'+str(axis)+'_m']=layer['coords'][axis]
        layer_reports.append(dict(**layer['spec'],shape=list(layer['shape']),minimum_K=float(t.min()),maximum_K=float(t.max()),volume_mean_K=float(t.mean())))
    result=dict(heater_power_W=heater_W,heat_transfer_W=float(received),relative_heat_balance=float(balance),relative_interface_balance=float(max_interface_error),
        scaled_thermal_residual=linear['linear_true_residual'],heater_region_peak_K=peak,heater_to_inlet_resistance_K_W=(peak-inlet_K)/heater_W,
        heater_region='silicon_volume',solid_peak_K=float(max(np.nanmax(full[:count]),peak)),temperature_min_K=float(np.nanmin(temperatures)),temperature_max_K=float(np.nanmax(temperatures)),
        streams={'water':dict(inlet_kg_s=float(incoming),outlet_kg_s=float(outgoing),inlet_K=inlet_K,outlet_K=float(weighted/outgoing),heat_gained_W=float(received),prescribed_port_net_kg_s=net,total_boundary_reverse_inflow_kg_s=float(incoming-net))},
        layers=layer_reports,solid_interfaces=interface_reports,plate_to_water_heat_W=fluid_interface,thermal_resistance_segments=resistance,
        package_model='Explicit 3D silicon/copper/TIM structured submeshes with ideal contact, coupled to plate/water energy matrix',
        package_scope='Assumed generic geometry and constant properties; silicon hotspot is not a validated commercial CPU junction prediction',
        resistance_scope='Peak silicon and area-mean interface temperatures relative to inlet water; includes spreading/convection, not contact resistance',
        thermal_unknowns=int(keep.sum()),thermal_matrix_nnz=int(matrix.nnz),**linear,**null_report)
    if mixed_outlet:result['streams']['water']=port
    return full.reshape((3,*g.shape)),arrays,result
