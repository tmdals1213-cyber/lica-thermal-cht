"""One conservative hot-water / solid / cold-water embedded energy system.

Shared true-surface areas and phase centroids replace whole-cell interfaces.
Normal distances use the existing fan CHT phase-layer closure,
alpha_phase * cell_support(normal) / 2. This stays positive when a nonconvex
phase centroid lies behind one of its wall facets. It is not a higher-order
sharp thermal gradient reconstruction.
"""
import numpy as np
import time
from scipy.sparse import coo_matrix,diags
from scipy.sparse.linalg import spsolve
from .gyroid_exchanger import WATER,STEEL


def interface_distances(g):
    p=g.patches;fraction=g.volume.reshape(3,-1)/g.h**3
    support=g.h*np.sum(abs(p['normal']),axis=1)
    df=.5*fraction[p['phase'],p['fluid']]*support
    ds=.5*fraction[0,p['solid']]*support
    if np.any(df<=0)|np.any(ds<=0):raise ValueError('Interface connects an absent material phase')
    return df,ds


def solve(g,hot_flux,cold_local_flux,hot_K=322.65,cold_K=281.95,ordering=None,solver='direct',callback=None,assembly_hook=None,
          single_fluid=False,heat_source_W=None,solid_k_W_mK=None,assembly_only=False,mixed_outlet=False,
          fouling_m2K_W=None,water_law=None,_coefficients=None):
    if water_law is not None:
        if (single_fluid or mixed_outlet or assembly_only or heat_source_W is not None
                or assembly_hook is not None or _coefficients is not None):
            raise ValueError('Temperature-dependent water requires the two-stream solve with standard ports')
        from .water_cht import solve as variable_solve
        return variable_solve(g,hot_flux,cold_local_flux,hot_K,cold_K,law=water_law,solver=solver,
                              ordering=ordering,callback=callback,solid_k_W_mK=solid_k_W_mK,
                              fouling_m2K_W=fouling_m2K_W)
    if _coefficients is not None and (not assembly_only or mixed_outlet or single_fluid):
        raise ValueError('Internal property fields require two-stream matrix assembly')
    if ordering not in (None,'COLAMD','MMD_AT_PLUS_A'):raise ValueError('Unsupported thermal matrix ordering')
    if solver not in ('direct','ilu_lgmres'):raise ValueError('Unsupported thermal linear solver')
    cold=[-cold_local_flux[0][::-1],cold_local_flux[1][::-1],cold_local_flux[2][::-1]]
    count=int(np.prod(g.shape));size=3*count;ids=np.arange(size).reshape((3,*g.shape));volume=g.volume.ravel()
    solid_k=STEEL['k_W_mK'] if solid_k_W_mK is None else float(solid_k_W_mK)
    if not np.isfinite(solid_k) or solid_k<=0:raise ValueError('Invalid solid conductivity')
    centres=g.phase_centroids.reshape(size,3);conductivity=np.array([solid_k,WATER['k_W_mK'],WATER['k_W_mK']])
    rows=[];cols=[];vals=[];rhs=np.zeros(size);reference=hot_K if single_fluid else (hot_K+cold_K)/2
    if single_fluid and np.any(g.volume[2]>0):raise ValueError('Single-fluid mode has another fluid phase')
    source=np.zeros(size) if heat_source_W is None else np.asarray(heat_source_W,dtype=float).ravel()
    if source.shape!=(size,) or not np.isfinite(source).all() or np.any(source<0):raise ValueError('Invalid nonnegative per-phase-cell heat input')
    if np.any(source[g.volume.ravel()<=0]!=0) or np.any(source[count:]!=0):raise ValueError('Heat source must occupy solid cells')
    if not single_fluid and np.any(source):raise ValueError('Volumetric heating is supported only in single-fluid mode')
    rhs+=source
    stream_inputs=[(1,hot_flux,hot_K)] if single_fluid else [(1,hot_flux,hot_K),(2,cold,cold_K)]
    if _coefficients is not None:
        field_k,capacity,inlet_h=_coefficients
    def pair(i,j,coef):
        rows.extend([i,j,i,j]);cols.extend([i,j,j,i]);vals.extend([coef,coef,-coef,-coef])
    for axis,area in enumerate(g.faces):
        lo=[slice(None)]*4;hi=lo.copy();face=lo.copy();lo[axis+1]=slice(None,-1);hi[axis+1]=slice(1,None);face[axis+1]=slice(1,-1)
        i=ids[tuple(lo)];j=ids[tuple(hi)];a=area[tuple(face)]
        keep=(a>0)&(g.volume[tuple(lo)]>0)&(g.volume[tuple(hi)]>0)
        ii=i[keep];jj=j[keep];distance=centres[jj,axis]-centres[ii,axis]
        if np.any(distance<=0):raise ValueError('Invalid same-material centroid ordering')
        if _coefficients is None:
            kval=np.broadcast_to(conductivity[:,None,None,None],a.shape)[keep]
            pair(ii,jj,a[keep]*kval/distance)
        else:
            stride=int(np.prod(g.shape[axis+1:]))
            xf=((ii//stride)%g.shape[axis]+1)*g.h
            left=xf-centres[ii,axis];right=centres[jj,axis]-xf
            if min(left.min(initial=0),right.min(initial=0)) < -1.e-10*g.h:
                raise ValueError('Phase centroid outside its cell')
            resistance=left/field_k[ii]+right/field_k[jj]
            if np.any(resistance<=0):raise ValueError('Nonpositive face resistance')
            pair(ii,jj,a[keep]/resistance)
    p=g.patches;i=p['solid'];j=p['phase']*count+p['fluid'];area=p['area'];normal=p['normal'];point=p['point']
    df,ds=interface_distances(g)
    resistance=ds/conductivity[0]+df/conductivity[1] if _coefficients is None else ds/field_k[i]+df/field_k[j]
    if fouling_m2K_W is not None:
        extra=np.asarray(fouling_m2K_W,dtype=float)
        if extra.shape!=area.shape or not np.isfinite(extra).all() or extra.min()<0:
            raise ValueError('One nonnegative fouling resistance per cut patch required')
        resistance=resistance+extra
    interface_G=area/resistance;pair(i,j,interface_G)
    boundary=[];cp=WATER['cp_J_kgK'];rho=WATER['rho_kg_m3'];div=np.zeros((3,*g.shape))
    for phase,flux,Tin in stream_inputs:
        for axis,qvol in enumerate(flux):
            q=qvol*rho;div[phase]+=np.diff(q,axis=axis)
            lo=[slice(None)]*3;hi=lo.copy();face=lo.copy();lo[axis]=slice(None,-1);hi[axis]=slice(1,None);face[axis]=slice(1,-1)
            a=ids[phase][tuple(lo)].ravel();b=ids[phase][tuple(hi)].ravel();f=q[tuple(face)].ravel()
            keep=f!=0;a=a[keep];b=b[keep];f=f[keep]
            donor=np.where(f>=0,a,b);receiver=np.where(f>=0,b,a);rate=abs(f)*cp
            if _coefficients is not None:rate=abs(f)*capacity[donor]
            rows.extend([donor,receiver]);cols.extend([donor,donor]);vals.extend([rate,-rate])
            for side,ind in [(0,0),(1,-1)]:
                select=[slice(None)]*3;select[axis]=ind;select=tuple(select)
                index=ids[phase][select].ravel();out=q[select].ravel()*(-1 if side==0 else 1)
                positive=out>0;incoming=out<0
                out_cp=cp if _coefficients is None else capacity[index[positive]]
                rows.append(index[positive]);cols.append(index[positive]);vals.append(out[positive]*out_cp)
                if mixed_outlet and axis==0 and side==(1 if phase==1 else 0):
                    from .mixed_outlet import couple
                    couple(rows,cols,vals,index,out,cp)
                elif _coefficients is not None:
                    np.add.at(rhs,index[incoming],-out[incoming]*inlet_h[phase])
                else:np.add.at(rhs,index[incoming],-out[incoming]*cp*(Tin-reference))
                if axis==0:boundary.append((phase,side,index,out,Tin))
                elif np.max(abs(out),initial=0)>1e-14:raise ValueError('Flux leaked through the insulated enclosure')
    active=volume>0
    full=coo_matrix((np.concatenate(vals),(np.concatenate(rows),np.concatenate(cols))),shape=(size,size)).tocsr()
    matrix=full[active][:,active];del full,rows,cols,vals
    if assembly_only:
        return None,dict(matrix=matrix,rhs=rhs[active],active_ids=np.flatnonzero(active),
                         volumes=volume[active],reference_K=reference,boundary=boundary,
                         interface_i=i,interface_j=j,interface_G=interface_G,source_W=source,
                         phase_cell_count=count)
    if assembly_hook is not None:assembly_hook(matrix,rhs[active],np.flatnonzero(active))
    from .thermal_linear import isolated_null_equations
    active_ids=np.flatnonzero(active)
    keep,null_report=isolated_null_equations(matrix,rhs[active],volume[active],active_ids//count)
    if not np.all(keep):
        active[active_ids[~keep]]=False;matrix=matrix[keep][:,keep]
    started=time.perf_counter();linear_report=dict(linear_solver='Sparse direct LU')
    if solver=='ilu_lgmres':
        from .thermal_linear import solve_iterative
        correction,linear_report=solve_iterative(matrix,rhs[active],callback=callback)
    else:correction=spsolve(matrix,rhs[active]) if ordering is None else spsolve(matrix,rhs[active],permc_spec=ordering,use_umfpack=False)
    solution=correction+reference;linear_seconds=time.perf_counter()-started
    T=np.full(size,np.nan);T[active]=solution
    residual=float(np.max(abs(matrix@(solution-reference)-rhs[active]))/max(np.max(abs(rhs)),1e-30))
    lower=hot_K if single_fluid else cold_K
    if not np.isfinite(solution).all() or residual>1e-8 or solution.min()<lower-1e-7 or (not single_fluid and solution.max()>hot_K+1e-7):
        raise RuntimeError('Thermal finite-value, balance or maximum-principle check failed')
    streams={}
    stream_names=[(1,'water',hot_K)] if single_fluid else [(1,'hot',hot_K),(2,'cold',cold_K)]
    for phase,name,Tin in stream_names:
        inlet=0.;outlet=0.;energy=0.;Tout_weight=0.
        for ph,side,index,q,tin in boundary:
            if ph!=phase:continue
            incoming=q<0;positive=q>0
            inlet-=q[incoming].sum();outlet+=q[positive].sum();Tout_weight+=np.sum(q[positive]*T[index[positive]])
            energy+=cp*(np.sum(q[positive]*(T[index[positive]]-reference))+np.sum(q[incoming]*(Tin-reference)))
        port=hot_flux[0][0] if phase==1 else -cold[0][-1]
        net=float(port.sum()*rho)
        if mixed_outlet:
            from .mixed_outlet import balance as mixed_balance
            streams[name]=mixed_balance(boundary,phase,T,Tin,cp,net)
            continue
        streams[name]=dict(inlet_kg_s=float(inlet),outlet_kg_s=float(outlet),inlet_K=Tin,outlet_K=float(Tout_weight/outlet),heat_gained_W=float(energy),
            prescribed_port_net_kg_s=net,total_boundary_reverse_inflow_kg_s=float(inlet-net),
            bulk_scope='All outgoing mass weighted; any local boundary backflow is supplied at the stream inlet temperature and reported explicitly')
    if single_fluid:
        power=float(source.sum());water=streams['water'];received=water['heat_gained_W']
        if power<=0:raise ValueError('Positive heater input required')
        interface_power=float(np.sum(interface_G*(T[i]-T[j])))
        balance=abs(received-power)/power;interface_error=abs(interface_power-power)/power
        mass_error=abs(water['inlet_kg_s']-water['outlet_kg_s'])/water['inlet_kg_s']
        if max(balance,interface_error)>1e-7 or mass_error>1e-8:raise RuntimeError('Heated cold-plate conservation failed')
        result=dict(streams=streams,heater_power_W=power,heat_transfer_W=received,relative_heat_balance=balance,
            relative_interface_balance=interface_error,heater_region_peak_K=float(T[source>0].max()),
            solid_peak_K=float(np.nanmax(T[:count])),temperature_min_K=float(solution.min()),temperature_max_K=float(solution.max()),
            heater_to_inlet_resistance_K_W=float((T[source>0].max()-hot_K)/power),
            thermal_unknowns=int(active.sum()),thermal_matrix_nnz=int(matrix.nnz),scaled_thermal_residual=residual,
            linear_solve_seconds=linear_seconds,**linear_report,**null_report,
            model='Native resolved water flow + conjugate copper conduction; prescribed CPU-equivalent heater, no package junction model')
        return T.reshape((3,*g.shape)),result
    Qh=-streams['hot']['heat_gained_W'];Qc=streams['cold']['heat_gained_W'];balance=abs(Qh-Qc)/max(Qh,Qc)
    wall_flux=interface_G*(T[j]-T[i]);interface={name:float(wall_flux[p['phase']==phase].sum()) for phase,name in [(1,'hot'),(2,'cold')]}
    interface_error=max(abs(interface[name]+streams[name]['heat_gained_W']) for name in streams)/max(Qh,Qc)
    if min(Qh,Qc)<=0 or balance>1e-7 or interface_error>1e-7:raise RuntimeError('CHT global/interface energy balance failed')
    for v in streams.values():
        if abs(v['inlet_kg_s']-v['outlet_kg_s'])/v['inlet_kg_s']>1e-8:raise RuntimeError('Stream mass balance failed')
    result=dict(streams=streams,heat_transfer_W=.5*(Qh+Qc),relative_heat_balance=balance,relative_interface_balance=interface_error,**linear_report,**null_report,
        linear_ordering=ordering or 'platform default',linear_solve_seconds=linear_seconds,thermal_unknowns=int(active.sum()),thermal_matrix_nnz=int(matrix.nnz),
        scaled_thermal_residual=residual,interface_fluid_to_solid_W=interface,temperature_min_K=float(solution.min()),temperature_max_K=float(solution.max()),
        effectiveness=.5*(Qh+Qc)/(min(v['inlet_kg_s'] for v in streams.values())*cp*(hot_K-cold_K)),
        thermal_geometry='Separate temperature per occupied phase per Cartesian cell; actual cut areas and centroids; existing fan CHT phase-volume normal-distance closure at embedded patches',
        model='Laminar constant-property water/water CHT; no prescribed convection coefficient')
    return T.reshape((3,*g.shape)),result
