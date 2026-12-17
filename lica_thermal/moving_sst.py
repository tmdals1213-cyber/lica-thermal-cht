"""Conservative SST-2003m transport on actual moving fan fluid volumes.

This is the scalar/closure connection, not a replacement momentum solver. It
consumes the native cut mass flux. Transport predictors only supply coefficients
for newly occupied fluid; both final equations advance the same OLD state once.
Wall patches and the coarse phase-normal distance come from the thermal graph.
"""
import numpy as np
from .material_scalar import material_scalar_step
from .fan_cut_geometry import native_blade_boxes
from .turbulence import SST2003m
from .earsm import EARSM_MODELS


def fluid_centres(geometry,state,walls):
    centres=np.stack(np.meshgrid(*[.5*(e[:-1]+e[1:]) for e in geometry.edges],indexing='ij'),axis=-1)
    # For mixed fluid/solid cells the Cartesian centre can lie in the solid.
    # Use the same planar-layer centroid approximation as the thermal closure.
    # A cell with several interfaces receives an area-weighted representative.
    ids=walls['cell'];weight=np.zeros(centres.size//3);points=np.zeros((len(weight),3))
    np.add.at(weight,ids,walls['area_m2'])
    np.add.at(points,ids,walls['area_m2'][:,None]*(walls['point_m']+walls['normal']*walls['distance_m'][:,None]))
    cut=(state['volume_m3'][0].ravel()>0)&(state['volume_m3'][0].ravel()<geometry.cell_volume.ravel())&(weight>0)
    centres.reshape(-1,3)[cut]=points[cut]/weight[cut,None]
    return centres


def wall_distance(geometry,state,walls,centres):
    p=centres.reshape(-1,3);spec=geometry.spec
    distance=spec['geometry']['casing_radius_mm']*.001-np.hypot(p[:,1],p[:,2])
    boxes=list(native_blade_boxes(spec,state['angle_rad']))
    for box in geometry.boxes:
        lo=np.asarray(box['lower_mm'])*.001;hi=np.asarray(box['upper_mm'])*.001
        boxes.append(dict(centre=(lo+hi)*.5,axes=np.eye(3),half_widths=(hi-lo)*.5))
    for box in boxes:
        q=abs((p-box['centre'])@box['axes'])-box['half_widths']
        distance=np.minimum(distance,np.linalg.norm(np.maximum(q,0.),axis=1))
    rotor=spec['rotor'];q=np.stack([abs(p[:,0]+.06286)-rotor['hub_half_length_mm']*.001,np.hypot(p[:,1],p[:,2])-rotor['hub_radius_mm']*.001],axis=1)
    distance=np.minimum(distance,np.linalg.norm(np.maximum(q,0.),axis=1))
    near=np.full(len(p),np.inf);np.minimum.at(near,walls['cell'],walls['distance_m'])
    cut=(state['volume_m3'][0].ravel()>0)&(state['volume_m3'][0].ravel()<geometry.cell_volume.ravel())
    distance[cut]=near[cut]
    active=state['volume_m3'][0].ravel()>0
    if not np.isfinite(distance[active]).all() or np.any(distance[active]<=0):raise ValueError('No positive represented distance for occupied fluid')
    distance[~active]=np.nan
    return distance.reshape(geometry.shape)


def cell_velocity(faces):
    result=[]
    for d,f in enumerate(faces):
        lo=[slice(None)]*3;hi=lo.copy();lo[d]=slice(None,-1);hi[d]=slice(1,None)
        result.append(.5*(f[tuple(lo)]+f[tuple(hi)]))
    return np.stack(result,axis=-1)


def fluid_gradient(values,geometry,state,walls,centres,wall_values):
    """Weighted local least-squares gradient with actual wall velocity/scalar.

    Scalar or vector values live at the represented fluid positions. A null
    derivative in an under-resolved direction is a minimum-norm closure and is
    explicitly counted; no claim of sharp wall accuracy is made.
    """
    shape=geometry.shape;cells=int(np.prod(shape));v=np.asarray(values,dtype=float)
    scalar=v.ndim==3
    if scalar:v=v[...,None]
    if v.shape[:3]!=shape:raise ValueError('Gradient field differs from fluid grid')
    components=v.shape[-1];v=v.reshape(cells,components);pos=centres.reshape(cells,3)
    active=state['volume_m3'][0].ravel()>0
    if not np.isfinite(v[active]).all():raise ValueError('Finite represented fluid values required')
    ids=np.arange(cells).reshape(shape);matrix=np.zeros((cells,3,3));rhs=np.zeros((cells,3,components))
    def add(i,j,dx,dv):
        length2=np.sum(dx*dx,axis=1)
        if np.any(length2<=0):raise ValueError('Coincident represented scalar nodes')
        outer=dx[:,:,None]*dx[:,None,:]/length2[:,None,None]
        load=dx[:,:,None]*dv[:,None,:]/length2[:,None,None]
        np.add.at(matrix,i,outer);np.add.at(rhs,i,load)
        if j is not None:np.add.at(matrix,j,outer);np.add.at(rhs,j,load)
    for d,area in enumerate(state['fluid_face_area_m2']):
        lo=[slice(None)]*3;hi=lo.copy();face=lo.copy();lo[d]=slice(None,-1);hi[d]=slice(1,None);face[d]=slice(1,-1)
        i=ids[tuple(lo)].ravel();j=ids[tuple(hi)].ravel();keep=active[i]&active[j]&(area[tuple(face)].ravel()>0)
        i,j=i[keep],j[keep];add(i,j,pos[j]-pos[i],v[j]-v[i])
    wv=np.asarray(wall_values,dtype=float).reshape(len(walls['cell']),components);i=walls['cell']
    add(i,None,walls['point_m']-pos[i],wv-v[i])
    gradient=np.einsum('nij,njk->nik',np.linalg.pinv(matrix[active],rcond=1e-12),rhs[active])
    result=np.full((cells,components,3),np.nan);result[active]=np.swapaxes(gradient,1,2)
    rank=np.linalg.matrix_rank(matrix[active],tol=1e-10)
    result=result.reshape((*shape,components,3))
    return (result[...,0,:] if scalar else result),dict(min_rank=int(rank.min()),rank_deficient_cells=int(np.count_nonzero(rank<3)),closure='Wall-aware least squares at approximate fluid phase centroids; minimum norm in unresolved directions')


def scalar_diffusion(geometry,state,coefficient):
    """Paired molecular+turbulent scalar diffusion, kg/s per scalar unit."""
    coef=np.asarray(coefficient);active=state['volume_m3'][0]>0
    if coef.shape!=geometry.shape or not np.isfinite(coef[active]).all() or np.any(coef[active]<=0):raise ValueError('Positive scalar diffusion required')
    ids=np.arange(coef.size).reshape(coef.shape);rows=[];cols=[];values=[]
    for d,area in enumerate(state['fluid_face_area_m2']):
        lo=[slice(None)]*3;hi=lo.copy();face=lo.copy();lo[d]=slice(None,-1);hi[d]=slice(1,None);face[d]=slice(1,-1)
        left,right=tuple(lo),tuple(hi);keep=active[left]&active[right]&(area[tuple(face)]>0)
        dims=[1]*3;dims[d]=len(geometry.widths[d])-1
        resistance=.5*geometry.widths[d][:-1].reshape(dims)/np.where(active[left],coef[left],1.)+.5*geometry.widths[d][1:].reshape(dims)/np.where(active[right],coef[right],1.)
        rows.append(ids[left][keep]);cols.append(ids[right][keep]);values.append((area[tuple(face)]/resistance)[keep])
    return np.concatenate(rows),np.concatenate(cols),np.concatenate(values)


class MovingSST:
    """Shared moving k/omega transport; the selected model owns its closure."""
    def __init__(self,geometry,*,inflow_k,inflow_omega,pr_t=.9,model='SST-2003m',k_infinity=1e-4,require_realizable=False):
        self.geometry=geometry;self.closure=SST2003m();self.pr_t=float(pr_t)
        self.model=model
        self.require_realizable=bool(require_realizable)
        if self.require_realizable and model not in EARSM_MODELS:raise ValueError('Realizability guard requires full EARSM tensor')
        if model in EARSM_MODELS:
            from .rans import RANSClosure
            self.closure=RANSClosure(model,k_infinity=k_infinity)
        elif model!='SST-2003m':raise ValueError('Unknown moving RANS model')
        self.inflow_k=np.asarray(inflow_k,dtype=float);self.inflow_omega=np.asarray(inflow_omega,dtype=float)
        if self.inflow_k.shape!=(3,2) or self.inflow_omega.shape!=(3,2) or not np.isfinite(self.inflow_k).all() or not np.isfinite(self.inflow_omega).all() or np.any(self.inflow_k<0) or np.any(self.inflow_omega<=0) or not np.isfinite(pr_t) or pr_t<=0:raise ValueError('Explicit finite inlet/backflow k >= 0, omega > 0 and Pr_t > 0 required')
        self.mu=geometry.spec['fluid']['rho_kg_m3']*geometry.spec['fluid']['nu_m2_s']

    def evaluate(self,k,w,rho,faces,state,graph):
        active=state['volume_m3'][0]>0;walls=graph['fluid_walls'];centres=fluid_centres(self.geometry,state,walls)
        distance=wall_distance(self.geometry,state,walls,centres);nu=self.mu/rho
        wall_w=60*nu.ravel()[walls['cell']]/(.075*walls['distance_m']**2)
        if self.model in EARSM_MODELS:
            from .earsm import smooth_wall_omega
            wall_w=smooth_wall_omega(nu.ravel()[walls['cell']],walls['distance_m'],cell_velocity(faces).reshape(-1,3)[walls['cell']]-walls['velocity_m_s'],walls['normal'])
        gradient,ga=fluid_gradient(cell_velocity(faces),self.geometry,state,walls,centres,walls['velocity_m_s'])
        gk,ka=fluid_gradient(k,self.geometry,state,walls,centres,np.zeros(len(wall_w)))
        gw,wa=fluid_gradient(w,self.geometry,state,walls,centres,wall_w)
        result=self.closure.evaluate(k[active],w[active],distance[active],gradient[active],rho=rho[active],nu=nu[active],gradk_dot_gradw=np.sum(gk[active]*gw[active],axis=1),pr_t=self.pr_t)
        stress_audit={}
        if self.model in EARSM_MODELS:
            from .rans import validate_stress
            stress_audit=validate_stress(result)
            if self.require_realizable and stress_audit['nonrealizable_cells']:
                raise FloatingPointError('Nonrealizable EARSM stress rejected before acceptance: '+str(stress_audit))
            result=result.scalars
        fields={}
        for key,value in result.items():
            field=np.zeros((*self.geometry.shape,*value.shape[1:]));field[active]=value;fields[key]=field
        return fields,dict(model=self.model,stress=stress_audit,velocity_gradient=ga,k_gradient=ka,omega_gradient=wa,min_wall_distance_m=float(distance[active].min()),wall_omega_max_s=float(wall_w.max()),fluid_wall_patch_count=len(wall_w)),wall_w

    def advance(self,k_old,w_old,rho_old,rho_new,faces,mass_transport_kg,old_state,new_state,graph,dt_s):
        old_mass=(old_state['volume_m3'][0]*rho_old)[None];new_mass=(new_state['volume_m3'][0]*rho_new)[None]
        transport=[q[None] for q in mass_transport_kg];active=new_mass[0]>0
        kwargs=dict(old_mass_kg=old_mass,new_mass_kg=new_mass,face_mass_kg=transport,cp_J_kgK=[1.],dt_s=dt_s,reference_value=0.)
        # Coefficient predictors do not alter the accepted state or its clock.
        kp,_=material_scalar_step(k_old[None],inflow_K=self.inflow_k[None],**kwargs)
        wp,_=material_scalar_step(w_old[None],inflow_K=self.inflow_omega[None],strictly_positive=True,**kwargs)
        closure,wall_audit,wall_w=self.evaluate(kp[0],wp[0],rho_new,faces,new_state,graph)
        walls=graph['fluid_walls'];mass=new_mass[0];i=walls['cell'];results=[];audits={}
        for name,old,predictor,incoming,sigma,production,destruction in [
            ('k',k_old,kp[0],self.inflow_k,'sigma_k',closure['production_k'],.09*np.nan_to_num(wp[0])),
            ('omega',w_old,wp[0],self.inflow_omega,'sigma_omega',closure['production_omega']+np.maximum(closure['cross_omega'],0.),closure['beta']*np.nan_to_num(wp[0])+np.where(active,np.maximum(-closure['cross_omega'],0.)/np.where(active,wp[0],1.),0.))]:
            if self.model in EARSM_MODELS:
                # Signed production is retained. Its negative part is a linear
                # implicit sink, avoiding a hidden production/positivity clip.
                rate=closure['production_per_k']
                if name=='k':
                    production=np.maximum(rate,0.)*np.nan_to_num(predictor)
                    destruction=.09*np.nan_to_num(wp[0])+np.maximum(-rate,0.)
                else:
                    production=closure['gamma']*np.maximum(rate,0.)*np.nan_to_num(predictor)+closure['cross_omega']
                    destruction=closure['beta']*np.nan_to_num(wp[0])+closure['gamma']*np.maximum(-rate,0.)
            coefficient=self.mu+rho_new*closure[sigma]*closure['nu_t'];exchange=scalar_diffusion(self.geometry,new_state,coefficient)
            # At a wall nu_t is zero. Harmonic interpolation reaches the
            # molecular boundary value without setting the cell's nu_t to zero.
            cellcoef=coefficient.ravel()[i];wallcoef=2*self.mu*cellcoef/(self.mu+cellcoef)
            wall_g=walls['area_m2']*wallcoef/walls['distance_m']
            wall_value=np.zeros_like(wall_g) if name=='k' else wall_w
            source=mass*production;sink=mass*destruction
            np.add.at(source.ravel(),i,wall_g*wall_value);np.add.at(sink.ravel(),i,wall_g)
            result,audit=material_scalar_step(old[None],exchange=exchange,power_W=source[None],linear_sink=sink[None],inflow_K=incoming[None],strictly_positive=name=='omega',**kwargs)
            actual=result[0];wall_transfer=float(np.sum(wall_g*(wall_value-actual.ravel()[i])));prod=float(np.sum(mass*production));destroy=float(np.sum(mass*destruction*np.where(active,actual,0.)))
            audits[name]=dict(balance_defect=audit['balance_defect'],stored_quantity_change=audit['stored_quantity_change'],net_external_quantity=audit['net_external_quantity'],production_rate=prod,destruction_rate=destroy,wall_transfer_rate=wall_transfer,scaled_linear_residual=audit['scaled_linear_residual'],min_value=float(actual[active].min()),max_value=float(actual[active].max()),units='k: m2/s2, integrated kg*m2/s2; omega: 1/s, integrated kg/s',newly_occupied_cells=audit['newly_occupied_phase_cells'])
            scale=max(abs(audit['stored_quantity_change']),abs(audit['net_external_quantity']),float(np.sum(new_mass*abs(np.nan_to_num(result)))),1e-300)
            audits[name]['relative_balance_defect']=abs(audit['balance_defect'])/scale
            if audits[name]['relative_balance_defect']>2e-10 or audit['scaled_linear_residual']>2e-10:raise RuntimeError('RANS scalar balance/linear residual failed: '+name)
            results.append(actual)
        final_closure,final_wall_audit,_=self.evaluate(*results,rho_new,faces,new_state,graph)
        return *results,final_closure,dict(physical_dt_s=float(dt_s),k=audits['k'],omega=audits['omega'],predictor_wall=wall_audit,accepted_wall=final_wall_audit,closure=self.model+', conservative old/new fluid mass, implicit destruction and wall exchange; one physical step, lagged closure coefficients')
