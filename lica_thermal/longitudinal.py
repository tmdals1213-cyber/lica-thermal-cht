"""Steady U/k/omega transport on a resolved, x-invariant fin cross-section.

Extends the channel_rans reference approach to a shared body/material map.
Native Fortran SST closure + Python finite-volume transport, not the original
LICA 3D momentum driver. Fully developed flow has V=W=0 and constant dp/dx.
The downstream thermal field is still solved in all three coordinates.
"""
import time
import numpy as np
from scipy.sparse import coo_matrix,diags
from scipy.sparse.linalg import spsolve
from .rans import RANSClosure
from .turbulence import wall_omega


class Section:
    def __init__(self,model):
        mask=model.fluid.reshape(model.shape,order='F')
        if not np.all(mask==mask[:1]) or not np.all(model.labels==model.labels[:1]):
            raise ValueError('Longitudinal flow requires x-invariant body and fluid maps')
        self.mask=mask[0];self.edges=model.edges[1:];self.shape=self.mask.shape
        self.centres=[.5*(e[1:]+e[:-1]) for e in self.edges]
        self.widths=[np.diff(e) for e in self.edges]
        self.ij=np.argwhere(self.mask);self.n=len(self.ij)
        self.ids=np.full(self.shape,-1,int);self.ids[self.mask]=np.arange(self.n)
        self.area=(self.widths[0][:,None]*self.widths[1][None,:])[self.mask]
        self.xy=np.column_stack([self.centres[a][self.ij[:,a]] for a in range(2)])
        pairs=[];walls=[];self.neighbours=[]
        for axis in range(2):
            for sign in (-1,1):
                adjacent=self.ij.copy();adjacent[:,axis]+=sign
                valid=(adjacent[:,axis]>=0)&(adjacent[:,axis]<self.shape[axis])
                neighbour=np.full(self.n,-1,int)
                neighbour[valid]=self.ids[adjacent[valid,0],adjacent[valid,1]]
                interior=neighbour>=0;d=.5*self.widths[axis][self.ij[:,axis]]
                distance=d.copy();distance[interior]+=self.widths[axis][adjacent[interior,axis]]/2
                self.neighbours.append((axis,sign,neighbour,distance))
                area=self.widths[1-axis][self.ij[:,1-axis]]
                if sign==1:
                    p=np.flatnonzero(interior);q=neighbour[interior]
                    pairs.append((p,q,area[interior],d[interior],distance[interior]-d[interior]))
                p=np.flatnonzero(~interior)
                normal=self.xy[p,axis]+sign*d[p]
                lo=self.edges[1-axis][self.ij[p,1-axis]]
                hi=self.edges[1-axis][self.ij[p,1-axis]+1]
                walls.append((p,area[p],d[p],axis,sign,normal,lo,hi))
        self.pairs=pairs;self.walls=walls
        # Euclidean distance to the represented rectangular wall segments.
        self.distance=np.full(self.n,np.inf)
        for _,_,_,axis,_,normal,lo,hi in walls:
            if not len(normal):continue
            tangent=self.xy[:,1-axis,None]
            lateral=np.maximum(np.maximum(lo-tangent,tangent-hi),0)
            distance=np.sqrt((self.xy[:,axis,None]-normal)**2+lateral**2)
            self.distance=np.minimum(self.distance,distance.min(axis=1))
        self.wetted_perimeter=sum(float(w[1].sum()) for w in walls)

    def gradient(self,field,nu,omega=False):
        slopes=[]
        for _,_,j,d in self.neighbours:
            wall=j<0;value=field[np.maximum(j,0)].copy()
            value[wall]=60*nu/(.075*d[wall]**2) if omega else 0.
            slopes.append((value-field,d))
        result=[]
        for axis in range(2):
            left,dl=slopes[2*axis];right,dr=slopes[2*axis+1]
            result.append((dl*right/dr-dr*left/dl)/(dl+dr))
        return np.column_stack(result)

    def equation(self,diffusivity,nu,source,loss=0.,omega=False):
        row=[];col=[];data=[];diagonal=np.broadcast_to(loss,(self.n,))*self.area
        diagonal=diagonal.copy();rhs=np.broadcast_to(source,(self.n,))*self.area;rhs=rhs.copy()
        for p,q,area,dl,dr in self.pairs:
            g=area/(dl/diffusivity[p]+dr/diffusivity[q])
            row.extend((p,q));col.extend((q,p));data.extend((-g,-g))
            np.add.at(diagonal,p,g);np.add.at(diagonal,q,g)
        for p,area,d,*_ in self.walls:
            g=area*nu/d;np.add.at(diagonal,p,g)
            if omega:np.add.at(rhs,p,g*60*nu/(.075*d*d))
        matrix=coo_matrix((np.concatenate(data),(np.concatenate(row),np.concatenate(col))),shape=(self.n,self.n)).tocsr()+diags(diagonal)
        return matrix,rhs


def solve_section(model,spec,progress=None):
    section=Section(model);nu=float(spec['nu_m2_s']);rho=float(spec['rho_kg_m3'])
    acc=float(spec['pressure_gradient_magnitude_Pa_m'])/rho
    if min(nu,rho,acc)<=0:raise ValueError('Positive flow material and forcing required')
    if spec['model']!='SST-2003m':raise ValueError('Only existing SST-2003m is supported')
    n=section.n;dh=4*section.area.sum()/section.wetted_perimeter;utau=np.sqrt(acc*dh/4)
    yp=section.distance*utau/nu;u=utau*np.log1p(.41*yp)/.41
    k=utau**2/.3*(1-np.exp(-yp/20))**2+1e-10*utau**2
    omega=utau/(.3*.41*section.distance)+6*nu/(.075*section.distance**2)
    closure=RANSClosure(spec['model']);relax=spec['under_relaxation'];start=time.monotonic();history=[]
    if not 0<relax<=1:raise ValueError('Invalid relaxation')
    def equations(u,k,omega):
        grad=np.zeros((n,3,3));grad[:,0,1:]=section.gradient(u,nu)
        dk=section.gradient(k,nu);dw=section.gradient(omega,nu,omega=True)
        c=closure.evaluate(k,omega,section.distance,grad,rho=rho,nu=nu,
            gradk_dot_gradw=np.sum(dk*dw,axis=1),pr_t=spec['Pr_t']).scalars
        cross=c['cross_omega']
        systems=[section.equation(nu+c['nu_t'],nu,acc),
                 section.equation(nu+c['sigma_k']*c['nu_t'],nu,c['production_k'],.09*omega),
                 section.equation(nu+c['sigma_omega']*c['nu_t'],nu,c['production_omega']+np.maximum(cross,0),
                                  c['beta']*omega+np.maximum(-cross,0)/omega,omega=True)]
        return systems,c
    converged=False
    for iteration in range(1,spec['max_iterations']+1):
        if time.monotonic()-start>spec['wall_seconds']:raise RuntimeError('Cross-section watchdog expired')
        systems,c=equations(u,k,omega);new=[spsolve(a,b) for a,b in systems]
        if any(not np.isfinite(v).all() or v.min()<=0 for v in new):raise RuntimeError('Invalid RANS iterate; no silent clipping')
        defect=max(float(np.max(abs(a-b)/np.maximum(abs(a),floor))) for a,b,floor in zip(new,(u,k,omega),(utau,utau**2,utau/dh)))
        u,k,omega=[b+relax*(a-b) for a,b in zip(new,(u,k,omega))]
        if iteration%25==0 or iteration==1:
            record=dict(iteration=iteration,relative_fixed_point_defect=defect,elapsed_s=time.monotonic()-start)
            history.append(record)
            if progress:progress(record)
        if defect<spec['relative_update_tolerance']:converged=True;break
    systems,c=equations(u,k,omega)
    residuals={}
    for name,field,(a,b) in zip(('momentum','k','omega'),(u,k,omega),systems):
        residuals[name]=float(np.max(abs(a@field-b)/np.maximum(abs(a)@abs(field)+abs(b),1e-30)))
    wall_force=sum(float(np.sum(nu*area*u[p]/d)) for p,area,d,*_ in section.walls)
    pressure_force=acc*section.area.sum();force_error=abs(wall_force-pressure_force)/pressure_force
    fields={}
    for name,values in [('u_m_s',u),('k_m2_s2',k),('omega_1_s',omega),('nu_t_m2_s',c['nu_t']),('wall_distance_m',section.distance)]:
        field=np.zeros(section.shape);field[section.mask]=values;fields[name]=field
    first_yplus=max(float(np.max(d*np.sqrt(nu*u[p]/d)/nu)) for p,area,d,*_ in section.walls if len(p))
    result=dict(converged=converged,iterations=iteration,relative_fixed_point_defect=defect,
        scaled_equation_residuals=residuals,pressure_wall_force_relative_error=force_error,
        volume_flow_m3_s=float(u@section.area),bulk_velocity_m_s=float(u@section.area/section.area.sum()),
        hydraulic_diameter_m=float(dh),max_first_cell_y_plus=first_yplus,max_nu_t_over_nu=float(c['nu_t'].max()/nu),
        pressure_drop_Pa=float(rho*acc*(model.edges[0][-1]-model.edges[0][0])),elapsed_s=time.monotonic()-start,
        model_accuracy_validated=False,scope='Fully developed x-invariant U(y,z), k(y,z), omega(y,z). Native SST closure and FV cross-section transport; not original LICA 3D momentum/IBM. No entrance, separation or secondary flow.')
    result['passed']=bool(converged and max(residuals.values())<1e-6 and force_error<1e-5)
    return result,fields,history
