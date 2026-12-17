"""Physical-time conservative enthalpy on the existing fixed CHT material map.

Uses old/new fluid mass storage and the actual corrected face mass flux. Solid
heat capacity and shared conduction/contact conductances come from model.build.
This component does not move solids, advance momentum, or add turbulence.
"""
import numpy as np
from scipy.sparse import csr_matrix,coo_matrix,diags
from scipy.sparse.linalg import spsolve


class TransientCHTEnergy:
    def __init__(self,model,fluid_cp,periodic=(False,False,False)):
        self.model=model;self.cp=float(fluid_cp)
        if self.cp<=0:raise ValueError('Positive fluid heat capacity required')
        adj=csr_matrix((model.g,model.col,model.row),shape=(model.n,model.n))
        self.conduction=diags(np.asarray(adj.sum(axis=1)).ravel()+model.bcdiag)-adj
        self.labels=model.labels.copy()
        self.periodic=tuple(periodic);self.wrap=[]
        if len(self.periodic)!=3:raise ValueError('Three periodic flags required')
        for axis,enabled in enumerate(self.periodic):
            if not enabled:continue
            lower,upper=[f for f in model.boundaries if f['axis']==axis]
            if any(f['spec']['type']!='adiabatic' for f in [lower,upper]):raise ValueError('Periodic override requires neutral thermal boundary faces')
            i,j=upper['cell'],lower['cell'];labels=model.labels.ravel(order='F')
            if np.any(labels[i]!=labels[j]):raise ValueError('Periodic wrap currently requires matching material labels')
            area=lower['area'];h=np.diff(model.edges[axis]);g=area/(h[-1]/2/model.conductivity[i]+h[0]/2/model.conductivity[j])
            self.conduction+=coo_matrix((np.r_[g,g,-g,-g],(np.r_[i,j,i,j],np.r_[i,j,j,i])),shape=(model.n,model.n)).tocsr()
            self.wrap.append(dict(axis=axis,i=i,j=j,area=area))

    def step(self,old_temperature,density_old,density_new,mass_faces,dt,*,extra_power_W=None):
        m=self.model;shape=m.shape;cp=self.cp;old=np.asarray(old_temperature).ravel(order='F')
        ro=np.asarray(density_old).ravel(order='F');rn=np.asarray(density_new).ravel(order='F')
        if dt<=0 or not np.isfinite(dt) or not np.array_equal(m.labels,self.labels):raise ValueError('This physical-time energy component requires a fixed material map')
        if any(v.size!=m.n or not np.isfinite(v).all() or np.any(v<=0) for v in [old,ro,rn]):raise ValueError('Positive finite cell temperature/densities required')
        cold=m.capacity.copy();cnew=m.capacity.copy();cold[m.fluid]=ro[m.fluid]*cp*m.volume[m.fluid];cnew[m.fluid]=rn[m.fluid]*cp*m.volume[m.fluid]
        rows=[];cols=[];values=[];div=np.zeros(m.n);through=np.zeros(m.n);rhs=m.source.copy();boundary_heat_coeff=np.zeros(m.n);incoming_W=0.;blocked=0.
        if extra_power_W is not None:
            extra=np.asarray(extra_power_W).ravel(order='F')
            if extra.size!=m.n or not np.isfinite(extra).all():raise ValueError('Extra power must be finite cell powers in W')
            rhs+=extra
        base_power=rhs.copy()
        for axis,f in enumerate(mass_faces):
            expected=list(shape);expected[axis]+=1
            if np.shape(f)!=tuple(expected) or not np.isfinite(f).all():raise ValueError('Invalid staggered mass flux')
            face=m.internal[axis];i,j,area=face['i'],face['j'],face['area'];sl=[slice(None)]*3;sl[axis]=slice(1,-1)
            q=f[tuple(sl)].ravel(order='F')*area;allowed=m.fluid[i]&m.fluid[j]
            blocked=max(blocked,float(np.max(abs(q[~allowed]),initial=0)));q=np.where(allowed,q,0.)
            donor=np.where(q>=0,i,j);receiver=np.where(q>=0,j,i);rate=abs(q)*cp
            rows.extend([donor,receiver]);cols.extend([donor,donor]);values.extend([rate,-rate])
            np.add.at(div,i,q);np.add.at(div,j,-q);np.add.at(through,i,abs(q));np.add.at(through,j,abs(q))
        for face in self.wrap:
            axis,i,j=face['axis'],face['i'],face['j'];lo=[slice(None)]*3;hi=lo.copy();lo[axis]=0;hi[axis]=-1
            low=mass_faces[axis][tuple(lo)].ravel(order='F');high=mass_faces[axis][tuple(hi)].ravel(order='F')
            if np.max(abs(low-high))>1e-12*max(np.max(abs(low)),1e-30):raise ValueError('Periodic mass faces differ')
            q=low*face['area'];allowed=m.fluid[i]&m.fluid[j];blocked=max(blocked,float(np.max(abs(q[~allowed]),initial=0)));q=np.where(allowed,q,0.)
            donor=np.where(q>=0,i,j);receiver=np.where(q>=0,j,i);rate=abs(q)*cp
            rows.extend([donor,receiver]);cols.extend([donor,donor]);values.extend([rate,-rate])
            np.add.at(div,i,q);np.add.at(div,j,-q);np.add.at(through,i,abs(q));np.add.at(through,j,abs(q))
        for face in m.boundaries:
            if self.periodic[face['axis']]:continue
            axis,side=face['axis'],face['side'];sl=[slice(None)]*3;sl[axis]=0 if side==0 else -1;i=face['cell']
            q=mass_faces[axis][tuple(sl)].ravel(order='F')*face['area']*(-1 if side==0 else 1)
            blocked=max(blocked,float(np.max(abs(q[~m.fluid[i]]),initial=0)));q=np.where(m.fluid[i],q,0.)
            if np.any(q<0) and 'inflow_K' not in face['spec']:raise ValueError('Inlet/backflow temperature is required')
            rate=np.maximum(q,0)*cp;rows.append(i);cols.append(i);values.append(rate);np.add.at(boundary_heat_coeff,i,rate)
            source=np.maximum(-q,0)*cp*face['spec'].get('inflow_K',0.);np.add.at(rhs,i,source);incoming_W+=float(source.sum())
            np.add.at(div,i,q);np.add.at(through,i,abs(q))
        storage=np.where(m.fluid,(rn-ro)*m.volume/dt,0.);mass_residual=storage+div
        scale=max(float(np.max(through+abs(storage))),1e-30);mass_defect=float(np.max(abs(mass_residual))/scale)
        if mass_defect>1e-8 or blocked>1e-14:raise ValueError(f'Physical mass balance/impermeability failed: relative={mass_defect:g}, blocked={blocked:g}')
        transport=coo_matrix((np.concatenate(values),(np.concatenate(rows),np.concatenate(cols))),shape=(m.n,m.n)).tocsr()
        matrix=diags(cnew/dt)+self.conduction+transport;power=rhs+cold/dt*old
        # Difference form avoids subtracting large ambient enthalpies in the
        # linear solve. The conservative old/new storage equation is unchanged.
        temp=old+spsolve(matrix,power-matrix@old)
        if not np.isfinite(temp).all() or np.any(temp<=0):raise RuntimeError('Invalid transient temperature')
        external_W=float(base_power.sum()-m.bcdiag@temp+incoming_W-boundary_heat_coeff@temp)
        stored_J=float(np.sum(cnew*temp-cold*old));defect=stored_J-dt*external_W
        eq=matrix@temp-power;relative=float(np.max(abs(eq)/np.maximum(abs(matrix)@abs(temp)+abs(power),1e-30)))
        interface_W=0.
        for face in m.internal:
            i,j=face['i'],face['j'];mix=m.fluid[i]!=m.fluid[j];sign=np.where(m.fluid[i[mix]],-1.,1.)
            interface_W+=float(np.sum(sign*face['g'][mix]*(temp[i[mix]]-temp[j[mix]])))
        return temp,dict(physical_dt_s=dt,energy_storage_change_J=stored_J,net_external_heat_W=external_W,energy_defect_J=defect,
            max_mass_residual_kg_s=float(np.max(abs(mass_residual))),relative_mass_residual=mass_defect,blocked_mass_flux_kg_s=blocked,
            scaled_linear_residual=relative,solid_to_fluid_heat_W=interface_W,
            scope='Physical-time old/new mass enthalpy storage, implicit upwind transport and shared conduction/contact; fixed geometry, no momentum advance')
