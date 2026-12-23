"""Conservative transient air/iron energy on the same represented cut geometry.
Implicit donor transport, shared interface conduction and physical phase heat
capacities. No heat-transfer coefficient, lumped solid or fabricated flow.
"""
from common import *
from scipy.sparse import coo_matrix,diags
from scipy.sparse.linalg import splu
from scipy.sparse.csgraph import connected_components
class CutCooling:
    def __init__(self,g,air_flux,rpm,dt,direct_backend='superlu',threads=None):
        self.g=g;self.dt=dt;self.ambient=CFG['air']['inlet_K'];self.nc=int(np.prod(g.shape))
        ids=np.arange(3*self.nc).reshape((3,*g.shape));volume=g.volume.ravel();self.active=volume>0;active_ids=np.flatnonzero(self.active)
        self.active_ids=active_ids;self.local=np.full(3*self.nc,-1,int);self.local[active_ids]=np.arange(len(active_ids))
        self.phase=active_ids//self.nc
        props=[CFG['disc'],CFG['air'],CFG['air']]
        conductivity=np.array([x['k_W_mK'] for x in props]);cp=np.array([x['cp_J_kgK'] for x in props]);rho=np.array([x['rho_kg_m3'] for x in props])
        cap=(g.volume*np.array([x['rho_kg_m3']*x['cp_J_kgK'] for x in props])[:,None,None,None]).ravel()
        self.capacity=cap[active_ids];self.solid=self.phase==0;self.initial=np.where(self.solid,CFG['disc']['initial_K']-self.ambient,0.)
        rows=[];cols=[];vals=[]
        def add(i,j,v):rows.append(np.asarray(i));cols.append(np.asarray(j));vals.append(np.asarray(v))
        def pair(i,j,v):add(i,i,v);add(j,j,v);add(i,j,-v);add(j,i,-v)
        for d,ar in enumerate(g.faces):
            lo=[slice(None)]*4;hi=lo.copy();face=lo.copy();lo[d+1]=slice(None,-1);hi[d+1]=slice(1,None);face[d+1]=slice(1,-1)
            a,b=ids[tuple(lo)],ids[tuple(hi)];area=ar[tuple(face)];good=(area>0)&(g.volume[tuple(lo)]>0)&(g.volume[tuple(hi)]>0)
            ii,jj=a[good],b[good];cent=g.phase_centroids.reshape(-1,3);dist=cent[jj,d]-cent[ii,d]
            if np.any(dist<=0):raise ValueError('Nonpositive same-phase thermal centroid distance')
            k=np.broadcast_to(conductivity[:,None,None,None],area.shape)[good];pair(ii,jj,area[good]*k/dist)
        patch=g.patches;frac=g.volume.reshape(3,-1)/g.h**3;support=g.h*abs(patch['normal']).sum(1)
        ds=.5*frac[0,patch['solid']]*support;df=.5*frac[1,patch['fluid']]*support
        if np.any(ds<=0)|np.any(df<=0):raise ValueError('Invalid interface phase distances')
        self.interface_G=patch['area']/(ds/conductivity[0]+df/conductivity[1])
        self.interface_solid=self.local[patch['solid']];self.interface_air=self.local[self.nc+patch['fluid']]
        self.interface_rs=ds/conductivity[0];self.interface_rf=df/conductivity[1]
        pair(patch['solid'],self.nc+patch['fluid'],self.interface_G)
        zero=[np.zeros_like(q) for q in air_flux]
        solid_flux,solid_audit=self.solid_transport(g,rpm)
        self.solid_flux_audit=solid_audit
        boundary=np.zeros(3*self.nc);incoming=np.zeros(3*self.nc)
        for phase,flux in [(0,solid_flux),(1,air_flux)]:
            for d,q in enumerate(flux):
                a=[slice(None)]*3;b=a.copy();f=a.copy();a[d]=slice(None,-1);b[d]=slice(1,None);f[d]=slice(1,-1)
                i=ids[phase][tuple(a)].ravel();j=ids[phase][tuple(b)].ravel();v=q[tuple(f)].ravel();keep=v!=0;i,j,v=i[keep],j[keep],v[keep]
                if np.any(volume[i]<=0)|np.any(volume[j]<=0):raise ValueError('Material transport enters absent phase')
                donor=np.where(v>=0,i,j);recv=np.where(v>=0,j,i);rate=abs(v)*rho[phase]*cp[phase]
                add(donor,donor,rate);add(recv,donor,-rate)
                for side,index in [(0,0),(1,-1)]:
                    sl=[slice(None)]*3;sl[d]=index;sl=tuple(sl);i=ids[phase][sl].ravel();out=q[sl].ravel()*(-1 if side==0 else 1)
                    if phase==0 and np.max(abs(out),initial=0)>1e-25:raise ValueError('Solid transport leaves fixed body')
                    keep=out>0;rate=out[keep]*rho[phase]*cp[phase];add(i[keep],i[keep],rate);np.add.at(boundary,i[keep],rate)
                    np.add.at(incoming,i,np.maximum(-out,0)*rho[phase]*cp[phase])
                    # All incoming air is at ambient, hence zero excess enthalpy.
        matrix=coo_matrix((np.concatenate(vals),(np.concatenate(rows),np.concatenate(cols))),shape=(3*self.nc,3*self.nc)).tocsr()
        self.operator=matrix[active_ids][:,active_ids].tocsr();self.boundary=boundary[active_ids];self.incoming=incoming[active_ids]
        A=diags(self.capacity/dt)+self.operator
        self.matrix=A.tocsc();from lica_thermal.pressure_direct import factorize
        self.factor=factorize(self.matrix,direct_backend,threads)
        self.area=patch['area'];self.history=[]
        self.initial_energy=float(self.capacity@self.initial);self.initial_solid_energy=float(self.capacity[self.solid]@self.initial[self.solid])
        self.cumulative_out=0.;self.cumulative_interface=0.
    @staticmethod
    def solid_transport(g,rpm):
        omega=rpm*2*np.pi/60;flux=[]
        for d,(area,point) in enumerate(zip(g.faces,g.face_centroids)):
            v=np.cross(np.array([omega,0.,0.]),point[0]-g.center)[...,d]
            flux.append(area[0]*v)
        if rpm==0:return flux,dict(rpm=0,max_divergence_m3_s=0.,kinematic_correction_relative=0.)
        active=g.volume[0].ravel()>0;ids=np.full(g.shape,-1,int);ids.ravel()[active]=np.arange(int(active.sum()))
        row=[];col=[];val=[];initial=[];mob=[];descriptors=[];start=0
        for d,(a,q) in enumerate(zip(g.faces,flux)):
            lo=[slice(None)]*3;hi=lo.copy();f=lo.copy();lo[d]=slice(None,-1);hi[d]=slice(1,None);f[d]=slice(1,-1)
            i,j=ids[tuple(lo)],ids[tuple(hi)];area=a[0][tuple(f)];keep=(area>0)&(i>=0)&(j>=0)
            loc=np.flatnonzero(keep.ravel());n=len(loc);edge=np.arange(start,start+n)
            row.extend([i[keep],j[keep]]);col.extend([edge,edge]);val.extend([np.ones(n),-np.ones(n)])
            initial.append(q[tuple(f)][keep]);mob.append(area[keep]/g.h);descriptors.append((d,tuple(f),keep,n));start+=n
        D=coo_matrix((np.concatenate(val),(np.concatenate(row),np.concatenate(col))),shape=(active.sum(),start)).tocsr()
        q0=np.concatenate(initial);mob=np.concatenate(mob);L=(D@diags(mob)@D.T).tocsc()
        components,_=connected_components(L,directed=False);assert components==1,'Disconnected disc transport'
        rhs=D@q0;potential=np.zeros(len(rhs));potential[1:]=splu(L[1:,1:]).solve(rhs[1:])
        q=q0-mob*(D.T@potential)
        for _ in range(3):
            div=D@q
            if np.max(abs(div))<1e-13*max(np.max(abs(q)),1e-30):break
            potential.fill(0);potential[1:]=splu(L[1:,1:]).solve(div[1:]);q-=mob*(D.T@potential)
        result=[np.zeros_like(v) for v in flux];start=0
        for d,sl,keep,n in descriptors:part=result[d][sl];part[keep]=q[start:start+n];start+=n
        defect=max(np.max(abs(sum(np.diff(v,axis=d) for d,v in enumerate(result)))),0.)
        if defect>1e-11*max(np.max(abs(q)),1e-30):raise ValueError('Solid transport does not conserve volume')
        return result,dict(rpm=rpm,max_divergence_m3_s=float(defect),kinematic_correction_relative=float(np.max(abs(q-q0))/max(np.max(abs(q0)),1e-30)),scope='Conservative projection of Omega-cross-r volume transport inside the represented stationary axisymmetric metal')
    def step(self,theta,time_s):
        rhs=self.capacity/self.dt*theta
        new=self.factor.solve(rhs)
        if not np.isfinite(new).all():raise FloatingPointError('Nonfinite physical temperature')
        residual=self.matrix@new-rhs
        scaled=float(np.max(abs(residual))/max(np.max(abs(rhs)),1e-30))
        out=float(self.boundary@new);es=float(self.capacity[self.solid]@new[self.solid]);total=float(self.capacity@new)
        before=float(self.capacity@theta);defect=total-before+self.dt*out
        qsf=float(np.sum(self.interface_G*(new[self.interface_solid]-new[self.interface_air])))
        oldmean=float(self.capacity[self.solid]@theta[self.solid]/self.capacity[self.solid].sum())
        mean=float(es/self.capacity[self.solid].sum());wall=(new[self.interface_solid]/self.interface_rs+new[self.interface_air]/self.interface_rf)/(1/self.interface_rs+1/self.interface_rf)
        maximum=float(new[self.solid].max());minimum=float(new.min())
        if minimum<-1e-6 or maximum>self.initial.max()+1e-6 or scaled>1e-9 or abs(defect)>1e-7*max(self.initial_energy,1.):raise RuntimeError('Thermal maximum principle, equation or energy balance failed')
        self.cumulative_out+=out*self.dt;self.cumulative_interface+=qsf*self.dt
        row=dict(time_s=time_s,solid_mean_C=mean+self.ambient-273.15,solid_max_C=maximum+self.ambient-273.15,surface_mean_C=float(np.average(wall,weights=self.area)+self.ambient-273.15),surface_max_C=float(wall.max()+self.ambient-273.15),cooling_rate_K_s=(oldmean-mean)/self.dt,solid_to_air_W=qsf,air_out_excess_W=out,solid_removed_J=self.initial_solid_energy-es,total_energy_defect_J=defect,scaled_thermal_residual=scaled,cumulative_out_J=self.cumulative_out,minimum_C=minimum+self.ambient-273.15)
        self.history.append(row);return new,row,wall+self.ambient
    def full(self,theta):
        a=np.full(3*self.nc,np.nan);a[self.active_ids]=theta+self.ambient
        return a.reshape((3,*self.g.shape))
