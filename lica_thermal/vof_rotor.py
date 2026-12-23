"""Tangential rotation of a stationary axisymmetric cut surface.

The signed geometry stays fixed. Swept-volume fluxes would be required for
a blade or gear and are deliberately not approximated by this wall law.
"""
import numpy as np
from scipy.sparse import coo_matrix,diags
from .vof_wetting import unit


class SpinningWall:
    def __init__(self,wall,origin,axis,omega,*,stationary_inside_m=0.):
        self.wall=wall
        self.origin=np.asarray(origin,dtype=float)
        self.axis=np.asarray(axis,dtype=float)
        if (self.axis.shape!=(3,) or self.origin.shape!=(3,)
                or not np.isfinite([self.axis,self.origin]).all()
                or np.linalg.norm(self.axis)==0 or not np.isfinite(omega)):
            raise ValueError('Finite rotation axis, centre and angular speed required')
        self.axis=unit(self.axis)
        self.omega=float(omega)
        if not np.isfinite(stationary_inside_m) or stationary_inside_m<0:
            raise ValueError('Invalid rotor-frame interface radius')
        self.stationary_inside_m=stationary_inside_m
        self.last={}

    def attach(self,stress):
        g=stress.grid
        if g is not self.wall.grid:
            raise ValueError('Wrong rotor aperture geometry')
        # Each triangle has one wall quadrature point. The sign of its
        # facet normal cancels in the tangent projection.
        cells=np.argwhere(g.partial)
        index,tri=np.where(self.wall.valid)
        c=cells[index]
        xyz=(c[:,None,:]+self.wall.tri[index,tri])*g.dx
        area_vector=.5*np.cross(xyz[:,1]-xyz[:,0],xyz[:,2]-xyz[:,0])
        self.area=np.linalg.norm(area_vector,axis=1)
        n=unit(area_vector)
        # Orient traction toward the fluid, also for acoustic extraction.
        direction=self.wall.wall[tuple(c.T)]
        self.normal=np.where((np.sum(n*direction,axis=1)<0)[:,None],-n,n)
        self.center=xyz.mean(axis=1)
        self.cell=tuple(c.T)
        rate=np.cross(self.axis,self.center-self.origin)
        self.inner=np.zeros(len(rate),bool)
        if self.stationary_inside_m:
            # In rotor coordinates an inner impeller is fixed. Only the
            # circular housing has a prescribed relative angular speed.
            r=np.linalg.norm(np.cross(self.axis,xyz-self.origin),axis=2)
            inside=r<self.stationary_inside_m
            if (inside.any(axis=1)!=inside.all(axis=1)).any() or not inside.any():
                raise ValueError('Choose a radius inside the open impeller clearance')
            self.inner=inside.all(axis=1)
            rate[self.inner]=0.
        normal=np.sum(n*rate,axis=1)
        radius=np.max(np.linalg.norm(rate,axis=1))
        if radius<=0 or np.max(abs(normal))>.035*radius:
            raise ValueError('Non-axisymmetric or insufficiently resolved moving boundary')
        self.tangent=rate-normal[:,None]*n
        self.gap=.5*g.dx.min()
        # Half-cell velocity interpolation, with each contribution
        # weighted by its open face area. P.T is the conservative scatter.
        rows=[];cols=[];vals=[]
        index=np.arange(len(c))
        start=0
        for d,mask in enumerate(stress.free):
            labels=np.full(mask.shape,-1,dtype=int)
            labels[mask]=start+np.arange(mask.sum())
            start+=mask.sum()
            l,r=self.cell,tuple((c+np.eye(3,dtype=int)[d]).T)
            den=g.areas[d][l]*mask[l]+g.areas[d][r]*mask[r]
            for face in (l,r):
                good=mask[face]
                for k in range(3):
                    coeff=(float(d==k)-n[:,d]*n[:,k])
                    rows.append(index[good]*3+k)
                    cols.append(labels[face][good])
                    vals.append((coeff[good]*g.areas[d][face][good])/den[good])
        self.P=coo_matrix((np.concatenate(vals),(np.concatenate(rows),np.concatenate(cols))),
                          shape=(len(c)*3,start)).tocsr()
        self.P.eliminate_zeros()

    def impeller_torque(self,pressure):
        """Integrated force moment on fluid, positive about the rotor axis."""
        g=self.wall.grid
        if (not self.inner.any() or pressure.shape!=g.shape
                or not np.isfinite(pressure[g.active]).all() or not hasattr(self,'force')):
            raise ValueError('Need inner surface, finite pressure and solved wall stress')
        gauge=np.average(pressure[g.active],weights=g.vol[g.active])
        select=self.inner
        p=pressure[self.cell][select]-gauge
        force=self.force[select]+(p*self.area[select])[:,None]*self.normal[select]
        lever=self.center[select]-self.origin
        return float(np.cross(lever,force).sum(axis=0)@self.axis)

    def operator(self,mu):
        self.weight=mu[self.cell]*self.area/self.gap
        target=self.omega*self.tangent
        return (self.P.T@diags(np.repeat(self.weight,3))@self.P,
                self.P.T@(self.weight[:,None]*target).ravel())

    def measure(self,x):
        delta=self.omega*self.tangent-(self.P@x).reshape(-1,3)
        self.force=self.weight[:,None]*delta
        torque=float(np.sum(self.force*self.tangent))
        work=self.omega*torque
        self.last=dict(rotor_torque_Nm=torque,rotor_power_W=work,
                       wall_dissipation_W=float(np.sum(delta*self.force)))
        return work


class RigidFrame:
    """Mid-step angular velocity and acceleration in rotor coordinates.

    The conservative centrifugal potential is split into an exact constant
    density pressure and a face residual. The Coriolis operator is skew in
    the lumped face mass inner product. Midpoint time integration does no
    net work, including on cuts with a blocked neighbour.
    """
    def __init__(self,grid,origin,omega,*,omega_dot=(0.,0.,0.)):
        self.grid=grid
        self.omega=np.asarray(omega,float)
        self.omega_dot=np.asarray(omega_dot,float)
        self.origin=np.asarray(origin,float)
        if (self.omega.shape!=(3,) or self.origin.shape!=(3,)
                or self.omega_dot.shape!=(3,)
                or not np.isfinite([self.origin,self.omega,self.omega_dot]).all()):
            raise ValueError('Finite frame origin and angular velocity required')
        coords=(np.moveaxis(np.indices(grid.shape),0,-1)+.5)*grid.dx
        self.potential=.5*np.sum(np.cross(self.omega,coords-self.origin)**2,axis=-1)
        self.euler=-np.cross(self.omega_dot,coords-self.origin) if self.omega_dot.any() else None

    def apply(self,flow,pred,rho,mass,dt):
        from .vof_momentum import mean_pairs
        from .vof_flow import interior
        g=self.grid
        if flow.grid is not g or np.linalg.norm(self.omega)*dt>.1:
            raise ValueError('Wrong frame grid or excessive frame increment')
        base=float(np.min(rho[g.active]))
        for d,(v,m,A,mask) in enumerate(zip(pred,mass,g.areas,flow.free)):
            s=interior(d)
            f=A[s]*mean_pairs(rho-base,d)*np.diff(self.potential,axis=d)
            if self.euler is not None:
                # Mass-weighted adjoint of the face-to-centre interpolation.
                f+=mean_pairs(rho*g.vol*self.euler[...,d],d)
            v[s]+=dt*np.divide(f,m[s],out=np.zeros_like(f),where=mask[s])
        def rotation(u):
            z=flow.zeros()
            uc=np.stack([mean_pairs(w,d) for d,w in enumerate(u)],axis=-1)
            cell_impulse=-2*dt*(rho*g.vol)[...,None]*np.cross(self.omega,uc)
            for d,(v,m,mask) in enumerate(zip(z,mass,flow.free)):
                s=interior(d)
                impulse=mean_pairs(cell_impulse[...,d],d)
                v[s]=np.divide(impulse,m[s],out=np.zeros_like(impulse),where=mask[s])
            return z
        u=pred
        for _ in range(20):
            z=rotation([.5*(v+b) for v,b in zip(u,pred)])
            val=[b+w for b,w in zip(pred,z)]
            delta=max(np.max(abs(v-w)) for v,w in zip(val,u))
            u=val
            if delta<1.e-14:
                break
        else:
            raise RuntimeError('Coriolis midpoint failed')
        energy=lambda vel:sum(float((m*v*v).sum()) for m,v in zip(mass,vel))
        start=energy(pred)
        defect=abs(energy(u)-start)/max(start,1.e-20)
        if defect>1.e-10:
            raise RuntimeError('Coriolis term did nonzero work')
        return u,base*self.potential,defect
