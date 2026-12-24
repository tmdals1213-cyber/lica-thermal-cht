"""Closed, fixed Cartesian/embedded-wall two-phase extension of LICA Thermal.

SI units. Staggered velocities are aperture averages. The dual mass is
lumped from the two adjacent physical fluid volumes. Gravity and pressure
use the same face force stencil. Optional surface tension on detached
drops or an explicit static contact-angle model. No phase transfer or LES.
"""
from dataclasses import dataclass
import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import cg, LinearOperator
from .vof import axis_slice as sl, div, mixture_mass_flux
from .vof_momentum import advect_momentum, mean_pairs
from .vof_surface import curvature, capillary_limit


def peak(arrays):
    return max(float(np.max(np.abs(x))) for x in arrays)


@dataclass(frozen=True)
class Phases:
    rho_l: float
    rho_g: float
    mu_l: float
    mu_g: float

    def __post_init__(self):
        p=np.array([self.rho_l,self.rho_g,self.mu_l,self.mu_g],dtype=float)
        if p.shape!=(4,) or not np.isfinite(p).all() or p.min()<=0:
            raise ValueError("Positive finite phase density and dynamic viscosity required")

    def properties(self,a):
        return (self.rho_l*a+self.rho_g*(1-a), self.mu_l*a+self.mu_g*(1-a))


def interior(d):
    return sl(d,slice(1,-1))


class ViscousStress:
    """Implicit symmetric Newtonian stress on the MAC grid.

    D maps free velocities to cell normal strains, edge engineering shear
    strains and tangential gradients at the external walls. K = D.T W D.
    A blocked face has a zero velocity DOF. Edge quadrature uses a lumped
    volume and fluid-volume-weighted harmonic viscosity. This is a first
    cut-wall closure, not a wall-intercept shear reconstruction.
    """
    def __init__(self,grid,free,slip_axes=()):
        self.grid=grid
        self.free=free
        ids=[]
        end=0
        for mask in free:
            a=np.full(mask.shape,-1,dtype=int)
            a[mask]=end+np.arange(mask.sum())
            ids.append(a)
            end+=int(mask.sum())
        if end==0:
            raise ValueError("No interior velocity degrees of freedom")
        blocks=[]
        rows=[];cols=[];values=[]
        count=0
        def block(kind,*entries):
            nonlocal count
            indices=np.arange(entries[0][0].size)+count
            for ind,c in entries:
                valid=ind.ravel()>=0
                rows.append(indices[valid])
                cols.append(ind.ravel()[valid])
                values.append(np.full(valid.sum(),c))
            blocks.append(kind)
            count+=indices.size
        h=grid.dx
        for d in range(3):
            block(('normal',d), (ids[d][sl(d,slice(None,-1))],-1/h[d]),
                  (ids[d][sl(d,slice(1,None))],1/h[d]))
            for k in range(d+1,3):
                terms=[]
                for u,v in ((d,k),(k,d)):
                    field=ids[u][interior(u)]
                    terms.extend([(field[sl(v,slice(None,-1))],-1/h[v]),
                                  (field[sl(v,slice(1,None))],1/h[v])])
                block(('shear',d,k),*terms)
            for k in range(3):
                if d==k or k in slip_axes:
                    continue
                for side in (0,-1):
                    block(('wall',d,k,side),(ids[d][interior(d)][sl(k,side)],2/h[k]))
        self.blocks=blocks
        self.D=coo_matrix((np.concatenate(values),(np.concatenate(rows),np.concatenate(cols))),
                          shape=(count,end)).tocsr()

    def stiffness(self,mu):
        v=self.grid.vol
        weights=[]
        for kind,d,*other in self.blocks:
            if kind=='normal':
                w=2*mu*v
            elif kind=='shear':
                k,=other
                q=mean_pairs(mean_pairs(v,d),k)
                r=mean_pairs(mean_pairs(v/mu,d),k)
                w=np.divide(q*q,r,out=np.zeros_like(q),where=r>0)
            else:
                k,side=other
                w=.5*mean_pairs(mu*v,d)[sl(k,side)]
            weights.append(w.ravel())
        return (self.D.T@diags(np.concatenate(weights))@self.D).tocsr()

    def pack(self,fields):
        return np.concatenate([f[m] for f,m in zip(fields,self.free)])

    def solve(self,u,mass,mu,dt,*,rotor=None):
        b=self.pack(u)
        if not b.any() and rotor is None:
            return u,0.,0
        m=self.pack(mass)
        K=self.stiffness(mu)
        H=diags(m)+dt*K
        rhs=m*b
        if rotor is not None:
            C,force=rotor.operator(mu)
            H=H+dt*C
            rhs+=dt*force
        inv=1/H.diagonal()
        pre=LinearOperator(H.shape,matvec=lambda x:inv*x)
        it=[0]
        def tick(_):
            it[0]+=1
        x,flag=cg(H,rhs,x0=b,M=pre,rtol=2.e-13,atol=0.,maxiter=500,callback=tick)
        if (flag or not np.isfinite(x).all() or
                np.linalg.norm(H@x-rhs)>1.e-11*np.linalg.norm(rhs)):
            raise RuntimeError('Implicit stress solve failed')
        loss=float(x@(K@x))
        work=0.
        if rotor is not None:
            work=rotor.measure(x)
        if loss<0 or x@(m*x)>b@(m*b)+2*dt*work+1.e-11*max(b@(m*b),abs(2*dt*work),1.e-30):
            raise RuntimeError('Viscosity produced energy')
        out=[np.zeros_like(q) for q in u]
        offset=0
        for vel,mask in zip(out,self.free):
            n=int(mask.sum())
            vel[mask]=x[offset:offset+n]
            offset+=n
        return out,loss,it[0]


class ClosedTwoPhase:
    """Two-way VOF, mixture momentum, viscosity and pressure on static cuts.

    'projection' is LICA Thermal's native MovingMassProjection. We solve
    volume continuity by multiplying it by a CONSTANT reference density.
    This does not project or overwrite the physical mass flux from PLIC.
    scale_pressure_corrections rescales linear refinement solves only.
    Both convergence checks always use the returned physical flux.
    """
    def __init__(self,grid,projection,phases,gravity,*,sigma=0.,wetting=None,
                 max_vof_substeps=1,vof_courant=.30,rotor=None,slip_axes=(),rheology=None,
                 rotating_frame=None,scale_pressure_corrections=False):
        if type(scale_pressure_corrections) is not bool:
            raise ValueError('Expected a boolean pressure refinement switch')
        self.scale_pressure_corrections=scale_pressure_corrections
        self.grid=grid
        self.projection=projection
        self.phases=phases
        if type(max_vof_substeps) is not int or not 1<=max_vof_substeps<=256 or not 0<vof_courant<=.5:
            raise ValueError('Invalid VOF subcycling limits')
        self.max_vof_substeps=max_vof_substeps
        self.vof_courant=vof_courant
        self.capillary_dt=capillary_limit(grid,phases,sigma)
        self.sigma=float(sigma)
        self.wetting=wetting
        if wetting is not None and (not self.sigma or wetting.grid is not grid):
            raise ValueError('A wall angle requires matching geometry and positive surface tension')
        if self.sigma and wetting is None and not np.all(grid.eps==1):
            raise ValueError('Capillary contact with a cut wall is unsupported')
        self.g=np.asarray(gravity,dtype=float)
        if self.g.shape!=(3,) or not np.isfinite(self.g).all() or min(grid.shape)<2:
            raise ValueError('Expected 3D acceleration and at least two cells on each axis')
        self.edges=[np.arange(n+1)*dx for n,dx in zip(grid.shape,grid.dx)]
        self.free=[]
        for d,area in enumerate(grid.areas):
            mask=area>0
            mask[sl(d,0)]=False
            mask[sl(d,-1)]=False
            self.free.append(mask)
        if not set(slip_axes).issubset({0,1,2}):
            raise ValueError('Slip axis must be x, y or z')
        self.stress=ViscousStress(grid,self.free,slip_axes)
        self.rotor=rotor
        self.rotating_frame=rotating_frame
        self.rheology=rheology
        if rotor is not None:
            rotor.attach(self.stress)
        # The native pressure operator fixes one gauge per fluid pocket.
        # Keep the same graph when forming a roundoff-compatible RHS.
        labels=np.arange(grid.vol.size).reshape(grid.shape)
        a=[]; b=[]
        for d,mask in enumerate(self.free):
            a.append(labels[sl(d,slice(None,-1))][mask[interior(d)]])
            b.append(labels[sl(d,slice(1,None))][mask[interior(d)]])
        i,j=np.concatenate(a),np.concatenate(b)
        graph=coo_matrix((np.ones(len(i)),(i,j)),shape=(labels.size,)*2)
        _,self.pocket=connected_components(graph,directed=False)
        self.size=np.bincount(self.pocket)

    def zeros(self):
        return [np.zeros_like(a) for a in self.grid.areas]

    def flux(self,u):
        if (len(u)!=3 or any(f.shape!=m.shape or not np.isfinite(f).all()
                             or np.any(f[~m]!=0) for f,m in zip(u,self.free))):
            raise ValueError("Closed walls require zero normal velocity")
        return [a*v for a,v in zip(self.grid.areas,u)]

    def timestep(self,u,ceiling,courant=.30):
        if not (0<courant<=.5 and 0<ceiling and np.isfinite(ceiling)):
            raise ValueError('Positive finite maximum step and Courant in (0,0.5] required')
        ceiling=min(ceiling,self.capillary_dt)
        q=self.flux(u)
        rate=self.grid.flow(q)
        if not rate:
            return ceiling
        if self.max_vof_substeps==1:
            return min(ceiling,courant/rate)
        # Bound outer physical displacement on the background lattice as
        # well as the number of geometric sweeps required on the smallest cut.
        bulk=sum(float(np.max(abs(v)))/h for v,h in zip(u,self.grid.dx))
        return min(ceiling,courant/bulk,self.max_vof_substeps*min(courant,self.vof_courant)/rate)

    def transport(self,a,q,dt,step):
        """Subcycle only the phase transport. Keep the volume flux frozen.

        Integrated face masses are accumulated once on the same stencil.
        No sliver is dropped and no PLIC sweep exceeds its original limit.
        """
        g=self.grid
        if self.max_vof_substeps==1:
            return g.advance(a,q,dt,step=step,wetting=self.wetting)
        outer=g.flow(q)*dt
        n=max(1,int(np.ceil(outer/self.vof_courant-1.e-12)))
        if n>self.max_vof_substeps:
            raise ValueError('Outer step exceeds the configured PLIC subcycle budget')
        y=a
        total=self.zeros()
        log=dict(plic=0,cut_plic=0,flat_donors=0,roundoff_m3=0.,net_out_m3=0.)
        for j in range(n):
            y,parts,info=g.advance(y,q,dt/n,step=step+j,wetting=self.wetting)
            for key in log:
                log[key]+=info[key]
            for acc,f in zip(total,parts):
                acc+=f
        log.update(vof_substeps=n,outer_cut_courant=outer,courant=outer/n,
                   liquid_m3=info['liquid_m3'],
                   defect_m3=float(np.sum((y-a)*g.vol))+log['net_out_m3'])
        return y,total,log

    def dual(self,m):
        values=self.zeros()
        for d,f in enumerate(values):
            f[interior(d)]=mean_pairs(m,d)
        return values

    def project(self,predicted,mass,dt):
        # M du = -dt A (p_R-p_L); corrected Q = A u.
        # Native correction uses dt A_eff / h on reference mass flow.
        # A_eff = rho_ref A^2 h/M. Choose one global scale to fit the ABI.
        grid=self.grid
        q=self.flux(predicted)
        coeff=self.zeros()
        for d,(c,m,a,mask) in enumerate(zip(coeff,mass,grid.areas,self.free)):
            c[mask]=a[mask]**2*grid.dx[d]/m[mask]
        limit=max(float(v.max()*dx/grid.box) for v,dx in zip(coeff,grid.dx))
        ref=.9/limit
        support=[v*ref for v in coeff]
        pressure=np.zeros(grid.shape)
        iterations=0
        initial=peak(q)
        max_shift=0
        linear=0.
        u=predicted
        removed=0.
        for attempt in range(4):
            err=div(q)
            if (np.max(abs(err))<=3.e-12*peak(q)
                    and np.max(abs(err)*grid.inv)*dt<1.e-12):
                break
            if attempt==3:
                raise RuntimeError('Projected cut flow does not meet local continuity')
            # Solve the pressure increment from the actual divergence.
            # The bridge accepts this signed RHS as a difference of two
            # nonnegative arrays. Neither is used as a transported mass.
            # Sum cancellation on a closed graph is relative to circulating
            # flow, not to the tiny residual on a refinement pass.
            net=np.bincount(self.pocket,weights=err.ravel())
            avg=(net/self.size)[self.pocket].reshape(grid.shape)
            removed=max(removed,float(np.max(abs(avg))))
            if removed>128*np.finfo(float).eps*initial:
                raise RuntimeError('Incompatible closed-component volume flux')
            rhs=(err-avg)*(ref*dt)
            # The native PCG has an absolute small-RHS exit. Recover the
            # predictor's order of magnitude on residual solves, then
            # undo the exact binary factor on both linear outputs.
            shift=0
            if self.scale_pressure_corrections and attempt:
                gap=int(np.frexp(initial)[1])-int(np.frexp(np.max(abs(err)))[1])
                shift=min(500,max(0,gap))
                max_shift=max(max_shift,shift)
                rhs=np.ldexp(rhs,shift)
            z,p,info=self.projection.project(self.edges,self.zeros(),dt,
                        np.maximum(-rhs,0.),np.maximum(rhs,0.),support,
                        pressure_kind=(0,)*6,tolerance=2.e-14)
            iterations+=info['iterations']
            linear=max(linear,info['linear_residual'])
            if shift:
                p=np.ldexp(p,-shift)
                z=[np.ldexp(v,-shift) for v in z]
            pressure+=p
            q=[f+v/(ref*dt) for f,v in zip(q,z)]
            u=[np.divide(f,a,out=np.zeros_like(a),where=mask)
               for f,a,mask in zip(q,grid.areas,self.free)]
            q=self.flux(u)
        # Recompute from returned velocities, including wall conditions.
        grid.flow(q)
        log=dict(pcg=iterations,linear=float(linear),passes=attempt,
                 rhs_roundoff_m3_s=removed,
                 continuity=float(np.max(abs(err)*grid.inv*dt)))
        if self.scale_pressure_corrections:
            log['max_pressure_shift']=max_shift
        return u,pressure,log

    def advance(self,a,u,dt,*,step,buoyancy=None,pressure_guess=None):
        grid=self.grid
        if dt>self.capillary_dt:
            raise ValueError('Explicit capillary time step exceeded')
        q=self.flux(u)
        y,liquid,vof=self.transport(a,q,dt,step)
        fluid=self.phases
        phi=mixture_mass_flux(liquid,[dt*v for v in q],fluid.rho_l,fluid.rho_g)
        return self.momentum(a,u,y,phi,dt,vof,buoyancy=buoyancy,pressure_guess=pressure_guess)

    def advance_rotating(self,a,u,dt,*,step,angle_rad,omega_start,omega_end,gravity_lab):
        """One closed step with linearly varying speed about a fixed axis.

        Initial velocity must be expressed in rotor coordinates. The inner
        body is fixed in this frame and the outer housing is stationary in
        the lab. Use log['angle_end_rad'] only after an accepted step.
        """
        from .vof_rotor import RigidFrame
        w=self.rotor
        if w is None or not w.stationary_inside_m or self.rotating_frame is None:
            raise ValueError('Expected inner rotor with a stationary lab-frame housing')
        g=np.asarray(gravity_lab,float)
        if (g.shape!=(3,) or not np.isfinite(g).all()
                or not np.isfinite([dt,angle_rad,omega_start,omega_end]).all()
                or dt<=0 or max(abs(omega_start),abs(omega_end))*dt>.1):
            raise ValueError('Invalid or excessive angular increment')
        midpoint=.5*(omega_start+omega_end)
        acceleration=(omega_end-omega_start)/dt
        theta=angle_rad+dt*(3*omega_start+omega_end)/8.
        ax=w.axis
        cos,sin=np.cos(theta),np.sin(theta)
        gravity=g*cos-np.cross(ax,g)*sin+ax*(ax@g)*(1.-cos)
        frame=RigidFrame(self.grid,w.origin,ax*midpoint,omega_dot=ax*acceleration)
        saved=self.rotating_frame,self.g,w.omega
        try:
            self.rotating_frame,self.g,w.omega=frame,gravity,-midpoint
            b,v,p,log=self.advance(a,u,dt,step=step)
            # The rotating-frame wall power in the stress step belongs to
            # the housing. Report the inner blade's lab torque separately.
            torque=w.impeller_torque(p)
            log.update(angle_mid_rad=float(theta),angle_end_rad=float(angle_rad+dt*midpoint),
                       omega_mid_rad_s=float(midpoint),acceleration_rad_s2=float(acceleration),
                       gravity_mid_m_s2=gravity.tolist(),inner_load_on_fluid_Nm=torque,
                       inner_power_to_fluid_W=torque*midpoint)
            log['relative_casing_torque_Nm']=log.pop('rotor_torque_Nm')
            log['relative_casing_power_W']=log.pop('rotor_power_W')
            return b,v,p,log
        finally:
            self.rotating_frame,self.g,w.omega=saved

    def momentum(self,a,u,y,phi,dt,vof,*,expansion=None,buoyancy=None,pressure_guess=None,
                 surface_law=None,temperature_K=None,solute_fraction=None):
        """Advance momentum using the same integrated mass as the phase update.

        An optional expansion field lifts the nonzero divergence and vent
        condition. The returned velocity is the solenoidal remainder.
        """
        grid=self.grid
        fluid=self.phases
        old=grid.vol*fluid.properties(a)[0]
        rho,mu=fluid.properties(y)
        new=grid.vol*rho
        pred,advection=advect_momentum(u,old,new,phi,apertures=grid.areas)
        mass=self.dual(new)
        surface=None
        if surface_law is not None:
            from .marangoni import resolve
            surface=resolve(self,y,temperature_K,solute_fraction,surface_law,dt)
            vof.update(surface.stats)
            # MAC force is already integrated in N. Apply before the implicit
            # stress solve, with the same dual mass as momentum advection.
            for v,m,force,free in zip(pred,mass,surface.tangent_N,self.free):
                v[free]+=dt*force[free]/m[free]
        if pressure_guess is not None:
            # Incremental projection for a single Boussinesq fluid.
            # Remove constant hydrostatics, apply the old dynamic pressure
            # together with the new buoyant force BEFORE implicit stress.
            if (self.sigma or expansion is not None or buoyancy is None
                    or pressure_guess.shape!=grid.shape or buoyancy.shape!=grid.shape
                    or not np.isfinite([pressure_guess,buoyancy]).all()
                    or np.any(y[grid.active]!=1.)):
                raise ValueError('Incremental pressure requires a full single-phase cavity')
            for d,(v,m,A,mask) in enumerate(zip(pred,mass,grid.areas,self.free)):
                s=interior(d)
                drive=self.g[d]*grid.dx[d]*fluid.rho_l*mean_pairs(buoyancy,d)
                impulse=dt*A[s]*(drive-np.diff(pressure_guess,axis=d))
                v[s]+=np.divide(impulse,m[s],out=np.zeros_like(impulse),where=mask[s])
        if self.rheology is None:
            pred,dissipation,it=self.stress.solve(pred,mass,mu,dt,rotor=self.rotor)
        else:
            from .rheology import solve_viscosity
            pred,dissipation,it,stats=solve_viscosity(self,pred,mass,y,dt)
            vof.update(stats)
        if expansion is not None:
            for v,w,free in zip(pred,expansion,self.free):
                v[free]-=w[free]
                v[~free]=0.
        # Subtract an integrable 1D hydrostatic field per gravity component.
        # This is an exact pressure change of variables. When every layer
        # is uniform the driving residual is identically zero, including
        # on cuts. The layer minimum avoids introducing large compensating
        # accelerations in low-density cells near a tilted interface.
        hydro=np.zeros(grid.shape)
        if self.rotating_frame is not None:
            if expansion is not None or pressure_guess is not None:
                raise ValueError('Rotating frame requires a closed non-incremental projection')
            pred,hydro,err=self.rotating_frame.apply(self,pred,rho,mass,dt)
            vof['coriolis_work_defect']=err
        # Boussinesq density variation belongs only in the gravity term.
        weight=rho
        if buoyancy is not None:
            if (buoyancy.shape!=grid.shape or not np.isfinite(buoyancy).all()
                    or np.any(1+buoyancy<=0)):
                raise ValueError('Expected finite relative gravity-density perturbation')
            weight=rho*(1+buoyancy)
        for d,(v,m,area,mask) in enumerate(zip(pred,mass,grid.areas,self.free)):
            if not self.g[d] or pressure_guess is not None:
                continue
            transverse=tuple(i for i in range(3) if i!=d)
            lo=np.where(grid.active,weight,np.inf).min(axis=transverse,keepdims=True)
            layer=np.where(np.isfinite(lo),lo,fluid.rho_g)
            dp=grid.dx[d]*self.g[d]
            hydro[sl(d,slice(1,None))]+=np.cumsum(dp*mean_pairs(layer,d),axis=d)
            body=area[interior(d)]*dp*mean_pairs(weight-layer,d)
            v[interior(d)]+=dt*np.divide(body,m[interior(d)],out=np.zeros_like(body),
                                          where=mask[interior(d)])
        if self.sigma:
            kappa=(curvature(y,grid) if self.wetting is None
                   else self.wetting.curvature(y))
            # Face force = A sigma kappa (alpha_R-alpha_L).
            # Move its integrable constant-curvature part to pressure.
            jumps=[np.where(self.free[d][interior(d)],np.diff(y,axis=d),0.)
                   for d in range(3)]
            total=sum(abs(j).sum() for j in jumps)
            # Remove only a spatially constant pressure jump. Subtracting
            # sigma(x)*mean(kappa) from pressure creates a false gradient.
            if surface is None or (surface.stats['sigma_min_N_m']==self.sigma
                                   and surface.stats['sigma_max_N_m']==self.sigma):
                k0=sum((k*abs(j)).sum() for k,j in zip(kappa,jumps))/total if total else 0.
                hydro+=self.sigma*k0*y
                impulse=(dt*self.sigma*(k-k0) for k in kappa)
            else:
                jump=surface.pressure_jump(kappa)
                p0=sum((p*abs(j)).sum() for p,j in zip(jump,jumps))/total if total else 0.
                hydro+=p0*y
                impulse=(dt*(p-p0) for p in jump)
            for d,(dp,j,v,m,area) in enumerate(zip(impulse,jumps,pred,mass,grid.areas)):
                s=interior(d)
                force=dp*j*area[s]
                v[s]+=np.divide(force,m[s],out=np.zeros_like(force),where=self.free[d][s])
        after,p,log=self.project(pred,mass,dt)
        if pressure_guess is not None:
            p+=pressure_guess
        if self.rotor is not None:
            log.update(self.rotor.last)
        p[grid.active]+=hydro[grid.active]
        ke=lambda vel:.5*sum(float(np.sum(m*f*f)) for m,f in zip(mass,vel))
        if ke(after)>ke(pred)*(1.+1.e-10):
            raise RuntimeError('Pressure projection increased kinetic energy')
        log.update(vof,**advection,kinetic_J=ke(after),dissipation_W=dissipation,
                   stress_iterations=it,peak_velocity_m_s=peak(after),
                   max_cell_mass_defect_kg=float(abs(new-old+div(phi)).max()))
        return y,after,p,log
