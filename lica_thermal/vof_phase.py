"""Vented, low-speed evaporation/condensation on stationary LICA cut cells.

Gas is a constant-density binary mixture. A single temperature is stored
per open cell. The high-y vent is the only external mass boundary.
"""
from dataclasses import dataclass, field
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
from .vof import axis_slice as sl, div, youngs
from .vof_flow import interior
from .vof_wetting import plane,unit
from .wet_surface import vapor_fraction
from .phase_change import phase_transfer


@dataclass(frozen=True)
class AirWater:
    reservoir_K: float
    reservoir_RH: float
    pressure_Pa: float=101325.
    cp_l: float=4180.
    cp_g: float=1005.
    k_l: float=.60
    k_g: float=.026
    diffusivity: float=2.5e-5
    latent: float=2.45e6
    reference_K: float=273.15
    flat_film_conduction: bool=field(default=False, kw_only=True)
    flat_film_jump: bool=field(default=False, kw_only=True)
    flat_film_vapor: bool=field(default=False, kw_only=True)

    def __post_init__(self):
        if not isinstance(self.flat_film_vapor, bool) or (self.flat_film_vapor and not self.flat_film_jump):
            raise ValueError("flat_film_vapor requires a boolean and flat_film_jump when enabled")
        if not isinstance(self.flat_film_conduction, bool):
            raise ValueError("flat_film_conduction must be a boolean")
        if not isinstance(self.flat_film_jump, bool) or (self.flat_film_jump and not self.flat_film_conduction):
            raise ValueError("flat_film_jump requires a boolean and flat_film_conduction when enabled")


@dataclass
class ThermoState:
    alpha: np.ndarray
    solenoidal: list
    expansion: list
    temperature: np.ndarray
    vapor: np.ndarray

    def velocity(self):
        return [u+w for u,w in zip(self.solenoidal,self.expansion)]


class FaceFront:
    """Interfacial sources on open faces shared by almost pure phases.

    A mixed cell within the narrow switching band can own just one such
    face. An exactly pure cell can meet multiple pure neighbours. A film
    law uses T on the liquid side, Y on the gas side, and the open area.
    There is no artificial seed volume or change to the initial alpha.
    """
    def __init__(self,g,a,tol=1.e-4):
        ids=np.arange(a.size).reshape(a.shape)
        self.shape=a.shape
        arrays=[]
        for d,area in enumerate(g.areas):
            left=sl(d,slice(None,-1))
            right=sl(d,slice(1,None))
            diff=a[left]-a[right]
            open_area=area[interior(d)]
            mask=(abs(diff)>=1-tol)&(open_area>0)
            if not mask.any():
                continue
            sign=np.sign(diff[mask])
            i,j=ids[left][mask],ids[right][mask]
            face=np.arange(area.size).reshape(area.shape)[interior(d)][mask]
            arrays.append((np.where(sign>0,i,j),np.where(sign>0,j,i),
                           np.full_like(i,d),face,sign,open_area[mask]))
        if arrays:
            l,r,d,fi,s,ar=[np.concatenate(q) for q in zip(*arrays)]
            count=np.bincount(np.r_[l,r],minlength=a.size)
            # Keep multi-face mixed cells on the standard cut PLIC path.
            exact=(a.flat[l]==1)&(a.flat[r]==0)
            use=exact|((count[l]==1)&(count[r]==1))
            self.l,self.r,self.axis,self.fi,self.sign,self.area=(
                x[use] for x in (l,r,d,fi,s,ar))
        else:
            self.l=self.r=self.axis=self.fi=np.array([],dtype=int)
            self.sign=self.area=np.array([],float)
        self.gap=.5*g.dx[self.axis]
        self.void=g.vol.flat[self.l]*(1.-a.flat[self.l])
        self.wet=g.vol.flat[self.r]*a.flat[self.r]
        self.owned=np.zeros(a.shape,bool)
        self.owned.flat[self.l]=True
        self.owned.flat[self.r]=True

    def scatter(self,values,*,liquid=False):
        dest=self.l if liquid else self.r
        out=np.zeros(self.shape)
        np.add.at(out.ravel(),dest,values)
        return out

    def displace(self,fl,dm,rl):
        """Remap subcell volume conservatively across a shared face.

        Phase conversion is accounted in the gas-side control volume.
        Evaporation first consumes liquid there, then draws liquid from
        the neighbour. Condensation fills any neighbouring void first.
        Gas counter-displacement is obtained by total minus liquid flux.
        """
        if not self.l.size:
            return fl
        shift=np.maximum(-dm/rl-self.wet,0.)-np.minimum(np.maximum(dm/rl,0.),self.void)
        result=[q.copy() for q in fl]
        for d,q in enumerate(result):
            mask=self.axis==d
            q.flat[self.fi[mask]]+=self.sign[mask]*shift[mask]
        return result


def interface_area(flow,a):
    """Total resolved area, with shared faces booked on the gas side."""
    face=FaceFront(flow.grid,a)
    return _plic_area(flow,a,face.owned)+face.scatter(face.area)


def _plic_area(flow,a,omit):
    """Recover area from the derivative of PLIC volume with plane offset."""
    g=flow.grid
    selected=(a>1.e-7)&(a<1.-1.e-7)&g.active&~omit
    area=np.zeros_like(g.vol)
    if not selected.any():
        return area
    normals=youngs(a,g.eps)
    if flow.wetting is not None:
        flow.wetting.orient(a,normals,selected)
    n=unit(normals[selected]/g.dx)
    if (np.linalg.norm(n,axis=1)<.9).any():
        raise ValueError('Unresolved phase-change interface normal')
    delta=np.minimum(1.e-5,.05*np.minimum(a[selected],1.-a[selected]))
    b=a.copy()
    b[selected]-=delta
    vec,lo,_=plane(g,b,selected,n)
    b[selected]+=2*delta
    _,hi,_=plane(g,b,selected,n)
    area[selected]=g.vol[selected]*2*delta*np.linalg.norm(vec/g.dx,axis=1)/(hi-lo)
    if not np.isfinite(area).all() or area.min()<0:
        raise RuntimeError('Invalid reconstructed area')
    return area


def links(g,fraction):
    """Shared face support, blocked when either side has no carrier."""
    faces=[]
    for d,area in enumerate(g.areas):
        x=np.zeros_like(area)
        x[interior(d)]=np.minimum(fraction[sl(d,slice(None,-1))],fraction[sl(d,slice(1,None))])
        if d==1:
            x[:,-1,:]=fraction[:,-1,:]
        faces.append(area*x)
    return faces


def thermal_conductance(g,b,s,fluid,dt):
    """Integrated thermal coefficients, including the high-y reservoir."""
    kcell=s.k_g+(s.k_l-s.k_g)*b
    conduction=[]
    for d,(area_d,h) in enumerate(zip(g.areas,g.dx)):
        if d==1 and s.flat_film_conduction:
            from .film_heat import normal_resistance
            v=normal_resistance(g,b,s,fluid).conductance(g,dt)
        else:
            l,r=kcell[sl(d,slice(None,-1))],kcell[sl(d,slice(1,None))]
            v=np.zeros_like(area_d)
            v[interior(d)]=2*dt*area_d[interior(d)]/(h*(1/l+1/r))
            if d==1:
                v[:,-1,:]=2*dt*s.k_g*area_d[:,-1,:]/h
        conduction.append(v)
    return conduction


def implicit_scalar(old,store0,store,integrals,conductance,boundary,load,sink,*,second=None):
    """Integrated FV equation, positive outflow and implicit donor transport.

    Boundary value on upper y only. Returns net outward transported quantity
    including diffusion so balances can be checked independently.
    """
    ids=np.arange(old.size).reshape(old.shape)
    b=(old*store0+load).copy()
    diag=(store+sink).copy()
    rows=[]; cols=[]; nums=[]
    for d,(f,k) in enumerate(zip(integrals,conductance)):
        left,right=sl(d,slice(None,-1)),sl(d,slice(1,None))
        adv=f[interior(d)]
        kl=k[interior(d)]+np.maximum(adv,0.)
        kr=k[interior(d)]-np.minimum(adv,0.)
        if second is not None:
            # Opposing phase fluxes require separate upwind states.
            kl+=np.maximum(second[d][interior(d)],0.)
            kr-=np.minimum(second[d][interior(d)],0.)
        diag[left]+=kl
        diag[right]+=kr
        rows.extend((ids[left].ravel(),ids[right].ravel()))
        cols.extend((ids[right].ravel(),ids[left].ravel()))
        nums.extend((-kr.ravel(),-kl.ravel()))
    adv=integrals[1][:,-1,:]
    if second is not None:
        if np.any(second[1][:,-1,:]):
            raise ValueError('Liquid cannot cross the gas vent')
    heat=conductance[1][:,-1,:]
    diag[:,-1,:]+=heat+np.maximum(adv,0.)
    b[:,-1,:]+=(heat-np.minimum(adv,0.))*boundary
    fixed=diag==0.
    if np.any(b[fixed]!=0.):
        raise ValueError('Unresolved storage or material vanished in one step')
    diag[fixed]=1.
    rows.append(ids.ravel());cols.append(ids.ravel());nums.append(diag.ravel())
    mat=coo_matrix((np.concatenate(nums),(np.concatenate(rows),np.concatenate(cols))),
                   shape=(old.size,old.size)).tocsc()
    mat.eliminate_zeros()
    x=spsolve(mat,b.ravel()).reshape(old.shape)
    if not np.isfinite(x).all():
        raise RuntimeError('Implicit scalar solve failed')
    x[fixed]=old[fixed]
    top=x[:,-1,:]
    out=np.sum(np.maximum(adv,0.)*top+np.minimum(adv,0.)*boundary+heat*(top-boundary))
    return x,float(out)


class PhaseStepLimit(ValueError):
    """The physical timestep must be reduced for this local state."""


class VentedPhaseChange:
    """Use the existing geometric transport, native pressure and MAC momentum.

    The velocity lift is solved in connected gas only. Its flux carries no
    liquid. The other velocity is solenoidal and transports the PLIC surface.
    A phase change must fit inside the recipient cell during one step.
    """
    def __init__(self,flow,thermal,*,surface_law=None):
        self.flow=flow
        self.surface_law=surface_law
        if surface_law is not None and flow.sigma<=0:
            raise ValueError('Set a positive reference surface tension first')
        self.g=flow.grid
        self.prop=thermal
        self.fluid=flow.phases
        s=thermal
        v=[s.cp_l,s.cp_g,s.k_l,s.k_g,s.diffusivity,s.latent,s.pressure_Pa]
        if not np.isfinite(v).all() or min(v)<=0 or self.fluid.rho_l<=self.fluid.rho_g:
            raise ValueError('Positive SI properties and denser liquid required')
        self.inlet=float(vapor_fraction(s.reservoir_K,s.reservoir_RH,s.pressure_Pa))
        if not self.g.areas[1][:,-1,:].any():
            raise ValueError('An open high-y gas vent is required')

    def solvent_activity(self,state,adv,liquid_m3,dt):
        """Optional cellwise equilibrium correction. Pure water has unit activity."""
        return None

    def _lift(self,expansion,support,dt):
        # Signed change of volume, in m³. Native pressure corrects a zero
        # predictor to divergence = expansion/dt with a vent gauge.
        if not np.any(expansion):
            return self.flow.zeros(),0
        rho=self.fluid.rho_g
        corr,p,log=self.flow.projection.project(
            self.flow.edges,self.flow.zeros(),dt,rho*np.maximum(expansion,0.),
            rho*np.maximum(-expansion,0.),support,
            pressure_kind=(0,0,0,1,0,0),tolerance=2.e-13)
        volumes=[v/rho for v in corr]
        defect=div(volumes)-expansion
        if np.max(abs(defect))>2.e-9*np.max(abs(expansion)):
            raise RuntimeError('Gas expansion did not close')
        return volumes,log['iterations']

    def advance_limited(self,state,ceiling,*,step,external_W=None,
                        max_retries=8,max_expansion_fraction=.25):
        """Accept one controlled step. The caller advances by accepted_dt_s.

        No change to input fields on failed attempts. Only tagged local
        timestep restrictions are retried. Bad physics, disconnected gas
        and budget errors remain visible to the caller.
        """
        if (type(max_retries) is not int or not 0<=max_retries<=24
                or not 0<max_expansion_fraction<=1):
            raise ValueError('Invalid adaptive controls')
        dt=self.flow.timestep(state.solenoidal,ceiling)
        for n in range(max_retries+1):
            try:
                result=self.advance(state,dt,step=step,external_W=external_W,
                                    max_expansion_fraction=max_expansion_fraction)
            except PhaseStepLimit:
                if n==max_retries:
                    raise
                dt*=.5
                continue
            result[-1].update(accepted_dt_s=dt,phase_retries=n)
            return result

    def advance(self,state,dt,*,step,external_W=None,max_expansion_fraction=None):
        f,g,s=self.flow,self.g,self.prop
        if max_expansion_fraction is not None and not 0<max_expansion_fraction<=1:
            raise ValueError('Invalid volume source limit')
        rl,rg=self.fluid.rho_l,self.fluid.rho_g
        a,t,y=state.alpha,state.temperature,state.vapor
        if (not np.isfinite(dt) or dt<=0 or dt>f.capillary_dt or t.shape!=g.shape or y.shape!=g.shape
                or not np.isfinite([t,y]).all() or y.min()<0 or y.max()>1):
            raise ValueError('Invalid thermodynamic fields or capillary step')
        power=np.zeros_like(g.vol) if external_W is None else np.asarray(external_W,dtype=float)
        if power.shape!=g.shape or not np.isfinite(power).all() or np.any(power[~g.active]):
            raise ValueError('Heat input must be finite watts per fluid cell')
        q=f.flux(state.solenoidal)
        adv,fl,vof=f.transport(a,q,dt,step)
        # PLIC roundoff traces can propagate to the last row. Keep their
        # mass in storage and reject resolved liquid at the gas-only vent.
        vent_tol=64*np.finfo(float).eps
        if np.any(adv[:,-1,:]>vent_tol):
            raise ValueError('Gas vent occupied by liquid')
        activity=self.solvent_activity(state,adv,fl,dt)
        if activity is not None:
            if (activity.shape!=g.shape or not np.isfinite(activity).all()
                    or np.any(activity<0.) or np.any(activity>1.)):
                raise ValueError('Invalid solvent activity')
            if np.any(adv>0):
                vof['min_solvent_activity']=float(activity[adv>0].min())
        front=FaceFront(g,adv)
        area=_plic_area(f,adv,front.owned)
        if s.flat_film_vapor:
            from .film_vapor import vapor_paths
            gap,face_gap,normal=vapor_paths(g,adv,area,front)
            K=dt*rg*s.diffusivity*area/gap
            Kface=dt*rg*s.diffusivity*front.area/face_gap
        else:
            # Cell-centre-to-interface gas film closure for unresolved diffusion.
            K=dt*rg*s.diffusivity*area/(.5*g.dx.min())
            Kface=dt*rg*s.diffusivity*front.area/front.gap
        Ktotal=K+front.scatter(Kface)
        if not Ktotal.any() and np.any(adv>0) and np.any((adv<1)&g.active):
            raise ValueError('No connected resolved interface')
        active=K>0
        jump=None
        if s.flat_film_jump:
            from .film_heat import FlatInterfaceHeat
            jump=FlatInterfaceHeat(g,adv,s,self.fluid)
            count=active+front.scatter(np.ones_like(front.area),liquid=True)
            if np.any(count.sum(axis=1)!=1) or np.any(front.axis!=1) or np.any(front.sign!=1):
                raise ValueError('Expected one upward liquid-to-gas interface per column')
        gas=links(g,1-adv)
        gasdiff=[dt*rg*s.diffusivity*v/h for v,h in zip(gas,g.dx)]
        gasdiff[1][:,-1,:]*=2.
        if s.flat_film_vapor:
            gasdiff[1]=dt*rg*s.diffusivity*normal
        capacity=lambda x:g.vol*(s.cp_l*rl*x+s.cp_g*rg*(1-x))
        cap0=capacity(a)
        gas0=(1-a)*rg*g.vol
        initial_T=t-s.reference_K
        local=np.zeros_like(g.vol)
        facial=np.zeros_like(front.area)
        T=t.copy()
        total_pcg=0
        previous=None
        for it in range(1,41):
            dm=local+front.scatter(facial)
            latent=s.latent*(local+front.scatter(facial,liquid=True))
            liquid=front.displace(fl,facial,rl)
            transfer=phase_transfer(dm/dt,dt,rl,rg,s.latent)
            remap=div([q-r for q,r in zip(liquid,fl)]) if front.l.size else 0.
            b=adv+(transfer.liquid_m3-remap)*g.inv
            if b.min()<-2.e-14 or b.max()>1.+2.e-14:
                raise PhaseStepLimit('Reduce dt before phase exhaustion')
            b=np.clip(b,0.,1.)
            if np.any(b[:,-1,:]>vent_tol):
                raise ValueError('Phase transfer reached gas vent')
            lift,n=self._lift(transfer.expansion_m3,gas,dt)
            total_pcg+=n
            fg=[rg*(v*dt+d-l) for v,d,l in zip(q,lift,liquid)]
            phi=[rl*l+z for l,z in zip(liquid,fg)]
            heat=[s.cp_g*z for z in fg]
            liquid_heat=[s.cp_l*rl*l for l in liquid]
            # Use one interface geometry for both sides of the jump and
            # the gas transfer law. Storage still uses the updated volumes.
            conduction=thermal_conductance(g,adv if jump is not None else b,s,self.fluid,dt)
            if jump is not None:
                column_J=latent.sum(axis=1)
                latent=jump.distribute(column_J)
            cap=capacity(b)
            temp,out_h=implicit_scalar(initial_T,cap0,cap,heat,conduction,
                       s.reservoir_K-s.reference_K,latent+dt*power,np.zeros_like(a),second=liquid_heat)
            T=temp+s.reference_K
            equilibrium_T=T
            if jump is not None:
                interface_K=jump.temperature(T,column_J,dt)
                equilibrium_T=np.broadcast_to(interface_K[:,None,:],T.shape)
            ys=np.zeros_like(a)
            ys[active]=vapor_fraction(equilibrium_T[active],1. if activity is None else activity[active],s.pressure_Pa)
            gas1=(1-b)*rg*g.vol
            sat=vapor_fraction(equilibrium_T.flat[front.l],1. if activity is None else activity.flat[front.l],s.pressure_Pa)
            load=K*ys+front.scatter(Kface*sat)
            Y,out_y=implicit_scalar(y,gas0,gas1,fg,gasdiff,self.inlet,load,Ktotal)
            target=K*(Y-ys)
            face_target=Kface*(Y.flat[front.r]-sat)
            delta=float(abs(target-local).sum()+abs(face_target-facial).sum())
            scale=float(abs(target).sum()+abs(face_target).sum())
            if delta<=max(2.e-10*scale,2.e-15*float(gas0.sum())):
                break
            if s.flat_film_vapor:
                from .film_vapor import transfer_weight
                residual=np.r_[target[active]-local[active],face_target-facial]
                weight=transfer_weight(previous,residual)
                previous=(residual,weight)
                local+=weight*(target-local)
                facial+=weight*(face_target-facial)
            else:
                local=.75*target+.25*local
                facial=.75*face_target+.25*facial
        else:
            raise PhaseStepLimit('Coupled thermal and vapor iteration did not converge')
        source_cfl=float(np.max(np.abs(transfer.expansion_m3)*g.inv))
        if max_expansion_fraction is not None and source_cfl>max_expansion_fraction:
            raise PhaseStepLimit('Volume source exceeds requested fraction of cell volume')
        if jump is not None:
            from .vof_film import flat_layer_depths
            flat_layer_depths(g,b)
            vof.update(min_interface_K=float(interface_K.min()),max_interface_K=float(interface_K.max()))
        # Y has no physical value at zero remaining gas mass. A residual
        # through-flux of a few ulps can otherwise define a spurious ratio
        # in a pure liquid cell. Never clip or alter a gas-bearing cell.
        dry=(gas1==0.)
        Y[dry]=y[dry]
        if Y.min()<0. or Y.max()>1.:
            raise PhaseStepLimit('Vapor bound violated. Reduce step')
        exp_u=[np.divide(v,dt*ar,out=np.zeros_like(v),where=ar>0)
               for v,ar in zip(lift,g.areas)]
        options={} if self.surface_law is None else dict(surface_law=self.surface_law,temperature_K=T)
        b,u,p,log=f.momentum(a,state.velocity(),b,phi,dt,vof,expansion=exp_u,**options)
        new=ThermoState(b,u,exp_u,T,Y)
        flux=[dt*ar*v for v,ar in zip(new.velocity(),g.areas)]
        e=float(np.sum(cap*temp-cap0*initial_T)+out_h-transfer.latent_J.sum()-power.sum()*dt)
        vap=float(np.sum(gas1*Y-gas0*y)+out_y+dm.sum())
        liq=float(np.sum((b-a)*g.vol)*rl-dm.sum())
        vol=float(np.max(abs(div(flux)-transfer.expansion_m3)*g.inv))
        log.update(iterations=it,gas_pcg=total_pcg,transfer_kg=float(dm.sum()),
                   liquid_m3=float(np.sum(g.vol*b)),area_m2=float(area.sum()+front.area.sum()),
                   face_count=len(front.area),face_area_m2=float(front.area.sum()),
                   min_active_Y=float(Y[~dry].min()),max_active_Y=float(Y[~dry].max()),
                   face_transfer_kg=float(facial.sum()),transfer_iteration_defect_kg=delta,
                   max_vent_alpha=float(b[:,-1,:].max()),
                   latent_J=float(transfer.latent_J.sum()),vent_m3=float(lift[1][:,-1,:].sum()),
                   expansion_m3=float(transfer.expansion_m3.sum()),vapor_out_kg=out_y,
                   sensible_out_J=out_h,energy_defect_J=e,vapor_defect_kg=vap,
                   liquid_defect_kg=liq,volume_source_residual=vol,
                   max_lift_courant=source_cfl)
        if (vol>1.e-9 or abs(e)>1.e-10*max(1.,np.sum(abs(cap*temp)))
                or abs(vap)>1.e-10*gas0.sum() or abs(liq)>1.e-10*rl*g.vol.sum()):
            raise RuntimeError('Energy, water or expansion balance failed')
        return new,p,log
