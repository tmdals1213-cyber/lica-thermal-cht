"""Optional, cellwise backward-Euler audit for the fixed-grid vented VOF solver.

Replay the old-state geometric sweep and any enabled activity predictor.
Do not re-solve pressure, temperature or vapor.
The phase transfer is inferred from the accepted T and Y. Consequently the
defects also include the finite nonlinear iteration tolerance. SI quantities
are extensive over the physical step. Positive transfer means condensation.
"""
import numpy as np
from . import vof_phase
from .vof import div, axis_slice as sl
from .vof_flow import interior
from .wet_surface import vapor_fraction


def _transport(x,advection,diffusion,boundary):
    """Net integrated outward scalar transport, with the high-y vent."""
    flux=[]
    for d,(mass,k) in enumerate(zip(advection,diffusion)):
        left=x[sl(d,slice(None,-1))]
        right=x[sl(d,slice(1,None))]
        f=mass[interior(d)]
        q=np.zeros_like(mass)
        q[interior(d)]=f*np.where(f>=0.,left,right)+k[interior(d)]*(left-right)
        if d==1:
            f=mass[:,-1,:]
            q[:,-1,:]=f*np.where(f>=0.,x[:,-1,:],boundary)+k[:,-1,:]*(x[:,-1,:]-boundary)
        flux.append(q)
    return div(flux)


def local_balance(pc,old,new,dt,*,step,operators=vof_phase,external_W=None):
    """Read two consecutive states of one accepted step, never a multi-step retry.

    Pass the matching operator module for an isolated switching-band trial.
    Production calls use the original face stencil. Returns cell fields plus
    two index arrays and the signed face transfer for junction diagnostics.
    """
    if not isinstance(pc,operators.VentedPhaseChange):
        raise TypeError('Pass the phase operators used for this step')
    if not np.isfinite(dt) or dt<=0:
        raise ValueError('Positive finite dt required')
    f,g,s=pc.flow,pc.g,pc.prop
    rl,rg=pc.fluid.rho_l,pc.fluid.rho_g
    power=np.zeros_like(g.vol) if external_W is None else np.asarray(external_W,dtype=float)
    if power.shape!=g.shape or not np.isfinite(power).all() or np.any(power[~g.active]):
        raise ValueError('Heat input must be finite watts per fluid cell')
    for state in (old,new):
        for x in (state.temperature,state.vapor,state.alpha):
            if x.shape!=g.shape or not np.isfinite(x).all():
                raise ValueError('Invalid cell state')
    q=f.flux(old.solenoidal)
    adv,fl,_=f.transport(old.alpha,q,dt,step)
    if hasattr(operators,'band_geometry'):
        front,area,gap=operators.band_geometry(f,adv,operators.FaceFront,operators._plic_area)
    else:
        front=operators.FaceFront(g,adv)
        area=operators._plic_area(f,adv,front.owned)
        gap=.5*g.dx.min()
    face_gap=front.gap
    if s.flat_film_vapor:
        from .film_vapor import vapor_paths
        gap,face_gap,normal=vapor_paths(g,adv,area,front)
    T,Y=new.temperature,new.vapor
    equilibrium_T=T
    jump=None
    if s.flat_film_jump:
        from .film_heat import FlatInterfaceHeat
        jump=FlatInterfaceHeat(g,adv,s,pc.fluid)
        # Recover the source independently of the Picard iterates. An
        # internal vertical displacement cancels in the column integral.
        energy=(rl*s.latent)*((new.alpha-adv)*g.vol).sum(axis=1)
        if s.flat_film_vapor:
            # A thin gas segment amplifies roundoff in alpha_new-alpha_old
            # through the short vapor resistance. Infer heat independently
            # from the volume lift and retain the liquid estimate below.
            alpha_energy=energy
            lift=div([dt*ar*u for ar,u in zip(g.areas,new.expansion)])
            energy=s.latent*lift.sum(axis=1)/(1./rl-1./rg)
        interface_K=jump.temperature(T,energy,dt)
        equilibrium_T=np.broadcast_to(interface_K[:,None,:],T.shape)
    active=area>0.
    driving=np.zeros_like(area)
    activity=pc.solvent_activity(old,adv,fl,dt)
    cell_activity=1. if activity is None else activity[active]
    face_activity=1. if activity is None else activity.flat[front.l]
    driving[active]=Y[active]-vapor_fraction(equilibrium_T[active],cell_activity,s.pressure_Pa)
    factor=dt*rg*s.diffusivity
    dm_cell=factor*area*driving/gap
    dm_face=factor*front.area/face_gap*(
        Y.flat[front.r]-vapor_fraction(equilibrium_T.flat[front.l],face_activity,s.pressure_Pa))
    dm_gas=dm_cell+front.scatter(dm_face)
    heat_J=s.latent*(dm_cell+front.scatter(dm_face,liquid=True))
    if jump is not None:
        heat_J=jump.distribute(heat_J.sum(axis=1))
    liquid=front.displace(fl,dm_face,rl)
    ml=[rl*x for x in liquid]
    mg=[rg*(dt*(v+a*w)-l) for v,a,w,l in zip(q,g.areas,new.expansion,liquid)]
    gas=operators.links(g,1.-adv)
    diff=[factor*ar/h for ar,h in zip(gas,g.dx)]
    diff[1][:,-1,:]*=2.
    if s.flat_film_vapor:
        diff[1]=factor*normal
    conduct=[]
    thermal_alpha=adv if jump is not None else new.alpha
    k=s.k_l*thermal_alpha+s.k_g*(1.-thermal_alpha)
    for d,ar in enumerate(g.areas):
        left,right=k[sl(d,slice(None,-1))],k[sl(d,slice(1,None))]
        c=np.zeros_like(ar)
        c[interior(d)]=dt*ar[interior(d)]/g.dx[d]*(2.*left*right/(left+right))
        if d==1:
            c[:,-1,:]=dt*ar[:,-1,:]*2.*s.k_g/g.dx[d]
            if s.flat_film_conduction:
                from .film_heat import normal_resistance
                c=normal_resistance(g,thermal_alpha,s,pc.fluid).conductance(g,dt)
        conduct.append(c)
    def stored(z):
        l=g.vol*rl*z.alpha
        b=g.vol*rg*(1.-z.alpha)
        return l,b,b*z.vapor,(s.cp_l*l+s.cp_g*b)*(z.temperature-s.reference_K)
    dl,dg,dv,de=(b-a for a,b in zip(stored(old),stored(new)))
    theta=T-s.reference_K
    hgas=_transport(theta,[s.cp_g*x for x in mg],conduct,s.reservoir_K-s.reference_K)
    hliq=_transport(theta,[s.cp_l*x for x in ml],f.zeros(),0.)
    vapor=_transport(Y,mg,diff,pc.inlet)
    rho0=pc.fluid.properties(old.alpha)[0]
    rho1=pc.fluid.properties(new.alpha)[0]
    fields=dict(
        density_kg_m3=rho1,delta_density_kg_m3=rho1-rho0,
        mixture_kg=g.vol*(rho1-rho0)+div([u+v for u,v in zip(ml,mg)]),
        liquid_kg=dl+div(ml)-dm_gas,gas_kg=dg+div(mg)+dm_gas,
        vapor_kg=dv+vapor+dm_gas,
        sensible_J=de+hgas+hliq-dt*power-heat_J,
        latent_source_J=heat_J,cell_transfer_kg=dm_cell,
        face_transfer_kg=dm_face,liquid_index=front.l,gas_index=front.r)
    if s.flat_film_vapor:
        fields.update(column_alpha_J=alpha_energy,column_expansion_J=energy)
    if not all(np.isfinite(v).all() for v in fields.values()):
        raise RuntimeError('Nonfinite reconstructed balance')
    return fields
