"""Fixed-end-time balance on a closed, liquid-filled, fixed-axis rotor.

The stress probe is local to a dedicated verification object. By default it
only records the two sides of the viscous solve. With a nonzero early share
it moves that fraction of the Euler impulse ahead of stress, undoing the
shift before the solver applies the full impulse. Valid for constant mass,
no body force except rotation, and a fixed grid in rotor coordinates.
"""
import numpy as np
from .rotor_balance import face_map, _ratio


def _s(axis, start=None, end=None):
    z=[slice(None)]*3
    z[axis]=slice(start,end)
    return tuple(z)


def donor_budget(flow, u0, transported):
    """Reassemble advective force by *fluxes*, independently of the implicit solve.

    Shared edges contribute opposite impulses. Closed dual neighbours have
    zero velocity, but an upwind exchange with them can still remove energy.
    Returns N, W, W. The last term measures dual-flux imbalance work.
    """
    rho=flow.phases.rho_l
    out=flow.zeros()
    sink=imbalance=0.
    for d,v in enumerate(transported):
        inside=_s(d,1,-1)
        for k,(area,speed) in enumerate(zip(flow.grid.areas,u0)):
            q=area*speed*rho
            flux=.5*(q[_s(d,None,-1)]+q[_s(d,1)])
            if d==k:
                both=v
            else:
                pad=[(0,0)]*3
                pad[k]=(1,1)
                both=np.pad(v[inside],pad,mode='edge')
            left=both[_s(k,None,-1)]
            right=both[_s(k,1)]
            up=np.where(flux>=0.,left,right)
            out[d][inside]-=np.diff(flux*up,axis=k)
            sink+=.5*np.sum(abs(flux)*(right-left)**2)
            imbalance+=.5*np.sum(flux*(right**2-left**2))
    return flow.stress.pack(out),float(sink),float(imbalance)


class _Probe:
    def __init__(self,stress,increment):
        self.stress=stress
        self.shift=increment

    def solve(self,u,mass,mu,dt,*,rotor):
        self.advected=u
        source=u if self.shift is None else [a+b for a,b in zip(u,self.shift)]
        self.before=self.stress.pack(source)
        v,loss,it=self.stress.solve(source,mass,mu,dt,rotor=rotor)
        self.after=self.stress.pack(v)
        if self.shift is not None:
            v=[a-b for a,b in zip(v,self.shift)]
        return v,loss,it


def _levers(flow):
    wall=flow.rotor
    g=flow.grid
    lever=flow.zeros()
    for d,(z,mask) in enumerate(zip(lever,flow.free)):
        r=(np.argwhere(mask)+.5)*g.dx-wall.origin
        r[:,d]-=.5*g.dx[d]
        z[mask]=np.cross(wall.axis,r)[:,d]
    return lever


def _stress_moments(flow,h):
    """Rows of -h.T K grouped by stencil completeness, uniform liquid only."""
    S=flow.stress
    D=S.D
    v=flow.grid.vol
    mu=flow.phases.mu_l
    def average(x,d):
        return .5*(x[_s(d,None,-1)]+x[_s(d,1)])
    weights=[]
    expected=[]
    for kind,d,*extra in S.blocks:
        if kind=='normal':
            weight=2*mu*v
            count=2
        elif kind=='shear':
            weight=mu*average(average(v,d),extra[0])
            count=4
        else:
            k,side=extra
            weight=.5*mu*np.take(average(v,d),side,axis=k)
            count=1
        weights.append(weight.ravel())
        expected.append(np.full(weight.size,count))
    expected=np.concatenate(expected)
    actual=np.diff(D.indptr)
    partial=actual<expected
    select={'normal_blocked':(expected==2)&partial,
            'shear_blocked':(expected==4)&partial,
            'complete':(expected>1)&~partial,
            'box_wall':expected==1}
    leverage=-(D@h)*np.concatenate(weights)
    return {name:D.T@(leverage*mask) for name,mask in select.items()}


def _step(flow,fill,u,step,angle,dt,w0,w1,beta,geom):
    wall,g,S=flow.rotor,flow.grid,flow.stress
    M,h,lever,B,cm,rcell,K,stress_rows=geom
    omega=.5*(w0+w1)
    alpha=(w1-w0)/dt
    x0=S.pack(u)
    early=[-beta*(w1-w0)*r for r in lever] if beta else None
    record=_Probe(S,early)
    flow.stress=record
    try:
        y,v,p,log=flow.advance_rotating(fill,u,dt,step=step,angle_rad=angle,
            omega_start=w0,omega_end=w1,gravity_lab=[0.,0.,0.])
    finally:
        flow.stress=S
    if not np.array_equal(y,fill):
        raise RuntimeError('Uniform phase assumption violated')
    x1=S.pack(v)
    xa=S.pack(record.advected)
    xb,xc=record.before,record.after
    fa,donor,imbalance=donor_budget(flow,u,record.advected)
    # Recover the last projection. The centrifugal potential was absorbed
    # into p for a constant-density liquid. Keep the two moments separate.
    potential=.5*flow.phases.rho_l*omega**2*np.sum(rcell**2,axis=1).reshape(g.shape)
    def gradient(q):
        return np.concatenate([(np.diff(q,axis=d)*g.areas[d][_s(d,1,-1)])[open_[_s(d,1,-1)]]
                               for d,open_ in enumerate(flow.free)])
    fp,fc=-gradient(p),gradient(potential)
    xf=x1-dt*(fp+fc)/M
    fe=-alpha*(B.T@(cm[:,None]*rcell).ravel())
    xe=xc+(1.-beta)*dt*fe/M
    mid=.5*(xe+xf)
    cor=-2.*omega*cm[:,None]*np.cross(wall.axis,(B@mid).reshape(-1,3))
    fcor=B.T@cor.ravel()
    fw=wall.P.T@wall.force.ravel()
    fv=-(K@xc)
    parts=dict(advection=fa,wall=fw,viscous=fv,euler=fe,coriolis=fcor,
               pressure=fp,centrifugal=fc)
    moments={k:float(h@f) for k,f in parts.items()}
    stress_moments={k:float(coef@xc) for k,coef in stress_rows.items()}
    # Compare the MAC moment with the moment of forces at patch centroids.
    arm=np.cross(wall.axis,wall.center-wall.origin)
    gauge=np.average(p[g.active],weights=g.vol[g.active])
    shear=np.sum(arm*wall.force,axis=1)
    press=np.sum(arm*wall.normal,axis=1)*wall.area*(p[wall.cell]-gauge)
    si,so,pi,po=(float(z[mask].sum()) for z in (shear,press)
                 for mask in (wall.inner,~wall.inner))
    inner=si+pi
    casing=-omega*so
    shaft=omega*inner
    I=float(h@(M*h))
    L0,L1=(float(h@(M*x)) for x in (x0,x1))
    dL=(L1-L0+I*(w1-w0))/dt
    # Energy change in the lab frame is evaluated at the endpoints.
    def ke(x):
        return float(.5*(M*x)@x)
    dlab=(ke(x1+w1*h)-ke(x0+w0*h))/dt
    drel=(ke(x1)-ke(x0))/dt
    slip=-omega*wall.tangent-(wall.P@xc).reshape(-1,3)
    loss=dict(bulk=float(-fv@xc),slip=float(np.sum(wall.weight[:,None]*slip**2)),
              donor=donor,implicit_advection=ke(xa-x0)/dt,
              implicit_stress=ke(xc-xb)/dt,projection=ke(x1-xf)/dt)
    impulse_mid=.5*(beta*(xa+xb)+(1.-beta)*(xc+xe))
    euler=float(fe@impulse_mid)
    cor_work=float(fcor@mid)
    proj_work=float((fp+fc)@x1)
    split=alpha*(.5*(L0+L1)-float((M*h)@impulse_mid))
    correction=dict(scatter=moments['wall']-si-so,viscous=moments['viscous'],
                    pressure=moments['pressure']-pi,centrifugal=moments['centrifugal'],
                    coriolis=moments['coriolis'],advection=moments['advection'])
    torque_work=omega*sum(correction.values())
    torque_gap=dL-inner-so-po
    mechanical=dlab+loss['bulk']+loss['slip']-shaft
    residual_work=imbalance+cor_work+proj_work
    predicted=split+torque_work+residual_work-sum(loss[k] for k in
              ('donor','implicit_advection','implicit_stress','projection'))
    force=M*(x1-x0)/dt
    power_scale=max(abs(drel),abs(dlab),abs(shaft),abs(casing),abs(euler),*loss.values())
    errors=dict(
        advection_force=_ratio(M*(xa-x0)/dt-fa,force,*parts.values()),
        advection_work=_ratio(float(fa@xa)+donor-imbalance,power_scale),
        stress_force=_ratio(M*(xc-xb)/dt-fv-fw,force,*parts.values()),
        stress_moment=_ratio(sum(stress_moments.values())-moments['viscous'],*moments.values()),
        wall_law=_ratio(wall.force-wall.weight[:,None]*slip,wall.force),
        force=_ratio(force-sum(parts.values()),force,*parts.values()),
        angular=_ratio(dL-sum(x for k,x in moments.items() if k!='euler'),dL,*moments.values()),
        euler=_ratio(moments['euler']+alpha*I,alpha*I),
        coriolis_work=_ratio(cor_work,power_scale),
        pressure_work=_ratio(proj_work,power_scale),
        energy_relative=_ratio(drel-casing-euler+sum(loss.values())-residual_work,power_scale),
        energy_lab=_ratio(mechanical-predicted,power_scale),
        frame_change=_ratio(dlab-drel-omega*dL-alpha*.5*(L0+L1),power_scale),
        shaft_log=_ratio(shaft-log['inner_power_to_fluid_W'],power_scale),
        casing_log=_ratio(casing-log['relative_casing_power_W'],power_scale))
    row=dict(step=step+1,angle_rad=log['angle_end_rad'],omega_end=w1,
             torque_Nm=moments,torque_correction_Nm=correction,stress_moments_Nm=stress_moments,
             patch_Nm=dict(shear_inner=si,shear_outer=so,pressure_inner=pi,pressure_outer=po),
             dL_lab_Nm=dL,torque_gap_Nm=torque_gap,shaft_W=shaft,casing_W=casing,
             dKE_lab_W=dlab,dKE_relative_W=drel,loss_W=loss,torque_correction_W=torque_work,
             split_W=split,imbalance_W=imbalance,projection_work_W=proj_work,
             coriolis_W=cor_work,mechanical_gap_W=mechanical,predicted_gap_W=predicted,
             continuity=log['continuity'],dual_courant=log['dual_courant'],errors=errors)
    return v,row


def rotor_history(flow,duration,steps,omega_start,omega_end,*,early_share=0.):
    """Repeat a linear angular ramp from rest relative to the rotor, SI units.

    Use a dedicated rig. The stress object is restored on all paths. The wall
    force cache changes, just as it does during a normal rotating advance.
    Return integrated budgets and step-by-step terms. All masses are fixed.
    """
    g,w=flow.grid,flow.rotor
    if (w is None or flow.rotating_frame is None or not w.inner.any()
            or flow.rheology is not None or flow.sigma or type(steps) is not int or steps<1
            or not np.isfinite([duration,omega_start,omega_end,early_share]).all()
            or duration<=0 or not 0<=early_share<=1):
        raise ValueError('Expected a Newtonian rotor, positive time and early share in [0,1]')
    fill=g.active.astype(float)
    rho,mu=flow.phases.properties(fill)
    mass=flow.stress.pack(flow.dual(g.vol*rho))
    lever=_levers(flow)
    h=flow.stress.pack(lever)
    r=(np.indices(g.shape).reshape(3,-1).T+.5)*g.dx-w.origin
    geom=(mass,h,lever,face_map(flow),(rho*g.vol).ravel(),np.cross(w.axis,r),
          flow.stress.stiffness(mu),_stress_moments(flow,h))
    dt=duration/steps
    speeds=np.linspace(omega_start,omega_end,steps+1)
    u=flow.zeros()
    angle=0.
    rows=[]
    for i,(a,b) in enumerate(zip(speeds,speeds[1:])):
        u,row=_step(flow,fill,u,i,angle,dt,float(a),float(b),early_share,geom)
        angle=row['angle_rad']
        rows.append(row)
    x=flow.stress.pack(u)
    dke=float(.5*((x+omega_end*h)@(mass*(x+omega_end*h))
                  -omega_start**2*(h@(mass*h))))
    dl=float(h@(mass*(x+(omega_end-omega_start)*h)))
    def integral(key):
        return float(sum(r[key] for r in rows)*dt)
    def group(key):
        return {k:float(sum(r[key][k] for r in rows)*dt) for k in rows[0][key]}
    losses=group('loss_W')
    patches=group('patch_Nm')
    shaft=integral('shaft_W')
    gap=dke+losses['bulk']+losses['slip']-shaft
    scale=max(abs(shaft),abs(dke),losses['bulk'],losses['slip'])
    return dict(steps=steps,dt_s=dt,duration_s=duration,early_share=early_share,
                omega_start=omega_start,omega_end=omega_end,angle_rad=angle,
                shaft_J=shaft,change_lab_J=dke,loss_J=losses,split_J=integral('split_W'),
                mechanical_gap_J=gap,mechanical_gap_relative=gap/scale if scale else None,
                predicted_gap_J=integral('predicted_gap_W'),
                torque_correction_J=integral('torque_correction_W'),
                patch_impulse_Nms=patches,change_lab_Nms=dl,
                torque_gap_Nms=dl-sum(patches.values()),
                torque_correction_Nms=group('torque_correction_Nm'),
                stress_moments_Nms=group('stress_moments_Nm'),
                max_errors={k:max(r['errors'][k] for r in rows) for k in rows[0]['errors']},
                history=rows)
