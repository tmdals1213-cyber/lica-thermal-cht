"""Discrete momentum and power audit for one rotating-frame startup step.

This diagnostic reuses an existing isothermal single-phase IBM rig. It
examines the update from zero *relative* velocity for constant face masses.
No temporal history, advection, gravity, free-surface motion or thermal load
is inferred. Positive moments are forces on the fluid about the given axis.
"""
import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import cg


def face_map(flow):
    """Free MAC components -> cell vector, ordered by cell and component."""
    g=flow.grid
    cells=np.arange(g.vol.size).reshape(g.shape)
    rows=[]
    cols=[]
    offset=0
    for d,mask in enumerate(flow.free):
        right=np.argwhere(mask)
        left=right.copy()
        left[:,d]-=1
        ids=offset+np.arange(len(right))
        offset+=len(right)
        for ijk in (left,right):
            rows.append(3*cells[tuple(ijk.T)]+d)
            cols.append(ids)
    return coo_matrix((np.full(2*offset,.5),(np.concatenate(rows),np.concatenate(cols))),
                      shape=(3*g.vol.size,offset)).tocsr()


def _ratio(defect,*scale):
    return float(np.max(np.abs(defect))/max(1.e-300,*[np.max(np.abs(v)) for v in scale]))


def startup_balance(flow,dt,omega_start,omega_end):
    """Run one diagnostic step, returning scalar results in SI units.

    The input flow must be a dedicated test object. Its usual rotor force
    caches are updated by advance_rotating. Time increments are in s.
    """
    g=flow.grid
    wall=flow.rotor
    if wall is None or flow.rheology is not None or flow.sigma or not wall.inner.any():
        raise ValueError('Expected Newtonian fixed-axis inner rotor with no surface tension')
    omega=.5*(omega_start+omega_end)
    angular_acc=(omega_end-omega_start)/dt
    a=g.active.astype(float)
    fill,velocity,p,log=flow.advance_rotating(a,flow.zeros(),dt,step=0,
        angle_rad=0.,omega_start=omega_start,omega_end=omega_end,gravity_lab=[0.,0.,0.])
    if not np.array_equal(a,fill):
        raise RuntimeError('Unexpected phase transport in a uniform test')
    rho,mu=flow.phases.properties(fill)
    stress=flow.stress
    x1=stress.pack(velocity)
    mass=stress.pack(flow.dual(g.vol*rho))
    B=face_map(flow)
    axis=wall.axis
    r=(np.indices(g.shape).reshape(3,-1).T+.5)*g.dx-wall.origin
    cell_arm=np.cross(axis,r)
    cmass=(g.vol*rho).ravel()
    moment=[]
    pressure=[]
    centrifugal=[]
    potential=.5*flow.phases.rho_l*omega**2*np.sum(cell_arm**2,axis=1)
    for d,open_ in enumerate(flow.free):
        # A free face receives a signed pressure difference, not a
        # cell-centred derivative multiplied by the full Cartesian volume.
        ijk=np.argwhere(open_)
        xyz=(ijk+.5)*g.dx-wall.origin
        xyz[:,d]-=.5*g.dx[d]
        moment.append(np.cross(axis,xyz)[:,d])
        left=ijk.copy()
        left[:,d]-=1
        area=g.areas[d][open_]
        pressure.append(area*(p[tuple(left.T)]-p[tuple(ijk.T)]))
        centrifugal.append(area*(potential.reshape(g.shape)[tuple(ijk.T)]
                              -potential.reshape(g.shape)[tuple(left.T)]))
    h=np.concatenate(moment)
    fp=np.concatenate(pressure)
    fc=np.concatenate(centrifugal)
    fe=-angular_acc*(B.T@(cmass[:,None]*cell_arm).ravel())
    # Recover the implicit stress substep from the recorded patch forces.
    # Unlike the forward solve, no wall penalty or target is in this matrix.
    K=stress.stiffness(mu)
    F=wall.force.copy()
    fw=wall.P.T@F.ravel()
    A=diags(mass)+dt*K
    x,flag=cg(A,dt*fw,M=diags(1./A.diagonal()),rtol=3.e-14,atol=0.,maxiter=500)
    if flag:
        raise RuntimeError('Independent stress inversion failed')
    fk=-(K@x)
    slip=-omega*wall.tangent-(wall.P@x).reshape(-1,3)
    # Independent Euler impulse and pressure inversion leave the Coriolis
    # substep between xe and xf. Evaluate its force with the midpoint rule.
    xe=x+dt*fe/mass
    xf=x1-dt*(fp+fc)/mass
    mid=.5*(xe+xf)
    force_cell=-2.*omega*cmass[:,None]*np.cross(axis,(B@mid).reshape(-1,3))
    fcor=B.T@force_cell.ravel()
    parts={'wall_shear':fw,'bulk_stress':fk,'pressure':fp,'centrifugal':fc,
           'euler':fe,'coriolis':fcor}
    torque={k:float(h@force) for k,force in parts.items()}
    inertia=float((mass*h)@h)
    lrel=float((mass*h)@x1)
    dl_lab=lrel+inertia*(omega_end-omega_start)
    lab_terms={k:v for k,v in torque.items() if k!='euler'}
    # Compare area-quadrature traction with the discrete MAC moment.
    lever=np.cross(axis,wall.center-wall.origin)
    tau_vis=np.sum(lever*F,axis=1)
    gauge=np.average(p[g.active],weights=g.vol[g.active])
    tau_pres=np.sum(lever*wall.normal,axis=1)*wall.area*(p[wall.cell]-gauge)
    geometric={kind+'_'+part:float(tau[mask].sum())
               for kind,tau in [('shear',tau_vis),('pressure',tau_pres)]
               for part,mask in [('inner',wall.inner),('outer',~wall.inner)]}
    inner=geometric['pressure_inner']+geometric['shear_inner']
    outer=geometric['shear_outer']
    def ke(v):
        return float(.5*(mass*v)@v)
    losses={'bulk':float(x@(K@x)),'slip':float(np.sum(wall.weight[:,None]*slip**2)),
            'implicit_step':ke(x)/dt,'projection':ke(x1-xf)/dt}
    euler_work=float(fe@(.5*(x+xe)))
    cor_work=float(fcor@mid)
    pressure_work=float((fp+fc)@x1)
    casing=-omega*outer
    drel=ke(x1)/dt
    dlab=(ke(x1+omega_end*h)-ke(omega_start*h))/dt
    # Use the actuator torque as measured on the inner patch. The remainder
    # is explicit: constrained DOFs, interpolation, pressure quadrature and
    # the rotation terms need not sum to zero in the MAC angular balance.
    correction={'shear_scatter':torque['wall_shear']-geometric['shear_inner']-outer,
                'bulk_stress':torque['bulk_stress'],
                'pressure_quadrature':torque['pressure']-geometric['pressure_inner'],
                'centrifugal':torque['centrifugal'],'coriolis':torque['coriolis']}
    corr_power=omega*sum(correction.values())
    split_power=angular_acc*(.5*lrel-float((mass*h)@(.5*(x+xe))))
    pshaft=inner*omega
    budget_rel=casing+euler_work-sum(losses.values())
    budget_lab=pshaft+corr_power+split_power-sum(losses.values())
    # Separate the observed mismatch in the mechanical work terms from
    # roundoff in the discrete identity. They answer different questions.
    gap=dlab+losses['bulk']+losses['slip']-pshaft
    scale=max(abs(dlab),losses['bulk'],losses['slip'],abs(pshaft))
    momentum_gap=dl_lab/dt-inner-outer-geometric['pressure_outer']
    errors={
        'viscous_inversion':_ratio(mass*x/dt-fw-fk,fw,fk),
        'wall_law':_ratio(F-wall.weight[:,None]*slip,F),
        'face_momentum':_ratio(mass*x1/dt-sum(parts.values()),mass*x1/dt,*parts.values()),
        'euler_moment':_ratio(torque['euler']+inertia*angular_acc,inertia*angular_acc),
        'angular_relative':_ratio(lrel/dt-sum(torque.values()),lrel/dt,*torque.values()),
        'angular_lab':_ratio(dl_lab/dt-sum(lab_terms.values()),dl_lab/dt,*torque.values()),
        'coriolis_work':_ratio(cor_work,np.sum(abs(fcor*mid))),
        'pressure_work':_ratio(pressure_work,np.sum(abs((fp+fc)*x1))),
        'wall_work':_ratio(casing-float(x@fw)-losses['slip'],casing,losses['slip']),
        'relative_energy':_ratio(drel-budget_rel,drel,casing,euler_work,*losses.values()),
        'lab_energy':_ratio(dlab-budget_lab,dlab,pshaft,corr_power,split_power,*losses.values()),
        'lab_change_of_frame':_ratio(dlab-drel-omega*dl_lab/dt-.5*angular_acc*lrel,
                                     dlab,drel,omega*dl_lab/dt,.5*angular_acc*lrel),
        'inner_log':_ratio(inner-log['inner_load_on_fluid_Nm'],inner,*geometric.values()),
        'outer_log':_ratio(casing-log['relative_casing_power_W'],casing,losses['slip']),
        'lab_log':_ratio(pshaft-log['inner_power_to_fluid_W'],pshaft,*losses.values())}
    return dict(omega_start=omega_start,omega_end=omega_end,dt_s=dt,
        I_free_kg_m2=inertia,L_relative_change_kg_m2_s=lrel,L_lab_change_kg_m2_s=dl_lab,
        torque_Nm=torque,patch_moment_Nm=geometric,lab_torque_correction_Nm=correction,
        relative_casing_W=casing,shaft_W=pshaft,relative_kinetic_rate_W=drel,
        lab_kinetic_rate_W=dlab,loss_W=losses,euler_W=euler_work,coriolis_W=cor_work,
        pressure_projection_W=pressure_work,torque_correction_W=corr_power,
        split_power_W=split_power,mechanical_gap_W=gap,
        mechanical_gap_relative=gap/scale if scale>1.e-15 else None,
        surface_torque_gap_Nm=momentum_gap,
        relative_errors=errors)
