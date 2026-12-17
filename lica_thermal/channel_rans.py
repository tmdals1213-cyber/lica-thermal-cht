"""Wall-resolved fully-developed half-channel RANS verification solver.

This solves spatial U,k,omega diffusion/reaction balances with the native SST
closure. It is a reference harness, not a 3-D LICA RANS integration. Streamwise
advection is zero by fully-developed symmetry; no turbulence profile is imposed.
SciPy banded solves are used to make the transport reference independent of LICA.
"""
import numpy as np
from scipy.linalg import solve_banded
from .rans import RANSClosure,validate_stress
from .turbulence import wall_omega


def geometry(n,height,stretch):
    s=np.linspace(0,1,n+1)
    edges=height*np.expm1(stretch*s)/np.expm1(stretch) if stretch else height*s
    return edges,.5*(edges[:-1]+edges[1:]),np.diff(edges)


def operator(edges,diffusivity,wall_diffusivity,loss=0.):
    """Integrated -div(D grad f)+loss*f. Wall Dirichlet, centre symmetry."""
    y=.5*(edges[:-1]+edges[1:]);dy=np.diff(edges);n=len(y)
    coef=np.broadcast_to(diffusivity,(n,));reaction=np.broadcast_to(loss,(n,))
    if np.any(coef<=0) or wall_diffusivity<=0 or np.any(reaction<0):raise ValueError('Invalid positive operator')
    conductance=1/(.5*dy[:-1]/coef[:-1]+.5*dy[1:]/coef[1:])
    diagonal=reaction*dy
    diagonal=diagonal.copy();diagonal[:-1]+=conductance;diagonal[1:]+=conductance
    wall=wall_diffusivity/y[0];diagonal[0]+=wall
    band=np.zeros((3,n));band[0,1:]=-conductance;band[1]=diagonal;band[2,:-1]=-conductance
    return band,wall


def solve_field(edges,diffusivity,wall_diffusivity,source,loss=0.,wall_value=0.):
    band,wall=operator(edges,diffusivity,wall_diffusivity,loss)
    rhs=np.broadcast_to(source,(len(edges)-1,))*np.diff(edges);rhs=rhs.copy();rhs[0]+=wall*wall_value
    return solve_banded((1,1),band,rhs),band,rhs


def residual(band,field,rhs):
    value=band[1]*field-rhs;value[:-1]+=band[0,1:]*field[1:];value[1:]+=band[2,:-1]*field[:-1]
    scale=np.abs(band[1]*field)+np.abs(rhs)
    scale[:-1]+=np.abs(band[0,1:]*field[1:]);scale[1:]+=np.abs(band[2,:-1]*field[:-1])
    return float(np.max(abs(value)/np.maximum(scale,1e-30)))


def gradient(y,values,wall_value,height):
    return np.gradient(np.r_[wall_value,values,values[-1]],np.r_[0.,y,height],edge_order=2)[1:-1]


def solve_channel(spec,n,on_progress=None):
    height=float(spec['half_height_m']);nu=float(spec['nu_m2_s']);rho=float(spec['rho_kg_m3'])
    utau=float(spec['friction_reynolds_number'])*nu/height;acc=utau**2/height
    edges,y,dy=geometry(n,height,float(spec['mesh_stretch']))
    closure=RANSClosure(spec['model']);wall_w=wall_omega(nu,y[0]);yp=y*utau/nu
    u=utau*np.log1p(.41*yp)/.41
    k=utau**2/.3*(1-np.exp(-yp/20))**2+1e-10*utau**2
    omega=utau/(.3*.41*np.maximum(y,1e-20))+6*nu/(.075*y*y)
    relax=float(spec['under_relaxation']);maxiter=int(spec['max_iterations']);tolerance=float(spec['relative_update_tolerance'])
    history=[]
    def equations(u,k,omega):
        du=gradient(y,u,0.,height);dk=gradient(y,k,0.,height);dw=gradient(y,omega,wall_w,height)
        grad=np.zeros((n,3,3));grad[:,0,1]=du
        stress=closure.evaluate(k,omega,y,grad,rho=rho,nu=nu,gradk_dot_gradw=dk*dw,pr_t=spec['turbulent_prandtl'])
        c=stress.scalars
        un,au,bu=solve_field(edges,nu+c['nu_t'],nu,acc)
        kn,ak,bk=solve_field(edges,nu+c['sigma_k']*c['nu_t'],nu,c['production_k'],.09*omega)
        cross=c['cross_omega'];loss=c['beta']*omega+np.maximum(-cross,0)/omega
        wn,aw,bw=solve_field(edges,nu+c['sigma_omega']*c['nu_t'],nu,c['production_omega']+np.maximum(cross,0),loss,wall_w)
        return (un,kn,wn),((au,bu),(ak,bk),(aw,bw)),stress
    converged=False
    for iteration in range(1,maxiter+1):
        new,matrices,stress=equations(u,k,omega)
        if any(not np.isfinite(a).all() or np.any(a<=0) for a in new):raise RuntimeError('Nonpositive/nonfinite RANS iterate; no silent clipping')
        old=(u,k,omega)
        # Check the unrelaxed fixed-point defect, not a tiny relaxed update.
        defect=max(float(np.max(abs(a-b)/np.maximum(abs(a),floor))) for a,b,floor in zip(new,old,(utau,utau**2,utau/height)))
        if iteration%50==0 or iteration==1:
            record={'iteration':iteration,'relative_fixed_point_defect':defect};history.append(record)
            if on_progress:on_progress(record)
        u,k,omega=[b+relax*(a-b) for a,b in zip(new,old)]
        if defect<tolerance:
            converged=True;break
    new,matrices,stress=equations(u,k,omega)
    residuals=[residual(a,b,r) for (a,r),b in zip(matrices,(u,k,omega))]
    bulk=float(np.sum(u*dy)/height);wall_shear=rho*nu*u[0]/y[0]
    # FV face stress must balance the prescribed pressure gradient in every cell.
    nut=stress.scalars['nu_t'];dcoef=nu+nut
    face_mu=1/(.5*dy[:-1]/dcoef[:-1]+.5*dy[1:]/dcoef[1:])
    face_stress=face_mu*np.diff(u);exact_stress=acc*(height-edges[1:-1])
    stress_error=float(np.max(abs(face_stress-exact_stress))/utau**2)
    result={'converged':converged,'iterations':iteration,'relative_fixed_point_defect':defect,
            'scaled_equation_residuals':dict(zip(('momentum','k','omega'),residuals)),
            'first_cell_y_plus':float(yp[0]),'bulk_velocity_m_s':bulk,'friction_coefficient':float(2*wall_shear/(rho*bulk*bulk)),
            'wall_shear_Pa':float(wall_shear),'imposed_pressure_gradient_Pa_m':float(-rho*acc),
            'wall_shear_balance_relative_error':float(abs(wall_shear-rho*utau**2)/(rho*utau**2)),
            'total_shear_profile_relative_error':stress_error,'max_nu_t_over_nu':float(nut.max()/nu),
            'stress_audit':validate_stress(stress),'turbulence_clipping_count':0}
    fields={'y_m':y,'edges_m':edges,'u_m_s':u,'k_m2_s2':k,'omega_1_s':omega,'nu_t_m2_s':nut,
            'tau_kinematic_m2_s2':stress.tau,'y_plus':yp,'u_plus':u/utau}
    result['passed']=converged and max(residuals)<1e-7 and yp[0]<1 and stress_error<1e-6 and result['wall_shear_balance_relative_error']<1e-6
    return result,fields,history
