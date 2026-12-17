"""Independent matrix, manufactured fields and refinement for open projection."""
from pathlib import Path
import json,os,sys,time
os.environ.update(OMP_NUM_THREADS='2',OMP_DYNAMIC='FALSE',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from lica_thermal.projection import PressureProjection
from lica_thermal.runner import atomic_json
from verify_scalar_transport import velocity


def discrete_gradient(edges,p,periodic,kind,values=(0.,)*6):
    """Discrete gradient for constructing a known removable provisional field."""
    shape=p.shape;grad=velocity(shape,(0,0,0));widths=[np.diff(e) for e in edges]
    for axis in range(3):
        low=[slice(None)]*3;high=low.copy();inside=low.copy()
        low[axis]=slice(None,-1);high[axis]=slice(1,None);inside[axis]=slice(1,-1)
        dims=[1]*3;dims[axis]=shape[axis]-1
        grad[axis][tuple(inside)]=(p[tuple(high)]-p[tuple(low)])/(.5*(widths[axis][1:]+widths[axis][:-1])).reshape(dims)
        low[axis]=0;high[axis]=-1;low=tuple(low);high=tuple(high)
        if periodic[axis]:
            grad[axis][low]=(p[low]-p[high])/(.5*(widths[axis][0]+widths[axis][-1]));grad[axis][high]=grad[axis][low]
        else:
            if kind[2*axis]:grad[axis][low]=(p[low]-values[2*axis])/(.5*widths[axis][0])
            if kind[2*axis+1]:grad[axis][high]=(values[2*axis+1]-p[high])/(.5*widths[axis][-1])
    return grad


def direct_pressure(edges,vel,dt,rho,values):
    """Dense independent assembly, internal faces once, Dirichlet on all sides."""
    shape=tuple(len(e)-1 for e in edges);n=int(np.prod(shape));ids=np.arange(n).reshape(shape,order='F')
    widths=[np.diff(e) for e in edges];volume=np.prod(np.meshgrid(*widths,indexing='ij'),axis=0)
    matrix=np.zeros((n,n));div=np.zeros(shape);rhs=np.zeros(n)
    for axis in range(3):
        dims=[1]*3;dims[axis]=shape[axis];h=np.broadcast_to(widths[axis].reshape(dims),shape);area=volume/h
        div+=np.diff(vel[axis],axis=axis)/h
        left=[slice(None)]*3;right=left.copy();left[axis]=slice(None,-1);right[axis]=slice(1,None)
        left=tuple(left);right=tuple(right);il=ids[left].ravel();ir=ids[right].ravel()
        g=(area[left]/(.5*(h[left]+h[right]))).ravel()
        matrix[il,il]+=g;matrix[ir,ir]+=g;matrix[il,ir]-=g;matrix[ir,il]-=g
        for index in (0,-1):
            side=2*axis+(index==-1);cell=[slice(None)]*3;cell[axis]=index;cell=tuple(cell)
            ix=ids[cell].ravel();g=(area[cell]/(.5*h[cell])).ravel()
            matrix[ix,ix]+=g;rhs[ix]+=g*np.broadcast_to(values[side],area[cell].shape).ravel()
    rhs-=rho/dt*(div*volume).ravel(order='F')
    return np.linalg.solve(matrix,rhs).reshape(shape,order='F')


def main():
    import psutil
    proc=psutil.Process();proc.cpu_affinity(proc.cpu_affinity()[:2])
    if os.name=='nt':proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    solver=PressureProjection();tests=[];start=time.perf_counter()
    def check(name,passed,**details):
        row={'test':name,'passed':bool(passed),**details};tests.append(row);print(json.dumps(row),flush=True)
    edges=[np.linspace(0,1,n+1)**power for n,power in ((8,1.3),(7,1.15),(6,1.1))]
    shape=tuple(len(e)-1 for e in edges);centres=[.5*(e[1:]+e[:-1]) for e in edges]
    x,y,z=np.meshgrid(*centres,indexing='ij');exact=np.cos(np.pi*x/2)*np.cos(np.pi*y)*np.cos(2*np.pi*z)
    periodic=(0,0,1);kind=(0,1,0,0,0,0);dt=.03;rho=1.7
    base=velocity(shape,(1,0,0));base[0][:]=1+.1*np.cos(np.pi*centres[1])[None,:,None]
    grad=discrete_gradient(edges,exact,periodic,kind)
    provisional=[u+dt/rho*g for u,g in zip(base,grad)]
    fixed,pressure,meta=solver.project(edges,provisional,dt,rho,periodic=periodic,bc_kind=kind,tolerance=1e-12)
    ve=max(float(abs(a-b).max()) for a,b in zip(fixed,base));pe=float(abs(pressure-exact).max())
    check('nonuniform_3d_manufactured_projection_with_pressure_outlet',ve<1e-9 and pe<1e-9 and meta['max_divergence_after_1_s']<1e-8,velocity_max_error_m_s=ve,pressure_max_error_Pa=pe,**meta)
    broken=velocity(shape,(1,0,0));broken[0][-1]=.7
    fixed,p1,m1=solver.project(edges,broken,dt,rho,periodic=periodic,bc_kind=kind,tolerance=1e-12)
    ve=max(float(abs(a-b).max()) for a,b in zip(fixed,velocity(shape,(1,0,0))))
    inlet_unchanged=np.array_equal(fixed[0][0],broken[0][0])
    check('fixed_inlet_and_corrected_outlet_restore_flux',ve<1e-9 and inlet_unchanged and abs(m1['net_volume_flux_after_m3_s'])<1e-10,velocity_max_error_m_s=ve,inlet_bit_identical=inlet_unchanged,**m1)
    fixed2,p2,m2=solver.project(edges,broken,.07,2.3,periodic=periodic,bc_kind=kind,tolerance=1e-12)
    ratio=(2.3/.07)/(rho/dt);pe=float(abs(p2-p1*ratio).max())
    ve=max(float(abs(a-b).max()) for a,b in zip(fixed2,fixed))
    check('pressure_scales_with_density_over_timestep',pe<1e-9 and ve<1e-10,pressure_scaling_error_Pa=pe,velocity_difference_m_s=ve)
    periodic=(1,0,1);kind=(0,)*6;exact=np.cos(2*np.pi*x)*np.cos(np.pi*y)*np.cos(2*np.pi*z)
    grad=discrete_gradient(edges,exact,periodic,kind);provisional=[dt/rho*g for g in grad]
    fixed,pressure,meta=solver.project(edges,provisional,dt,rho,periodic=periodic,tolerance=1e-12)
    pe=float(abs(pressure-(exact-exact[0,0,0])).max());ve=max(float(abs(u).max()) for u in fixed)
    check('closed_periodic_projection_and_pressure_gauge',pe<1e-9 and ve<1e-9,pressure_max_error_Pa=pe,velocity_max_error_m_s=ve,**meta)
    rng=np.random.default_rng(971);small=[np.array([0,.07,.23,.6,1]),np.array([0,.18,.52,1]),np.array([0,.11,.28,.48,.75,1])]
    dims=tuple(len(e)-1 for e in small);random_velocity=[rng.normal(0,.1,v.shape) for v in velocity(dims,(0,0,0))]
    values=[]
    for side in range(6):
        face_shape=tuple(s for axis,s in enumerate(dims) if axis!=side//2);a,b=np.indices(face_shape)
        values.append(.2*side+.07*a-.03*b)
    fixed,pressure,meta=solver.project(small,random_velocity,dt,rho,bc_kind=(1,)*6,bc_value=values,tolerance=1e-12)
    expected=direct_pressure(small,random_velocity,dt,rho,values);pe=float(abs(pressure-expected).max())
    check('spatial_pressure_all_six_sides_vs_independent_matrix',pe<1e-9 and meta['max_divergence_after_1_s']<1e-8,pressure_max_error_Pa=pe,**meta)
    errors=[];divergences=[];velocity_errors=[]
    for n in (8,16,32):
        uniform=[np.linspace(0,1,n+1)]*3;c=.5*(uniform[0][:-1]+uniform[0][1:])
        xc,yc,zc=np.meshgrid(c,c,c,indexing='ij');exact=np.cos(np.pi*xc/2)*np.cos(np.pi*yc)*np.cos(2*np.pi*zc)
        xx,yy,zz=np.meshgrid(uniform[0],c,c,indexing='ij');ux=-np.pi/2*np.sin(np.pi*xx/2)*np.cos(np.pi*yy)*np.cos(2*np.pi*zz)
        xx,yy,zz=np.meshgrid(c,uniform[0],c,indexing='ij');uy=-np.pi*np.cos(np.pi*xx/2)*np.sin(np.pi*yy)*np.cos(2*np.pi*zz)
        xx,yy,zz=np.meshgrid(c,c,uniform[0],indexing='ij');uz=-2*np.pi*np.cos(np.pi*xx/2)*np.cos(np.pi*yy)*np.sin(2*np.pi*zz)
        # Analytical Neumann values and periodic duplicate faces are exactly zero.
        ux[0]=0;uy[:,0]=0;uy[:,-1]=0;uz[:,:,0]=0;uz[:,:,-1]=0
        fixed,pressure,meta=solver.project(uniform,[ux,uy,uz],1.,1.,periodic=(0,0,1),bc_kind=(0,1,0,0,0,0),tolerance=1e-12)
        errors.append(float(np.sqrt(np.mean((pressure-exact)**2))));divergences.append(meta['max_divergence_after_1_s'])
        velocity_errors.append(max(float(abs(u).max()) for u in fixed))
    orders=np.log2(np.array(errors[:-1])/np.array(errors[1:])).tolist()
    check('analytic_gradient_pressure_grid_refinement',min(orders)>1.8 and errors[2]<errors[1]<errors[0] and max(divergences)<1e-7,grids=[8,16,32],pressure_RMS_errors_Pa=errors,observed_orders=orders,max_corrected_velocity_m_s=velocity_errors,max_divergence_1_s=divergences)
    # Strong wall clustering from the native SST fixture. A smooth pressure
    # field exposes cancellation in diag*p - sum(g*p_neighbor); compare against
    # a known discrete gradient, not against another iterative solver.
    stretched=[]
    for half in (64,128,256):
        eta=np.linspace(0,1,half+1)
        low=.01*(1-np.tanh(3*(1-eta))/np.tanh(3))
        wall_edges=np.concatenate([low,.02-low[-2::-1]])
        ed=[np.linspace(0,.04,9),wall_edges,np.linspace(0,.02,5)]
        centres=[.5*(e[:-1]+e[1:]) for e in ed];xx,yy,zz=np.meshgrid(*centres,indexing='ij')
        known=.6*(1-xx/.04)+.02*np.cos(np.pi*xx/.08)*np.cos(np.pi*yy/.02)*np.cos(2*np.pi*zz/.02)
        base=velocity(known.shape,(7,0,0));grad=discrete_gradient(ed,known,(0,0,1),(0,1,0,0,0,0))
        vel=[u+.0001/1.2*g for u,g in zip(base,grad)];total=np.zeros_like(known)
        for repeat in range(3):
            vel,dp,meta=solver.project(ed,vel,.0001,1.2,periodic=(0,0,1),bc_kind=(0,1,0,0,0,0),tolerance=1e-11,maxiter=20000)
            total+=dp
            if meta['max_divergence_after_1_s']<=1e-9:break
        pe=float(np.sqrt(np.mean((total-known)**2)));ve=max(float(abs(a-b).max()) for a,b in zip(vel,base))
        stretched.append({'half_grid':half,'pressure_RMS_error_Pa':pe,'velocity_max_error_m_s':ve,
                          'max_divergence_1_s':meta['max_divergence_after_1_s'],'projection_solves':repeat+1})
    check('stretched_wall_pressure_difference_form_and_defect_refinement',
          all(r['pressure_RMS_error_Pa']<1e-8 and r['velocity_max_error_m_s']<1e-8 and r['max_divergence_1_s']<1e-7 for r in stretched),cases=stretched)
    # The 80H entrance case exposed the diagonal preconditioner's iteration
    # limit. Exercise the actual long, stretched tensor grid with nonzero 3-D
    # pressure modes; a known discrete gradient is independent of CG recurrence.
    eta=np.linspace(0,1,65);low=.01*(1-np.tanh(3*(1-eta))/np.tanh(3))
    ed=[np.linspace(0,1.6,65),np.r_[low,.02-low[-2::-1]],np.linspace(0,.02,5)]
    centres=[.5*(e[:-1]+e[1:]) for e in ed];xx,yy,zz=np.meshgrid(*centres,indexing='ij')
    known=900*(1-xx/1.6)+.2*np.cos(np.pi*xx/3.2)*np.cos(np.pi*yy/.02)*np.cos(2*np.pi*zz/.02)
    base=velocity(known.shape,(7,0,0));grad=discrete_gradient(ed,known,(0,0,1),(0,1,0,0,0,0))
    vel=[u+.00005/1.2*g for u,g in zip(base,grad)];total=np.zeros_like(known);counts=[]
    for repeat in range(3):
        vel,dp,meta=solver.project(ed,vel,.00005,1.2,periodic=(0,0,1),bc_kind=(0,1,0,0,0,0),tolerance=1e-11,maxiter=20000)
        total+=dp;counts.append(meta['iterations'])
        if meta['max_divergence_after_1_s']<=1e-9:break
    pe=float(np.sqrt(np.mean((total-known)**2)));ve=max(float(abs(a-b).max()) for a,b in zip(vel,base))
    check('long_80H_stretched_3d_pressure_modes',pe<1e-8 and ve<1e-8 and meta['max_divergence_after_1_s']<1e-7,
          pressure_RMS_error_Pa=pe,velocity_max_error_m_s=ve,projection_iterations=counts,**meta)
    # Degenerate transverse dimensions and cyclic-y fallback must retain the
    # original boundary/gauge behavior, not accidentally couple separate lines.
    for dims,per,bc,label in [((1,9,1),(1,0,1),(0,0,0,1,0,0),'one_wall_normal_line'),
                             ((5,6,4),(1,1,1),(0,0,0,0,0,0),'fully_periodic_y_fallback')]:
        ed=[np.linspace(0,1,n+1) for n in dims];centres=[.5*(e[:-1]+e[1:]) for e in ed]
        xx,yy,zz=np.meshgrid(*centres,indexing='ij')
        known=np.cos(np.pi*yy/2) if label=='one_wall_normal_line' else np.cos(2*np.pi*xx)*np.cos(2*np.pi*yy)*np.cos(2*np.pi*zz)
        grad=discrete_gradient(ed,known,per,bc)
        fixed,pressure,meta=solver.project(ed,[.03/1.7*g for g in grad],.03,1.7,periodic=per,bc_kind=bc,tolerance=1e-12)
        target=known if any(bc) else known-known[0,0,0]
        pe=float(abs(pressure-target).max());ve=max(float(abs(v).max()) for v in fixed)
        check(label,pe<1e-9 and ve<1e-9 and meta['max_divergence_after_1_s']<1e-8,
              pressure_max_error_Pa=pe,velocity_max_error_m_s=ve,**meta)
    def rejected(**change):
        args=dict(edges=edges,velocities=broken,dt=dt,rho=rho,periodic=(0,0,1),bc_kind=(0,1,0,0,0,0));args.update(change)
        saved=[v.copy() for v in args['velocities']]
        try:solver.project(**args)
        except (ValueError,RuntimeError):return all(np.array_equal(a,b) for a,b in zip(saved,args['velocities']))
        return False
    check('unbalanced_all_neumann_flux_rejected',rejected(bc_kind=(0,)*6))
    bad=[v.copy() for v in broken];bad[2][:,:,-1]=.1
    check('inconsistent_periodic_velocity_seam_rejected',rejected(velocities=bad))
    check('nonpositive_density_rejected',rejected(rho=0))
    check('nonfinite_timestep_rejected',rejected(dt=float('nan')))
    report={'passed':all(t['passed'] for t in tests),'tests':tests,'elapsed_s':time.perf_counter()-start,
        'scope':'Native fluid-only pressure-correction kernel, prescribed provisional velocities. This does not establish coupled LICA inlet/outlet momentum/RANS validation.'}
    atomic_json(ROOT/'verification/pressure_projection.json',report)
    if not report['passed']:raise SystemExit(1)


if __name__=='__main__':main()
