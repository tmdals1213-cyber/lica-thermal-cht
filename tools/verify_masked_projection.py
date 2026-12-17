"""Short native solid-mask projection checks; no flow/model accuracy campaign."""
from pathlib import Path
import argparse,json,os,sys,time
os.environ.update(OMP_NUM_THREADS='2',OMP_DYNAMIC='FALSE',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import psutil
from scipy.ndimage import label
from lica_thermal.projection import PressureProjection
from lica_thermal.model import build
from lica_thermal.runner import atomic_json
from lica_thermal.cht import sha
from verify_pressure_projection import discrete_gradient


def open_faces(mask,periodic):
    result=[]
    for axis in range(3):
        shape=list(mask.shape);shape[axis]+=1;face=np.zeros(shape,bool)
        left=[slice(None)]*3;right=left.copy();mid=left.copy()
        left[axis]=slice(None,-1);right[axis]=slice(1,None);mid[axis]=slice(1,-1)
        face[tuple(mid)]=mask[tuple(left)]&mask[tuple(right)]
        left[axis]=0;right[axis]=-1
        if periodic[axis]:face[tuple(left)]=face[tuple(right)]=mask[tuple(left)]&mask[tuple(right)]
        else:face[tuple(left)]=mask[tuple(left)];face[tuple(right)]=mask[tuple(right)]
        result.append(face)
    return result


def matrix_reference(edges,velocity,mask,dt,rho,values):
    """Independent fluid-only dense matrix, faces assembled once, all Dirichlet."""
    shape=mask.shape;ids=np.full(shape,-1,int);ids[mask]=np.arange(mask.sum())
    h=[np.diff(e) for e in edges];volume=np.prod(np.meshgrid(*h,indexing='ij'),axis=0)
    matrix=np.zeros((mask.sum(),mask.sum()));rhs=np.zeros(mask.sum());div=np.zeros(shape)
    for axis in range(3):
        dims=[1]*3;dims[axis]=shape[axis];width=np.broadcast_to(h[axis].reshape(dims),shape);area=volume/width
        div+=np.diff(velocity[axis],axis=axis)/width
        left=[slice(None)]*3;right=left.copy();left[axis]=slice(None,-1);right[axis]=slice(1,None);left=tuple(left);right=tuple(right)
        ok=mask[left]&mask[right];i=ids[left][ok];j=ids[right][ok];g=(area[left]/(.5*(width[left]+width[right])))[ok]
        np.add.at(matrix,(i,i),g);np.add.at(matrix,(j,j),g);np.add.at(matrix,(i,j),-g);np.add.at(matrix,(j,i),-g)
        for index in (0,-1):
            sl=[slice(None)]*3;sl[axis]=index;sl=tuple(sl);ok=mask[sl];i=ids[sl][ok];g=(2*area[sl]/width[sl])[ok]
            np.add.at(matrix,(i,i),g);np.add.at(rhs,i,g*np.asarray(values[2*axis+(index==-1)])[ok])
    rhs-=rho/dt*(volume*div)[mask];p=np.zeros(shape);p[mask]=np.linalg.solve(matrix,rhs)
    return p


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    proc=psutil.Process();proc.cpu_affinity(proc.cpu_affinity()[:2]);
    if os.name=='nt':proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    for name in ('active_run.json','active_entrance_verification.json','active_matched_bulk.json'):
        owner=json.loads((ROOT/'runs'/name).read_text(encoding='utf-8'))
        if owner.get('active'):
            try:q=psutil.Process(owner['runner_pid'])
            except psutil.NoSuchProcess:continue
            if abs(q.create_time()-owner['runner_create_time'])<.001:raise RuntimeError('Another owned runner is active')
    a.output.mkdir(parents=True,exist_ok=False);owner=dict(active=True,run=str(a.output.resolve()),runner_pid=proc.pid,runner_create_time=proc.create_time(),solver_pid=proc.pid)
    atomic_json(ROOT/'runs/active_run.json',owner);tests=[];started=time.monotonic()
    def check(name,passed,**kw):
        record=dict(test=name,passed=bool(passed),**kw);tests.append(record);print(json.dumps(record),flush=True)
    try:
        solver=PressureProjection();dt=.001;rho=1.2
        edges=[np.linspace(0,.16,17),np.r_[[-.002,-.001],np.linspace(0,.02,11)],np.linspace(0,.02,11)]
        mat=dict(phase='solid',rho_kg_m3=2700,cp_J_kgK=900,k_W_mK=150,initial_K=300)
        spec=dict(schema_version=1,units='SI',mesh=dict(edges_m=[e.tolist() for e in edges]),background=dict(name='fluid',material='fluid'),
            bodies=[dict(name='base',material='solid',geometry=dict(type='box',lower_m=[0,-.002,0],upper_m=[.16,0,.02])),
                    dict(name='finite_fin',material='solid',geometry=dict(type='box',lower_m=[.04,0,.008],upper_m=[.10,.01,.012]))],
            materials=dict(fluid=dict(phase='fluid',rho_kg_m3=1.2,cp_J_kgK=1005,k_W_mK=.026,initial_K=300),solid=mat),
            contacts=[dict(bodies=['base','finite_fin'],resistance_m2K_W=0.)],boundaries={a+b:dict(type='adiabatic') for a in 'xyz' for b in ('min','max')})
        model=build(spec);mask=model.fluid.reshape(model.shape,order='F');periodic=(0,0,1);kind=(0,1,0,0,0,0)
        xyz=np.meshgrid(*[.5*(e[1:]+e[:-1]) for e in edges],indexing='ij');x,y,z=xyz
        known=.7*np.cos(np.pi*x/.32)*np.cos(np.pi*y/.02)*np.cos(2*np.pi*z/.02)
        allowed=open_faces(mask,periodic);grad=discrete_gradient(edges,known,periodic,kind)
        velocity=[dt/rho*g for g in grad]
        # Deliberately nonzero solid provisional faces must not enter the fluid solve.
        for v,ok in zip(velocity,allowed):v[~ok]=.123
        velocity[2][:,:,-1]=velocity[2][:,:,0]
        fixed,pressure,meta=solver.project(edges,velocity,dt,rho,periodic=periodic,bc_kind=kind,fluid=mask,tolerance=1e-12)
        pe=float(abs(pressure[mask]-known[mask]).max());ve=max(float(abs(v).max()) for v in fixed)
        blocked=max(float(abs(v[~ok]).max(initial=0)) for v,ok in zip(fixed,allowed))
        check('finite_fin_shared_body_mask_manufactured_3d_pressure',pe<1e-8 and ve<1e-8 and blocked==0 and meta['max_divergence_after_1_s']<1e-7,
              pressure_error_Pa=pe,velocity_error_m_s=ve,blocked_velocity_m_s=blocked,**meta)
        atomic_json(a.output/'geometry.json',spec)
        np.savez_compressed(a.output/'finite_fin_projection.npz',fluid_mask=mask,pressure=pressure,known_pressure=known,**{f'velocity_{a}':v for a,v in zip('xyz',fixed)})
        # Arbitrary finite-fin predictor with fixed inlet: projection redirects
        # normal flow around the obstacle; no viscous/momentum claim is made.
        random=np.random.default_rng(2718);pred=[random.normal(0,.05,v.shape) for v in fixed]
        pred[0][0]=1.;pred[0][-1]=1.;pred[1][:,0]=0;pred[1][:,-1]=0;pred[2][:,:,-1]=pred[2][:,:,0]
        corrected,p2,m2=solver.project(edges,pred,dt,rho,periodic=periodic,bc_kind=kind,fluid=mask,tolerance=1e-12)
        blocked=max(float(abs(v[~ok]).max(initial=0)) for v,ok in zip(corrected,allowed))
        inlet_exact=np.array_equal(corrected[0][0][mask[0]],pred[0][0][mask[0]])
        check('finite_fin_predictor_mass_balance_and_fixed_inlet',blocked==0 and inlet_exact and m2['max_divergence_after_1_s']<1e-7 and abs(m2['net_volume_flux_after_m3_s'])<1e-12,
              blocked_velocity_m_s=blocked,inlet_unchanged=inlet_exact,**m2)
        all_fluid=np.ones_like(mask);valid_grad=discrete_gradient(edges,known,periodic,kind);provisional=[dt/rho*g for g in valid_grad]
        unmasked,pu,mu=solver.project(edges,provisional,dt,rho,periodic=periodic,bc_kind=kind,tolerance=1e-12)
        masked,pm,mm=solver.project(edges,provisional,dt,rho,periodic=periodic,bc_kind=kind,tolerance=1e-12,fluid=all_fluid)
        check('all_fluid_mask_preserves_legacy_abi_exactly',np.array_equal(pu,pm) and all(np.array_equal(u,v) for u,v in zip(unmasked,masked)),
              independent_manufactured_pressure_error_Pa=float(abs(pu-known).max()))
        # Independent matrix, spatial pressure values on each external face.
        ed=[np.array([0,.08,.24,.55,1]),np.array([0,.16,.4,.7,1]),np.array([0,.13,.38,.66,1])]
        sm=np.ones((4,4,4),bool);sm[1:3,1:3,1:3]=False;ok=open_faces(sm,(0,0,0))
        vv=[random.normal(0,.1,f.shape)*f for f in ok];values=[]
        for side in range(6):
            aa,bb=np.indices((4,4));values.append(.2*side+.03*aa-.06*bb)
        fixed,pn,mn=solver.project(ed,vv,dt,rho,bc_kind=(1,)*6,bc_value=values,fluid=sm,tolerance=1e-12)
        direct=matrix_reference(ed,vv,sm,dt,rho,values);err=float(abs(pn[sm]-direct[sm]).max())
        check('masked_pressure_vs_independent_fluid_only_matrix',err<1e-8 and mn['max_divergence_after_1_s']<1e-7,pressure_error_Pa=err,**mn)
        # Two sealed fluid components require two gauges, not one global pin.
        ed=[np.linspace(0,1,n+1) for n in (7,5,4)];sm=np.ones((7,5,4),bool);sm[3]=False
        xx,yy,zz=np.meshgrid(*[.5*(e[1:]+e[:-1]) for e in ed],indexing='ij');target=np.sin(xx)+yy*zz
        vv=discrete_gradient(ed,target,(0,0,0),(0,)*6);ok=open_faces(sm,(0,0,0));vv=[dt/rho*v*f for v,f in zip(vv,ok)]
        fixed,pn,mn=solver.project(ed,vv,dt,rho,fluid=sm,tolerance=1e-12)
        components,count=label(sm);expected=target.copy()
        for component in range(1,count+1):
            loc=np.flatnonzero((components==component).ravel(order='F'))[0]
            expected[components==component]-=target.ravel(order='F')[loc]
        err=float(abs(pn[sm]-expected[sm]).max())
        check('disconnected_closed_fluid_components_each_get_gauge',count==2 and err<1e-8 and max(float(abs(v).max()) for v in fixed)<1e-8,
              pressure_error_Pa=err,components=count,**mn)
        cyc=np.ones((5,6,4),bool);cyc[2,2:4,1:3]=False;ce=[np.linspace(0,1,n+1) for n in cyc.shape]
        xx,yy,zz=np.meshgrid(*[.5*(e[1:]+e[:-1]) for e in ce],indexing='ij');target=np.cos(2*np.pi*xx)*np.cos(2*np.pi*yy)*np.cos(2*np.pi*zz)
        cv=discrete_gradient(ce,target,(1,1,1),(0,)*6);co=open_faces(cyc,(1,1,1));cv=[dt/rho*v*f for v,f in zip(cv,co)]
        cf,cp,cm=solver.project(ce,cv,dt,rho,fluid=cyc,periodic=(1,1,1),tolerance=1e-12)
        err=float(abs(cp[cyc]-(target-target[0,0,0])[cyc]).max())
        check('periodic_y_mask_uses_diagonal_fallback',err<1e-8 and max(float(abs(v).max()) for v in cf)<1e-8,pressure_error_Pa=err,**cm)
        bad=[v.copy() for v in vv];bad[0][0]=1.;before=[v.copy() for v in bad];rejected=False
        try:solver.project(ed,bad,dt,rho,fluid=sm)
        except RuntimeError as exc:rejected='code=-6' in str(exc)
        check('incompatible_sealed_component_rejected_without_mutating_caller',rejected and all(np.array_equal(v,w) for v,w in zip(bad,before)))
        for name,invalid in [('nonbinary',np.full(sm.shape,2)),('empty',np.zeros_like(sm))]:
            rejected=False
            try:solver.project(ed,vv,dt,rho,fluid=invalid)
            except (ValueError,RuntimeError):rejected=True
            check(name+'_fluid_mask_rejected',rejected)
        report=dict(passed=all(t['passed'] for t in tests),tests=tests,elapsed_s=time.monotonic()-started,
            scope='Native masked pressure-correction component; shared finite-fin geometry. Provisional velocities are manufactured, not solved momentum. Tangential no-slip, SST wall transport and full native CHT integration remain pending.',
            source_sha256={name:sha(ROOT/name) for name in ['src/pressure_projection.f90','lica_thermal/projection.py','tools/verify_masked_projection.py']})
        atomic_json(a.output/'result.json',report);atomic_json(ROOT/'verification/masked_projection.json',report)
        atomic_json(a.output/'status.json',dict(state='complete' if report['passed'] else 'failed',active_solvers=0,passed=report['passed']))
        if not report['passed']:raise RuntimeError('Masked projection checks failed')
    except BaseException as exc:
        atomic_json(a.output/'status.json',dict(state='failed',active_solvers=0,error=str(exc)));raise
    finally:atomic_json(ROOT/'runs/active_run.json',dict(owner,active=False,solver_pid=None))


if __name__=='__main__':main()
