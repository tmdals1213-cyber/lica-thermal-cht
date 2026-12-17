"""Verify native 3D advection/diffusion/destruction before connecting k/omega."""
from pathlib import Path
import json,os,sys,time
os.environ.update(OMP_NUM_THREADS='2',OMP_DYNAMIC='FALSE',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from scipy.sparse import csr_matrix,diags
from scipy.sparse.linalg import spsolve
from lica_thermal.transport import ScalarTransport
from lica_thermal.model import build
from lica_thermal.runner import atomic_json


def velocity(shape,speeds):
    out=[]
    for a,speed in enumerate(speeds):
        dims=list(shape);dims[a]+=1;out.append(np.full(dims,speed,dtype=float))
    return out


def main():
    import psutil
    process=psutil.Process();process.cpu_affinity(process.cpu_affinity()[:2])
    if os.name=='nt':process.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    solver=ScalarTransport();tests=[];start=time.perf_counter()
    def check(name,passed,**data):
        row={'test':name,'passed':bool(passed),**data};tests.append(row);print(json.dumps(row),flush=True)
    spec={'schema_version':1,'units':'SI','mesh':{'edges_m':[[0,.03,.1,.24,.5,.7,.9,1],np.linspace(0,1,6).tolist(),np.linspace(0,1,4).tolist()]},
          'background':{'name':'base','material':'base'},'bodies':[{'name':'left','material':'left','geometry':{'type':'box','lower_m':[0,0,0],'upper_m':[.5,1,1]}}],
          'materials':{name:{'phase':'fluid','rho_kg_m3':1,'cp_J_kgK':1,'k_W_mK':diff,'initial_K':2} for name,diff in (('base',.07),('left',.1))},
          'contacts':[],'boundaries':{a+b:{'type':'adiabatic'} for a in 'xyz' for b in ('min','max')},'flow':{'mode':'none'},'time':{'step_s':.17,'end_s':1}}
    spec['boundaries']['xmin']={'type':'temperature','temperature_K':1};spec['boundaries']['xmax']={'type':'temperature','temperature_K':3}
    m=build(spec);rng=np.random.default_rng(123);old=1+rng.random(m.shape);source=.2+rng.random(m.shape);loss=.1+rng.random(m.shape)
    result,meta=solver.step(m.edges,old,velocity(m.shape,(0,0,0)),m.conductivity,source,loss,.17,bc_kind=(1,1,0,0,0,0),bc_value=(1,3,0,0,0,0),bc_diff=(.1,.07,0,0,0,0),tolerance=1e-12)
    adj=csr_matrix((m.g,m.col,m.row),shape=(m.n,m.n));mat=diags(m.capacity/.17+m.bcdiag+loss.ravel(order='F')*m.volume+np.asarray(adj.sum(axis=1)).ravel())-adj
    expected=spsolve(mat,m.capacity/.17*old.ravel(order='F')+m.source+source.ravel(order='F')*m.volume)
    error=float(abs(result.ravel(order='F')-expected).max())
    check('nonuniform_variable_diffusion_reaction_independent_matrix',error<1e-10,max_error=error)

    # Nearly balanced large scalar values exercise true-residual cancellation.
    # The independent direct system uses the full equation, not CG's recurrence.
    large=1e6+100*rng.random(m.shape);large_flat=large.ravel(order='F');reaction=.3+loss
    volume=m.volume;steady_matrix=diags(m.bcdiag+reaction.ravel(order='F')*volume+np.asarray(adj.sum(axis=1)).ravel())-adj
    forcing=(steady_matrix@large_flat-m.source)/volume+.01
    refined,meta=solver.step(m.edges,large,velocity(m.shape,(0,0,0)),m.conductivity,forcing,reaction,.17,
        bc_kind=(1,1,0,0,0,0),bc_value=(1,3,0,0,0,0),bc_diff=(.1,.07,0,0,0,0),tolerance=1e-11)
    exact=spsolve(steady_matrix+diags(volume/.17),volume/.17*large_flat+m.source+forcing*volume)
    error=float(abs(refined.ravel(order='F')-exact).max())
    check('large_nearly_balanced_field_true_residual',error<1e-7 and meta['linear_residual']<1e-9,max_error=error,true_relative_linear_residual=meta['linear_residual'])

    # Exact periodic 3-D traveling Fourier mode tests all velocity components.
    errors=[];conservation=[]
    for n in (8,16,32):
        edges=[np.linspace(0,1,n+1)]*3;centres=(edges[0][1:]+edges[0][:-1])/2
        xyz=np.meshgrid(centres,centres,centres,indexing='ij');speeds=(.3,-.2,.1);vel=velocity((n,n,n),speeds)
        scalar=2+.2*np.prod([np.cos(2*np.pi*x) for x in xyz],axis=0);initial=float(scalar.mean())
        end=.1;steps=int(np.ceil(end*n/0.1));dt=end/steps
        for _ in range(steps):scalar,meta=solver.step(edges,scalar,vel,.02,0.,0.,dt,periodic=(1,1,1))
        exact=2+.2*np.exp(-.02*3*(2*np.pi)**2*end)*np.prod([np.cos(2*np.pi*(x-s*end)) for x,s in zip(xyz,speeds)],axis=0)
        errors.append(float(np.sqrt(np.mean((scalar-exact)**2))));conservation.append(abs(float(scalar.mean())-initial))
    order=float(np.log2(errors[0]/errors[1]));check('periodic_3d_advection_diffusion_refinement',errors[-1]<errors[1]<errors[0] and order>.7 and max(conservation)<1e-12,grids=[8,16,32],rms_errors=errors,observed_order=order,mean_defects=conservation)

    # A uniform through-flow has no temperature/scalar source, even at openings.
    edges=[np.linspace(0,1,9),np.linspace(0,1,5),np.linspace(0,1,4)];shape=(8,4,3);v=velocity(shape,(.2,0,0));uniform=np.full(shape,3.)
    result,meta=solver.step(edges,uniform,v,.02,0.,0.,.1,bc_kind=(1,0,0,0,0,0),bc_value=(3,0,0,0,0,0))
    check('uniform_throughflow',abs(result-uniform).max()<1e-12,max_change=float(abs(result-uniform).max()))
    errors=[]
    for steps in (10,20,40):
        f=np.full(shape,2.);dt=1/steps
        for _ in range(steps):f,_=solver.step(edges,f,velocity(shape,(0,0,0)),.02,0.,1.,dt)
        errors.append(float(abs(f-2/np.e).max()))
    check('implicit_destruction_analytic_refinement',errors[0]/errors[1]>1.8 and errors[1]/errors[2]>1.8,errors=errors)

    # Every rejection must leave the caller's saved field unmodified.
    def rejected(**change):
        kw=dict(edges=edges,field=uniform,velocities=v,diffusivity=.02,source=0.,loss=0.,dt=.1,bc_kind=(1,0,0,0,0,0),bc_value=(3,0,0,0,0,0));kw.update(change)
        try:solver.step(**kw)
        except (RuntimeError,ValueError):return bool(np.all(uniform==3))
        return False
    check('cfl_violation_rejected',rejected(dt=1.))
    bad=[a.copy() for a in v];bad[0][3]*=1.1
    check('inconsistent_mass_flux_rejected',rejected(velocities=bad))
    check('missing_inlet_value_rejected',rejected(bc_kind=(0,)*6))
    seam=[a.copy() for a in v];seam[0][-1]*=1.1
    check('inconsistent_periodic_seam_rejected',rejected(velocities=seam,periodic=(1,0,0)))
    check('negative_destruction_rejected',rejected(loss=-1))
    report={'passed':all(r['passed'] for r in tests),'tests':tests,'elapsed_s':time.perf_counter()-start,
            'scope':'Native 3D conservative scalar transport on fluid-only rectilinear cells. RANS coupling, pressure projection and immersed-wall transport remain separate gates.'}
    atomic_json(ROOT/'verification/scalar_transport.json',report)
    if not report['passed']:raise SystemExit(1)

if __name__=='__main__':main()
