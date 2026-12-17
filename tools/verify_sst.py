"""Analytical limits, invariant transformations and decay checks of native SST.

This does not verify k/omega spatial transport, wall-distance geometry, momentum
feedback, or experimental turbulence accuracy.
"""
from pathlib import Path
import json,os,sys,time
os.environ.update(OMP_NUM_THREADS='2',OMP_DYNAMIC='FALSE',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from lica_thermal.turbulence import SST2003m,wall_omega
from lica_thermal.rans import RANSClosure,validate_stress
from lica_thermal.runner import atomic_json


def main():
    import psutil
    process=psutil.Process();process.cpu_affinity(process.cpu_affinity()[:2])
    if os.name=='nt':process.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    start=time.perf_counter();solver=SST2003m();results=[]
    def check(name,passed,**data):
        result={'test':name,'passed':bool(passed),**data};results.append(result);print(json.dumps(result),flush=True)

    zero=np.zeros((3,3));rotation=np.array([[0,-100,0],[100,0,0],[0,0,0.]])
    r=solver.evaluate(.1,10,1e-5,rotation)
    check('rigid_rotation_has_no_production',r['strain'][0]==0 and r['production_k'][0]==0 and r['production_omega'][0]==0)
    # S=1 for unit simple shear. At small wall distance F1=F2=1, limiter inactive.
    shear=zero.copy();shear[0,1]=1
    r=solver.evaluate(.1,10,1e-5,shear)
    check('simple_shear_analytic',abs(r['strain'][0]-1)<1e-14 and abs(r['nu_t'][0]-.01)<1e-14
          and abs(r['production_k'][0]-.01)<1e-14 and abs(r['production_omega'][0]-5/9)<1e-14,
          viscosity_m2_s=float(r['nu_t'][0]),production_k_m2_s3=float(r['production_k'][0]))
    fast=shear*1000;r=solver.evaluate(.1,10,1e-5,fast)
    check('same_limited_production_in_both_equations',abs(r['production_k'][0]-.9)<1e-13
          and abs(r['production_omega'][0]-(5/9)*.9/r['nu_t'][0])<1e-7
          and r['production_omega'][0]<(5/9)*1e6,
          production_k=float(r['production_k'][0]),production_omega=float(r['production_omega'][0]))

    rng=np.random.default_rng(102);grad=rng.normal(size=(128,3,3));grad-=np.trace(grad,axis1=1,axis2=2)[:,None,None]/3*np.eye(3)
    q,_=np.linalg.qr(rng.normal(size=(3,3)));rotated=q@grad@q.T
    r=solver.evaluate(.02,7,.2,grad,gradk_dot_gradw=.03)
    rr=solver.evaluate(.02,7,.2,rotated,gradk_dot_gradw=.03)
    defect=max(float(abs(r[key]-rr[key]).max()) for key in r)
    check('orthogonal_coordinate_invariance',defect<1e-12,max_absolute_difference=defect)
    near=solver.evaluate(.1,10,1e-6,zero);far=solver.evaluate(.1,10,1e6,zero)
    check('inner_outer_coefficient_limits',near['F1'][0]==1 and far['F1'][0]<1e-12
          and abs(near['gamma'][0]-5/9)<1e-14 and abs(far['gamma'][0]-.44)<1e-12
          and abs(wall_omega(1e-5,1e-4)-800000)<1e-8)
    laminar=solver.evaluate(0.,10,.1,fast)
    check('zero_k_finite_limit',laminar['nu_t'][0]==0 and laminar['production_k'][0]==0
          and laminar['alpha_t'][0]==0 and all(np.isfinite(v).all() for v in laminar.values()))
    r1=solver.evaluate(.1,10,.1,shear,pr_t=.7);r2=solver.evaluate(.1,10,.1,shear,pr_t=1.)
    check('turbulent_prandtl_diffusivity',abs(r1['alpha_t'][0]/r2['alpha_t'][0]-1/.7)<1e-14)

    # k'=-beta* k omega, omega'=-beta1 omega^2, inner branch F1=1.
    # Integrate the native sources, compare with the exact homogeneous decay.
    def source(state):
        r=solver.evaluate(state[0],state[1],1e-5,zero)
        return np.array([r['production_k'][0]-r['destruction_k'][0],
                         r['production_omega'][0]-r['destruction_omega'][0]+r['cross_omega'][0]])
    end=2.;initial=np.array([.1,10.]);ratio=1+.075*initial[1]*end
    exact=np.array([initial[0]*ratio**(-.09/.075),initial[1]/ratio]);errors=[]
    for steps in (10,20,40):
        state=initial.copy();dt=end/steps
        for _ in range(steps):
            a=source(state);b=source(state+.5*dt*a);c=source(state+.5*dt*b);d=source(state+dt*c)
            state+=dt/6*(a+2*b+2*c+d)
        errors.append(float(np.linalg.norm((state-exact)/exact)))
    orders=np.log2(np.array(errors[:-1])/errors[1:])
    check('homogeneous_decay_analytic_refinement',min(orders)>3.5 and errors[-1]<1e-7,
          relative_errors=errors,observed_time_orders=orders.tolist())
    rejected=0
    for overrides in ({'k':-.1},{'omega':0},{'distance':0},{'nu':-1},{'rho':0},{'pr_t':0},{'k':float('nan')}):
        kw=dict(k=.1,omega=10,distance=.1,grad_u=zero);kw.update(overrides)
        try:solver.evaluate(**kw)
        except ValueError:rejected+=1
    check('invalid_inputs_rejected',rejected==7,rejected_cases=rejected)
    state=RANSClosure().evaluate(.1,10,1e-5,shear)
    audit=validate_stress(state)
    check('stress_tensor_sign_trace_and_production',abs(state.tau[0,0,1]-.01)<1e-14
          and abs(state.production_raw[0]-.01)<1e-14 and abs(np.trace(state.reynolds_covariance[0])-.2)<1e-14
          and not np.any(state.tau_explicit_correction) and audit['nonrealizable_cells']==0)
    earsm=RANSClosure('EARSMko2005').evaluate(.1,10,1e-5,shear)
    check('selected_earsm_does_not_silently_use_sst',np.any(earsm.tau_explicit_correction)
          and earsm.scalars['sigma_k'][0]==1.1 and 'f_mix' in earsm.scalars and 'F1' not in earsm.scalars)
    report={'passed':all(r['passed'] for r in results),'tests':results,'elapsed_s':time.perf_counter()-start,
            'variant':'SST-2003m','reference':'https://tmbwg.github.io/turbmodels/sst.html',
            'scope':'Local native closure/source verification only; RANS spatial transport and LICA momentum/thermal feedback are not implemented.'}
    atomic_json(ROOT/'verification/sst_closure.json',report)
    if not report['passed']:raise SystemExit(1)

if __name__=='__main__':main()
