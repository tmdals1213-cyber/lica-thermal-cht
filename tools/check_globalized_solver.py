"""Nonlinear domain rejection and pressure conservation regression checks."""
from pathlib import Path
import os,sys,json
os.environ.update(OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='2')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,psutil
from lica_thermal.steady_globalized import damped_root,StageFailure
from lica_thermal.component_geometry import ComponentCut
from lica_thermal.gyroid_ibm import StreamGeometry,SurfaceProjection,ProjectionFailure


def main():
    p=psutil.Process();p.cpu_affinity(p.cpu_affinity()[:2]);p.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if os.name=='nt' else 5)
    checks=[]
    def check(name,ok):
        if not ok:raise AssertionError(name)
        checks.append(name)
    rejected=[0]
    def residual(x):
        if np.any(x<=0):rejected[0]+=1;raise FloatingPointError('Log domain violated')
        return np.log(x)
    x,h=damped_root(residual,np.array([10.,.2]),lambda *v:None,rdiff=1e-6,tolerance=1e-9)
    check('nonlinear_domain_root_recovered',np.max(abs(x-1))<1e-8)
    check('invalid_trial_was_exercised',rejected[0]>0)
    check('every_accepted_step_reduces_residual',all(v['nonlinear_residual']<v['previous_residual'] for v in h))
    check('backtracking_was_exercised',any(v['backtracks']>0 for v in h))
    try:damped_root(residual,np.array([100.,.001]),lambda *v:None,maxiter=1,tolerance=1e-12)
    except StageFailure:bounded=True
    else:bounded=False
    check('iteration_exhaustion_is_failure',bounded)
    g=ComponentCut('exchanger',1.).build();project=SurfaceProjection(StreamGeometry(g,1),995.7,.0016595*.15)
    rng=np.random.default_rng(20261217);details=[]
    for amplitude in (0.,.01,1.,1000.):
        raw=[rng.normal(0,amplitude,v.shape) for v in project.g.areas]
        project.physical_refinement=False
        try:legacy=project.project(raw,.0005)
        except ProjectionFailure:legacy=None
        project.physical_refinement=True
        improved=project.project(raw,.0005);audit=improved[3]
        check('physical_mass_guard_'+str(amplitude),audit['relative_all_cell_mass_defect']<1e-8)
        check('ghost_guard_'+str(amplitude),audit['max_wall_interpolation_residual_m_s']<1e-10)
        difference=None
        if legacy:
            difference=max(float(np.max(abs(a-b))) for a,b in zip(legacy[0],improved[0]))
            check('accepted_velocity_regression_'+str(amplitude),difference<1e-9)
        details.append(dict(amplitude=amplitude,legacy_accepted=legacy is not None,velocity_difference=difference,audit=audit))
    check('physical_refinement_actually_exercised',any(v['audit']['physical_constraint_refinement_steps']>0 for v in details))
    report=dict(passed=True,checks=checks,count=len(checks),pressure_trials=details,scope='Implementation tests; native full-flow and fine geometry verification still required')
    (ROOT/'verification/globalized_solver_001.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)

if __name__=='__main__':main()
