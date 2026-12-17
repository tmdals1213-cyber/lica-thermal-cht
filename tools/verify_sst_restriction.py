"""Analytical cell-average and conservation checks for cross-mesh comparison."""
from pathlib import Path
import argparse, json, os, sys
os.environ.update(OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from compare_native_sst_yrefine import restrict_y,sha
from lica_thermal.runner import atomic_json


def verify():
    # Deliberately nonuniform nested cells and more than one x/z/component.
    f=np.array([0.,.01,.04,.1,.3,.4,.65,.8,1.])
    c=f[[0,2,5,8]]
    offset=np.arange(24.).reshape(2,1,3,4)
    fc=.5*(f[1:]+f[:-1]);cc=.5*(c[1:]+c[:-1])
    metrics={}
    for name,values,expected in [
        ('constant',np.broadcast_to(offset,(2,len(f)-1,3,4)),np.broadcast_to(offset,(2,len(c)-1,3,4))),
        ('linear_exact_cell_averages',offset+3*fc[None,:,None,None],offset+3*cc[None,:,None,None]),
        ('quadratic_exact_cell_averages',offset+((f[1:]**3-f[:-1]**3)/(3*np.diff(f)))[None,:,None,None],
            offset+((c[1:]**3-c[:-1]**3)/(3*np.diff(c)))[None,:,None,None])]:
        actual=restrict_y(values,f,c);error=float(abs(actual-expected).max())
        metrics[name]=dict(maximum_absolute_error=error,limit=1e-13,passed=error<1e-13)
    rng=np.random.default_rng(7381);values=rng.normal(size=(2,len(f)-1,3,4))
    coarse=restrict_y(values,f,c)
    error=float(abs(np.einsum('ijkl,j->ikl',values,np.diff(f))-np.einsum('ijkl,j->ikl',coarse,np.diff(c))).max())
    metrics['integral_conservation']=dict(maximum_absolute_error=error,limit=1e-14,passed=error<1e-14)
    for name,edges in [('nonnested',[0,.05,.4,1]),('different_bounds',[.01,.04,.4,1]),('nonmonotone',[0,.4,.04,1]),('empty',[])]:
        try:restrict_y(values,f,np.array(edges));rejected=False
        except ValueError:rejected=True
        metrics[name+'_rejected']=dict(passed=rejected)
    return dict(passed=all(m['passed'] for m in metrics.values()),checks=metrics,
                source_sha256=sha(ROOT/'tools/compare_native_sst_yrefine.py'),
                scope='Analytical polynomial cell averages, arbitrary-field integral conservation, invalid-mesh rejection; not a native-flow validation.')


if __name__=='__main__':
    import psutil
    proc=psutil.Process();proc.cpu_affinity(proc.cpu_affinity()[:2])
    if os.name=='nt':proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    report=verify();atomic_json(a.output,report);print(json.dumps(report,indent=2))
    if not report['passed']:raise SystemExit(1)
