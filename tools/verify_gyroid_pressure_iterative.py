"""Compare unchanged mass projection with iterative versus direct pressure."""
from pathlib import Path
import os,sys,json,argparse,time,gc
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,psutil
from lica_thermal.gyroid_cut import GyroidCut
from lica_thermal.gyroid_ibm import StreamGeometry,SurfaceProjection


def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--direct',action='store_true');p.add_argument('--phase',type=int,default=1);a=p.parse_args();a.output.mkdir(exist_ok=False)
    g=GyroidCut.load(a.source/'geometry.npz',json.loads((a.source/'geometry_audit.json').read_text()));stream=StreamGeometry(g,a.phase)
    rng=np.random.default_rng(773);predictors=[[np.zeros_like(x) for x in stream.areas],[rng.normal(0,.003,x.shape) for x in stream.areas]]
    reference=[];results=[];start=time.monotonic()
    if a.direct:
        direct=SurfaceProjection(stream,995.7,.0001)
        for predictor in predictors:reference.append(direct.project(predictor,.0005))
        (a.output/'direct.json').write_text(json.dumps(direct.audit,indent=2));del direct;gc.collect()
    op=SurfaceProjection(stream,995.7,.0001,'amg_cg');(a.output/'operator.json').write_text(json.dumps(op.audit,indent=2))
    for i,predictor in enumerate(predictors):
        stamp=time.monotonic();v,f,pressure,audit=op.project(predictor,.0005)
        row=dict(predictor=i,iterations=op.iterative.last_iterations,seconds=time.monotonic()-stamp,**audit)
        if reference:
            rv,rf,rp,ra=reference[i];vd=max(float(np.max(abs(x-y))) for x,y in zip(v,rv));pd=float(np.max(abs(pressure-rp))/max(np.max(abs(rp)),1e-30))
            row.update(velocity_max_abs_difference=vd,pressure_relative_max_difference=pd)
            if vd>1e-9 or pd>1e-5:raise ValueError('Direct-reference projection mismatch: '+str(row))
        results.append(row);print(json.dumps(row),flush=True)
    report=dict(passed=True,operator=op.audit,results=results,elapsed_s=time.monotonic()-start)
    (a.output/'result.json').write_text(json.dumps(report,indent=2))


if __name__=='__main__':main()
