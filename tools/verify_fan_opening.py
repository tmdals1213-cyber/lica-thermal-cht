"""Compile the real opening routines and check pressure-gradient consistency."""
from pathlib import Path
import argparse,os,sys,subprocess,json,shutil
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from fan_boundary_source import corrected_source
from build_lica import FLAGS
from lica_thermal.cht import sha
from lica_thermal.projection import PressureProjection


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--archived-build',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
    compiler=json.loads((ROOT/'private/local_environment.json').read_text(encoding='utf-8'))['compiler']
    names=['mod_common','mod_flowarray','mod_poiss_mgbicg','ambient_boundaries','fan_pressure_predictor_test']
    for n in names[:3]:shutil.copy2(a.archived_build/(n+'.f90'),out/(n+'.f90'))
    original=(a.archived_build/'ambient_boundaries.f90').read_text(encoding='utf-8')
    (out/'ambient_boundaries.f90').write_text(corrected_source(original),encoding='utf-8')
    shutil.copy2(ROOT/'src/benchmarks/fan_pressure_predictor_test.f90',out/'fan_pressure_predictor_test.f90')
    env=os.environ.copy();env['PATH']=str(Path(compiler).parent)+os.pathsep+env.get('PATH','')
    with (out/'build.log').open('w') as log:
        for n in names:subprocess.run([compiler,*FLAGS,'-fcheck=bounds','-c',n+'.f90','-o',n+'.o'],cwd=out,env=env,check=True,stdout=log,stderr=subprocess.STDOUT)
        subprocess.run([compiler,'-fopenmp',*[n+'.o' for n in names],'-o','test.exe'],cwd=out,env=env,check=True,stdout=log,stderr=subprocess.STDOUT)
    result=subprocess.run([str(out/'test.exe')],cwd=out,env=env,check=True,capture_output=True,text=True)
    errors=np.fromstring(result.stdout,sep=' ')
    # Independent pressure projection: an arbitrary uniform interior pressure
    # offset must be removed, leaving quiescent fluid at equal ambient pressure.
    edges=[np.linspace(0,4,5),np.linspace(0,2,3),np.linspace(0,2,3)];dt=.1;p0=.25
    u=np.zeros((5,2,2));v=np.zeros((4,3,2));w=np.zeros((4,2,3));u[0]=-2*dt*p0;u[-1]=2*dt*p0
    mapped,phi,audit=PressureProjection().project(edges,[u,v,w],dt,rho=1.,periodic=(0,0,0),bc_kind=(1,1,0,0,0,0))
    pe=float(np.max(abs(phi+p0)));ve=max(float(np.max(abs(t))) for t in mapped)
    receipt=dict(passed=bool(errors.size==3 and errors.max()<1e-13 and pe<1e-12 and ve<1e-12),
        native_predictor_errors=errors.tolist(),independent_projection_pressure_offset_error=pe,independent_projection_velocity_error=ve,
        scope='Actual Fortran pressure predictor consistency and independent projection coupling; not settled fan performance',
        source_sha256={n:sha(ROOT/n) for n in ['src/fan_pressure_predictor.f90','src/benchmarks/fan_pressure_predictor_test.f90','tools/fan_boundary_source.py']})
    (out/'result.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf-8');print(json.dumps(receipt,indent=2))
    if not receipt['passed']:raise RuntimeError('Opening implementation checks failed')


if __name__=='__main__':main()
