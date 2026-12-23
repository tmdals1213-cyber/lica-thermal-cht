"""Read-only original HX checkpoint comparison with physical LU refinement."""
from pathlib import Path
import os,sys,json,time,argparse,importlib.util,shutil
os.environ.update(OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='16',OMP_DYNAMIC='FALSE',OMP_STACKSIZE='32M')
ap=argparse.ArgumentParser();ap.add_argument('--source',type=Path,required=True);ap.add_argument('--projection-module',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
sys.path.insert(0,str(a.source))
import numpy as np,psutil
from lica_thermal.component_geometry import ComponentCut
from lica_thermal.gyroid_native import NativeGyroid
spec=importlib.util.spec_from_file_location('projection_probe',a.projection_module);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
out=a.output;out.mkdir(parents=True,exist_ok=False);run=a.source/'runs/result';start=time.monotonic()
def write(name,v):
    p=out/name;t=p.with_suffix('.tmp');t.write_text(json.dumps(v,indent=2));t.replace(p)
proc=psutil.Process();proc.cpu_affinity(proc.cpu_affinity()[:16]);proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if os.name=='nt' else 5)
config=json.loads((run/'case_config.json').read_text())
with np.load(run/'hot_newton.npz') as z:x=z['x'].copy();stage=int(z['next_stage']);identity=json.loads(str(z['identity']))
fraction=(.01,.05,.15,.4,1.)[stage]
write('status.json',dict(state='assembling_original_HX_operator',active_solvers=1))
g=ComponentCut('exchanger',config['h_mm'],config['pitch_mm']).build()
p=mod.SurfaceProjection(mod.StreamGeometry(g,1),995.7,config['mass_flow_kg_s'])
if p.audit['ghost_topology_sha256']!=identity['topology']:raise ValueError('Original topology differs')
p.set_mass_flow(config['mass_flow_kg_s']*fraction);speed=p.inlet_speed
case=out/'case';case.mkdir();shutil.copy2(run/'case/grid.dat',case/'grid.dat')
native=NativeGyroid(run/'native_build',case,.0007972/995.7);report={'scope':'Same failed checkpoint / geometry / centered native momentum. Only iterative pressure refinement toggled. Not an accepted full CFD result','cases':{},'fraction':fraction,'operator':p.audit}
def residual(v):
    native.call('reset');faces=p.unpack(p.E@(v*speed)+p.constant);records=[]
    for rk in (1,2,3):
        predicted,dt=native.call('stage',.0005,rk,faces);faces,flux,pressure,audit=p.project(predicted,dt);records.append(audit)
    return p.pack(faces)[p.free]/speed-v,records
try:
    for refine in (False,True):
        label='physical_refinement' if refine else 'original';p.physical_refinement=refine
        write('status.json',dict(state='probing_'+label,active_solvers=1,elapsed_s=time.monotonic()-start))
        row={}
        try:
            f,audits=residual(x);again,_=residual(x);row.update(residual=float(np.max(abs(f))),repeat_difference=float(np.max(abs(f-again))),audits=audits,derivatives=[])
            direction=f/np.linalg.norm(f)
            for eps in (1e-3,1e-5,1e-7):
                step=eps*max(1.,np.linalg.norm(x))
                try:
                    plus,_=residual(x+step*direction);minus,_=residual(x-step*direction)
                    forward=(plus-f)/step;central=(plus-minus)/(2*step)
                    row['derivatives'].append(dict(relative_step=eps,forward_vs_central=float(np.linalg.norm(forward-central)/max(np.linalg.norm(central),1e-30))))
                except mod.ProjectionFailure as e:row['derivatives'].append(dict(relative_step=eps,error=str(e)))
        except mod.ProjectionFailure as e:row['error']=str(e)
        report['cases'][label]=row;write('result.json',report);print(json.dumps({label:row}),flush=True)
    report.update(state='diagnostic_complete',elapsed_s=time.monotonic()-start);write('result.json',report);write('status.json',dict(state='diagnostic_complete',active_solvers=0))
finally:native.call('close')
