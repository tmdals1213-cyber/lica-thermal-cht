"""Independent native steady-map check with a changed pressure backend.

Read-only reuse of archived geometry, momentum library and converged velocity.
No original solver or output file is edited.
"""
from pathlib import Path
import os,sys,json,time,argparse,shutil
os.environ.update(OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='16',OMP_STACKSIZE='32M')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from lica_thermal.gyroid_cut import GyroidCut
from lica_thermal.gyroid_ibm import StreamGeometry,SurfaceProjection
from lica_thermal.gyroid_native import NativeGyroid
from lica_thermal.gyroid_performance import pressure_metrics
from lica_thermal.gyroid_exchanger import WATER,MU
from lica_thermal.cht import sha


def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    a.output=a.output.resolve();a.output.mkdir(exist_ok=False);src=a.source.resolve();start=time.monotonic()
    config=json.loads((src/'case_config.json').read_text());receipt=json.loads((src/'hot_complete.json').read_text())
    assert receipt['report']['nonlinear_residual']<=1e-7 and sha(src/'hot_checkpoint.npz')==receipt['checkpoint_sha256']
    build=json.loads((src/'build_identity.json').read_text());folder=Path(build['path']);meta=build['provenance']
    assert sha(folder/meta['library_file'])==meta['dll_sha256']
    g=GyroidCut.load(src/'geometry.npz',json.loads((src/'geometry_audit.json').read_text()));op=SurfaceProjection(StreamGeometry(g,1),995.7,config['mass_flow'],'amg_cg')
    with np.load(src/'hot_checkpoint.npz') as saved:data={k:saved[k].copy() for k in saved.files}
    faces=[data['velocity_'+str(i)].copy() for i in range(3)];initial=op.pack(faces)[op.free].copy()
    case=a.output/'case';case.mkdir();shutil.copy2(src/'case/grid.dat',case/'grid.dat');native=NativeGyroid(folder,case,MU/WATER['rho_kg_m3']);stages=[]
    try:
        native.call('reset')
        for stage in (1,2,3):
            stamp=time.monotonic();pred,dt=native.call('stage',config['dt'],stage,faces);faces,flux,pressure,audit=op.project(pred,dt)
            row=dict(stage=stage,seconds=time.monotonic()-stamp,iterations=op.iterative.last_iterations,**audit);stages.append(row);print(json.dumps(row),flush=True)
    finally:native.call('close')
    residual=float(np.max(abs(op.pack(faces)[op.free]-initial))/op.inlet_speed)
    new=dict(pressure_Pa=pressure,pressure_defined=op.pressure_defined,**{'velocity_'+str(i):v for i,v in enumerate(faces)},**{'volume_flux_'+str(i):v for i,v in enumerate(flux)})
    old_dp=pressure_metrics(g,1,data)['total_pressure_drop_Pa'];new_dp=pressure_metrics(g,1,new)['total_pressure_drop_Pa'];dp_error=abs(new_dp/old_dp-1)
    pointwise=float(np.max(abs(pressure-data['pressure_Pa']))/max(np.max(abs(data['pressure_Pa'])),1e-30))
    passed=residual<1e-7 and dp_error<1e-5
    result=dict(passed=passed,steady_residual=residual,pressure_drop_relative_difference=dp_error,
        pointwise_pressure_relative_difference=pointwise,pointwise_pressure_matches=pointwise<1e-5,
        scope='Conservative native steady-map and internal port pressure comparison; pointwise pressure also reported separately because redundant cut constraints can make multipliers nonunique',
        stages=stages,elapsed_s=time.monotonic()-start,operator=op.audit)
    (a.output/'result.json').write_text(json.dumps(result,indent=2));print(json.dumps(result));
    if not passed:raise RuntimeError('Native pressure-backend validation failed')


if __name__=='__main__':main()
