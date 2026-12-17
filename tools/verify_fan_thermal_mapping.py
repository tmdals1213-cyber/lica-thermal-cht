"""Check actual native fan-face import and constant-temperature preservation."""
from pathlib import Path
import argparse,os,sys,json
os.environ.update(OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from lica_thermal.fan_system import read_snapshot,fixed_model
from lica_thermal.projection import PressureProjection
from lica_thermal.cht import assemble
from lica_thermal.runner import atomic_json
from run_longitudinal_fin import solve_steady


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True);p.add_argument('--field',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    spec,edges,faces,pressure,nut,record=read_snapshot(a.run,a.field);spec['thermal']['base_power_W']=0.
    model,start=fixed_model(spec,edges);cropped=[v[start:].copy() for v in faces]
    cropped[1][:,0,:]=0;cropped[1][:,-1,:]=0;cropped[2][:,:,0]=0;cropped[2][:,:,-1]=0
    mapped,pc,meta=PressureProjection().project(model.edges,cropped,1.,rho=spec['fluid']['rho_kg_m3'],
        bc_kind=(0,1,0,0,0,0),fluid=model.fluid.reshape(model.shape,order='F'))
    f=spec['fluid'];problem=assemble(model,mapped,nut[start:],f['rho_kg_m3'],f['cp_J_kgK'],.9,record,periodic_z=False)
    temp,interface,thermal=solve_steady(problem);error=float(abs(temp-f['inlet_temperature_K']).max())
    result=dict(passed=bool(error<1e-6 and meta['max_divergence_after_1_s']<1e-7),
        isothermal_error_K=error,native_snapshot=record,thermal_cells=model.n,mapping=meta,
        scope='Actual startup fan face-field import, conservative thermal mapping and uniform-temperature preservation only. No operating-point or cooling result.')
    atomic_json(a.output,result);print(json.dumps(result,indent=2))
    if not result['passed']:raise SystemExit(1)


if __name__=='__main__':main()
