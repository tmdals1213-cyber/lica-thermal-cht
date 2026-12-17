"""Compare a resumed outer iteration with its uninterrupted native/CHT state."""
from pathlib import Path
import argparse,json,os,sys
os.environ.update(OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from lica_thermal.cht import native_channel,assemble,load,sha
from lica_thermal.lowmach import face_densities,thermo
from lica_thermal.model import build
from lica_thermal.runner import atomic_json
from run_longitudinal_fin import solve_steady


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--continuous',type=Path,required=True);p.add_argument('--resumed',type=Path,required=True)
    p.add_argument('--output',type=Path,default=ROOT/'verification/lowmach_restart.json');a=p.parse_args()
    r=load(a.resumed/'result.json');iteration=r['outer_iterations'];original=a.continuous/f'flow_{iteration:03d}';restart=a.resumed/f'flow_{iteration:03d}'
    spec=load(a.continuous/'input.json');m=build(spec['thermal_model']);rho0,cp,_=thermo(spec)
    cfg,edges,faces,nut,record=native_channel(original);rho=np.loadtxt(original/'case/density.dat');rf=face_densities(rho,m.shape,rho0)
    problem=assemble(m,faces,nut,rho0,cp,.9,record,periodic_z=True,density_field=rho,face_density=rf)
    temp,interface,thermal=solve_steady(problem)
    with np.load(a.resumed/'fields.npz') as f:
        te=float(abs(temp.reshape(m.shape,order='F')-f['temperature_K']).max())
        de=float(abs(rho.reshape(m.shape,order='F')-f['density_kg_m3']).max())
    fields_equal=(original/'case/open_sst_fields.csv').read_bytes()==(restart/'case/open_sst_fields.csv').read_bytes()
    # The full native binary includes a case/source identity. The native input
    # provenance is also equal for this replay, so compare the whole checkpoint.
    checkpoints_equal=(original/'case/open_sst_checkpoint.bin').read_bytes()==(restart/'case/open_sst_checkpoint.bin').read_bytes()
    report=dict(passed=bool(fields_equal and checkpoints_equal and te==0 and de==0),outer_iteration=iteration,
        native_fields_exactly_equal=fields_equal,native_checkpoints_exactly_equal=checkpoints_equal,temperature_max_difference_K=te,
        density_max_difference_kg_m3=de,continuous=str(a.continuous),resumed=str(a.resumed),scope='Exact restart of the coupled steady nonlinear iteration; not a physical transient accuracy check')
    atomic_json(a.output,report);print(json.dumps(report,indent=2))
    if not report['passed']:raise SystemExit(1)


if __name__=='__main__':main()
