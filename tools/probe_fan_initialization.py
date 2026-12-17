"""Reproduce native initialization only in a new isolated diagnostic case."""
from pathlib import Path
import os,sys,argparse,shutil
os.environ.update(OMP_NUM_THREADS='2',OMP_DYNAMIC='FALSE',OMP_STACKSIZE='64M',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',GFORTRAN_UNBUFFERED_ALL='y',PYTHONFAULTHANDLER='1')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import psutil
from lica_thermal.live_fan import LiveFan

p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--build',type=Path,default=ROOT/'build/moving_fan_joint_002');a=p.parse_args()
proc=psutil.Process();proc.cpu_affinity([4,5]);proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
case=a.output.resolve()/'case';case.mkdir(parents=True,exist_ok=False)
source=ROOT/'runs/moving_fan_joint_heated_reference_003/case'
for name in ['grid.dat','lica.in','rotor.in','fan_geometry.in','observer.in','initial.fld','density_initialization.in','run_limit.in']:
    shutil.copy2(source/name,case/name)
# Use the original input-time average, not a later accepted average.
shutil.copy2(ROOT/'runs/fan_workflow_002/fin_loaded_mean/case/fan_average_restart.bin',case/'fan_average_restart.bin')
fan=LiveFan(a.build,case)
print('NATIVE_INITIALIZATION_RETURNED',flush=True)
fan.close()
