"""Build a credential-free, explicitly allowlisted Linux/PBS case package."""
from pathlib import Path
import argparse, json, hashlib, shutil, tarfile
ROOT=Path(__file__).resolve().parents[1]
MODULES=['__init__','gyroid_cut','gyroid_ibm','gyroid_native','gyroid_cut_cht',
         'gyroid_exchanger','gyroid_steady','model','runner','native','cht','thermal_linear','pressure_linear','resources']
TOOLS=['run_gyroid_surface','build_gyroid_native','run_native_channel','build_lica','recover_gyroid_thermal','guard_gyroid_job']


def prepare(out,n,mass,tag):
    if not tag.replace('_','').isalnum():raise ValueError('Use an alphanumeric case tag')
    out.mkdir(parents=True,exist_ok=False)
    files=[Path('lica_thermal')/(name+'.py') for name in MODULES]
    files += [Path('tools')/(name+'.py') for name in TOOLS]
    files += [Path('src/gyroid_native_api.f90')]
    for rel in files:
        dest=out/rel;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/rel,dest)
    original=Path(json.loads((ROOT/'private/local_environment.json').read_text())['lica_source'])
    for name in ('mod_common.f90','mod_flowarray.f90','lica.f90'):
        dest=out/'original_lica/src'/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(original/'src'/name,dest)
    job=f'''#!/bin/bash
#PBS -N {tag[:15]}
#PBS -q workq
#PBS -l select=1:ncpus=16:mem=40gb
#PBS -l place=excl
#PBS -l walltime=02:00:00
#PBS -j oe
#PBS -m n
set -euo pipefail
cd "$PBS_O_WORKDIR"
source /etc/profile.d/modules.sh
module load python/anaconda3 devtoolset/7
export OMP_NUM_THREADS=16 OMP_DYNAMIC=FALSE OMP_STACKSIZE=32M
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 GYROID_THREADS=16
export GYROID_LICA_SOURCE="$PWD/original_lica"
export GYROID_COMPILER="$(command -v gfortran)"
ulimit -s 65536
python -c 'import os,socket,json,numpy,scipy,psutil; json.dump(dict(host=socket.gethostname(),pbs_job_id=os.environ.get("PBS_JOBID"),numpy=numpy.__version__,scipy=scipy.__version__,affinity=psutil.Process().cpu_affinity()),open("environment.json","w"),indent=2)'
python -u tools/run_gyroid_surface.py --n {n} --mass-flow {mass:.17g} --method steady_krylov --steps 100 --output runs/result > run.log 2>&1
'''
    (out/'job.pbs').write_text(job,encoding='utf-8',newline='\n')
    manifest={str(p.relative_to(out)).replace('\\','/'):hashlib.sha256(p.read_bytes()).hexdigest() for p in out.rglob('*') if p.is_file()}
    (out/'package.json').write_text(json.dumps(dict(tag=tag,n=n,mass_flow_each_kg_s=mass,threads=16,files=manifest,
        scope='One OpenMP case on one PBS node. No MPI domain decomposition; original LICA copyright retained. No credentials or private environment exported.'),indent=2))
    archive=out.with_suffix('.tar.gz')
    with tarfile.open(archive,'w:gz') as t:
        for p in out.rglob('*'):
            if p.is_file():t.add(p,arcname=str(p.relative_to(out)))
    print(json.dumps(dict(archive=str(archive),bytes=archive.stat().st_size,sha256=hashlib.sha256(archive.read_bytes()).hexdigest())))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--n',type=int,required=True)
    p.add_argument('--mass-flow',type=float,required=True);p.add_argument('--tag',required=True);a=p.parse_args()
    prepare(a.output,a.n,a.mass_flow,a.tag)
