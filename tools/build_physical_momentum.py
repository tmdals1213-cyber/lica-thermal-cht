"""Isolated callable physical-time predictor, reusing original LICA operators."""
from pathlib import Path
import argparse,os,sys,json,subprocess
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from build_native_lowmach import customize as density_hooks
from build_native_solid import build_solid
from lica_thermal.cht import sha
from lica_thermal.runner import atomic_json


def build(folder,shape):
    cfg=json.loads((ROOT/'private/local_environment.json').read_text(encoding='utf-8'));compiler=cfg['compiler']
    env=os.environ.copy();env['PATH']=str(Path(compiler).parent)+os.pathsep+env.get('PATH','');env.update(OMP_NUM_THREADS='2',OMP_DYNAMIC='FALSE')
    def extension(files,names):
        density_hooks(files,names)
        # Keep the established native operators/geometry helpers, but do not
        # execute their steady runtime or retain a PROGRAM symbol in the DLL.
        helpers=files['open_sst_native'].split('\nsubroutine CONVBC',1)[1]
        files['open_sst_native']='subroutine CONVBC'+helpers
        files['lica_physical_momentum']=(ROOT/'src/lica_physical_momentum.f90').read_text(encoding='utf-8')
        names.append('lica_physical_momentum')
        files['physical_build_anchor']='program physical_build_anchor\nend program\n';names.append('physical_build_anchor')
    folder=folder.resolve();build_solid(Path(cfg['lica_source']),compiler,folder,env,shape,customize=extension)
    meta=json.loads((folder/'provenance.json').read_text());names=list(meta['compiled_source_sha256'])
    names.remove('physical_build_anchor');dll=folder/'physical_momentum.dll'
    command=[compiler,'-fopenmp','-shared',*[n+'.o' for n in names],'-o',str(dll)]
    with (folder/'build.log').open('a',encoding='utf-8') as log:subprocess.run(command,cwd=folder,env=env,check=True,stdout=log,stderr=subprocess.STDOUT)
    meta.update(grid_cells=list(shape),dll_sha256=sha(dll),dll_command=command,
        extension_sources={str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__),ROOT/'src/lica_physical_momentum.f90',ROOT/'tools/build_native_lowmach.py',ROOT/'tools/build_native_solid.py']},
        scope='Original LICA mass-conservative convection and local-density laminar stress, explicit physical momentum storage; separate pressure/energy coupling required. Fixed whole-cell walls, no rotor or moving SST.')
    atomic_json(folder/'provenance.json',meta);return dll


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--shape',type=int,nargs=3,required=True);a=p.parse_args();print(build(a.output,a.shape))
