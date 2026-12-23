"""Build the independent CPU PLIC kernel without changing a running solver."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    root=Path(__file__).resolve().parents[1]
    p=argparse.ArgumentParser()
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--compiler')
    p.add_argument('--debug',action='store_true')
    a=p.parse_args()
    compiler=a.compiler
    if compiler is None:
        cfg=root/'private/local_environment.json'
        compiler=json.loads(cfg.read_text())['compiler'] if cfg.exists() else 'gfortran'
    exe=shutil.which(compiler)
    if not exe:
        raise FileNotFoundError(compiler)
    out=a.output.resolve()
    out.mkdir(exist_ok=False,parents=True)
    env=os.environ.copy()
    env['PATH']=str(Path(exe).parent)+os.pathsep+env.get('PATH','')
    src=root/'src/plic3d.f90'
    shutil.copyfile(src,out/src.name)
    lib=out/('plic3d.dll' if os.name=='nt' else 'libplic3d.so')
    flags=['-O3','-std=f2008','-fopenmp','-frecursive','-ffree-line-length-none','-Wall','-shared']
    if os.name!='nt':
        flags.append('-fPIC')
    if a.debug:
        flags.extend(['-fcheck=all','-ffpe-trap=invalid,zero,overflow','-g'])
    result=subprocess.run([exe,*flags,src.name,'-o',lib.name],cwd=out,env=env,
                          capture_output=True,text=True)
    (out/'build.log').write_text(result.stdout+result.stderr)
    result.check_returncode()
    metadata=dict(source_sha256=digest(src),library_file=lib.name,library_sha256=digest(lib),
                  compiler=exe,flags=flags,compiler_version=subprocess.check_output(
                  [exe,'--version'],text=True,env=env).splitlines()[0])
    (out/'provenance.json').write_text(json.dumps(metadata,indent=2))
    print(lib)


if __name__=='__main__':
    main()
