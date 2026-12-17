"""Prepare or run one explicit geometry/material/boundary CHT case."""
from pathlib import Path
import argparse,json,os,sys,shutil
os.environ.update(OMP_NUM_THREADS='2',OMP_DYNAMIC='FALSE',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from lica_thermal.case_input import compile_case,digest,check_package
from lica_thermal.runner import atomic_json

FRONTEND=['lica_thermal/case_input.py','tools/run_cht_case.py']


def prepare(case,out):
    case=Path(case).resolve();out=Path(out).resolve()
    original=json.loads(case.read_text(encoding='utf-8'))
    spec,audit=compile_case(original,case.parent)  # reject invalid cases before creating output
    out.mkdir(parents=True,exist_ok=False)
    portable=json.loads(json.dumps(original));files=['input.json','compiled_case.json','preflight.json','portable_input.json']
    for index,body in enumerate(portable['geometry']['bodies']):
        g=body['geometry']
        if g['type']=='stl':
            source=(case.parent/g['file']).resolve();name=f'assets/body_{index:03d}.stl'
            (out/'assets').mkdir(exist_ok=True);shutil.copy2(source,out/name);g['file']=name;files.append(name)
    spec,audit=compile_case(portable,out)
    spec['input_interface']['frontend_sha256']={p:digest(ROOT/p) for p in FRONTEND}
    atomic_json(out/'input.json',original);atomic_json(out/'portable_input.json',portable)
    atomic_json(out/'compiled_case.json',spec);atomic_json(out/'preflight.json',audit)
    manifest=dict(version=1,source_input=str(case),files_sha256={p:digest(out/p) for p in files},
        frontend_sha256=spec['input_interface']['frontend_sha256'],
        restart='Reuse this prepared package. The native/thermal solver independently checks all equation-source identities.')
    atomic_json(out/'manifest.json',manifest)
    return audit


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--vtk-module-dir',type=Path,help='Optional existing VTK module directory for STL input')
    commands=p.add_subparsers(dest='command',required=True)
    prep=commands.add_parser('prepare');prep.add_argument('--case',type=Path,required=True);prep.add_argument('--output',type=Path,required=True)
    run=commands.add_parser('run');run.add_argument('--prepared',type=Path,required=True);run.add_argument('--output',type=Path,required=True)
    run.add_argument('--source',type=Path);run.add_argument('--compiler');run.add_argument('--resume',type=Path);run.add_argument('--stop-after-outer',type=int)
    a=p.parse_args()
    if a.vtk_module_dir:sys.path.insert(0,str(a.vtk_module_dir.resolve()))
    if a.command=='prepare':
        print(json.dumps(prepare(a.case,a.output),indent=2));return
    manifest=check_package(a.prepared)
    for path,value in manifest['frontend_sha256'].items():
        if digest(ROOT/path)!=value:raise ValueError('Input frontend changed; prepare a new package instead of reusing old inputs')
    local=json.loads((ROOT/'private/local_environment.json').read_text(encoding='utf-8')) if (ROOT/'private/local_environment.json').exists() else {}
    source=a.source or local.get('lica_source');compiler=a.compiler or local.get('compiler')
    if not source or not compiler:raise ValueError('Provide --source and --compiler, or configure private/local_environment.json')
    from run_lowmach_cht import execute
    result=execute(a.prepared.resolve()/'compiled_case.json',Path(source).resolve(),compiler,a.output.resolve(),resume=a.resume,stop_outer=a.stop_after_outer)
    atomic_json(a.output/'input_package.json',dict(prepared=str(a.prepared.resolve()),manifest=manifest))
    print(json.dumps(result,indent=2))
    if not result['passed'] and a.stop_after_outer is None:raise SystemExit(2)


if __name__=='__main__':main()
