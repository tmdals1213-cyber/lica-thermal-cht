"""Configure an existing external LICA source package and compiler; no downloads."""
from pathlib import Path
import argparse,json,shutil,sys
ROOT=Path(__file__).resolve().parents[1]
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--lica-source',type=Path,required=True);p.add_argument('--compiler',default='gfortran');a=p.parse_args()
    source=a.lica_source.resolve();compiler=shutil.which(a.compiler)
    if not compiler:raise SystemExit('Fortran compiler not found')
    for name in ['lica.f90','mod_common.f90','mod_flowarray.f90']:
        if not (source/'src'/name).is_file():raise SystemExit('Expected source package containing src/'+name)
    folder=ROOT/'private';folder.mkdir(exist_ok=True);dest=folder/'local_environment.json'
    config=json.loads(dest.read_text()) if dest.exists() else {}
    config.update(python=sys.executable,compiler=str(Path(compiler).resolve()),lica_source=str(source),cpu_affinity_limit=2,priority='below_normal')
    dest.write_text(json.dumps(config,indent=2));print('Configured external source and compiler in ignored private/local_environment.json. No solver started.')
if __name__=='__main__':main()
