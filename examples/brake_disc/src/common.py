from pathlib import Path
import sys,os,json,hashlib,time
import numpy as np
CASE=Path(__file__).resolve().parents[1]
LICA=Path(os.environ.get('LICA_REPO',str(CASE.parents[1]))).resolve()
OUT=CASE/'deliverables'
sys.path.insert(0,str(LICA));sys.path.insert(0,str(LICA/'tools'))
CFG=json.loads((CASE/'CASE_SETUP.json').read_text())
from lica_thermal.atomic_io import atomic_json

def write(path,data):
    try:return atomic_json(path,data)
    except OSError as exc:
        if Path(path).name!='status.json':raise
        data['status_io_warnings']=data.get('status_io_warnings',0)+1
        print(json.dumps(dict(event='monitor_write_warning',count=data['status_io_warnings'],error=str(exc))),file=sys.stderr,flush=True)
        return None

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1048576),b''):h.update(block)
    return h.hexdigest()
def cfg_copy(h=None):
    c=json.loads(json.dumps(CFG))
    if h is not None:c['spacing_m']=h;c['shape']=[round(x/h) for x in c['domain_m']]
    return c


def build_native(folder,shape):
    """Use explicit local paths; never create or bundle private configuration."""
    import shutil
    from build_gyroid_native import build
    source=os.environ.get('LICA_SOURCE')
    compiler=shutil.which(os.environ.get('FC','gfortran'))
    if not source or compiler is None:
        raise RuntimeError('Set LICA_SOURCE to the separately obtained upstream package and FC to gfortran')
    return build(folder,shape,source_root=source,compiler=compiler,advection='donor_cell')
