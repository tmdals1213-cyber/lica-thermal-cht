"""Analyze completed true-surface CHT using its archived geometry and fluxes."""
from pathlib import Path
import os,sys,json,argparse
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from lica_thermal.gyroid_cut import GyroidCut
from lica_thermal.gyroid_performance import performance


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    result=json.loads((a.run/'result.json').read_text());assert result['passed'];g=GyroidCut.load(a.run/'geometry.npz',result['geometry']);fields={}
    for name in ('hot','cold'):
        with np.load(a.run/(name+'_checkpoint.npz')) as f:fields[name]={k:f[k].copy() for k in f.files}
    report=performance(g,fields,result);a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2));print(json.dumps(report))


if __name__=='__main__':main()
