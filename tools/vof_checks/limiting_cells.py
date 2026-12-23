"""Locate small cells that set the timestep in saved curved-wall fields."""
import argparse
import json
from pathlib import Path
import numpy as np
from lica_thermal.runner import atomic_json
from .wetting import PLIC,support


def limit(grid,folder):
    report=json.loads((folder/'result.json').read_text())
    saved=[]
    for path in sorted(folder.glob('frame_*.npz')):
        with np.load(path) as z:
            if not float(z['t_s']):
                continue
            q=[z[f'u{d}']*area for d,area in enumerate(grid.areas)]
            leaving=np.zeros(grid.shape)
            for d,f in enumerate(q):
                low=np.take(f,np.arange(grid.shape[d]),axis=d)
                high=np.take(f,np.arange(1,grid.shape[d]+1),axis=d)
                leaving+=np.maximum(high,0)-np.minimum(low,0)
            rate=leaving*grid.inv
            idx=np.unravel_index(rate.argmax(),rate.shape)
            assert abs(float(rate[idx])-grid.flow(q))<1.e-8
            a=z['alpha']
            near=(a>1.e-6)&(a<1-1.e-6)
            saved.append(dict(t_s=float(z['t_s']),cell_ijk=[int(i) for i in idx],
                              open_fraction=float(grid.eps[idx]),alpha=float(a[idx]),
                              global_out_rate_s=float(rate[idx]),mixed_out_rate_s=float(rate[near].max()),
                              courant_limit_us=report['courant_target']*1.e6/float(rate[idx])))
    return dict(n=report['n'],angle=report['theta_deg'],steps=report['steps'],
                saved=saved,worst_saved=min(saved,key=lambda v:v['courant_limit_us']))


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--run',required=True,type=Path)
    ap.add_argument('--build',type=Path,default=Path('build/plic_002'))
    args=ap.parse_args()
    k=PLIC(args.build,1)
    results=[]
    for n,base in ((24,args.run),(32,args.run/'grid32')):
        grid,_=support(k,n,'sphere')
        for theta in (60,90,120):
            results.append(limit(grid,base/f'sphere_{theta}'))
    atomic_json(args.run/'courant.json',results)
    for r in results:
        m=r['worst_saved']
        print(r['n'],r['angle'],r['steps'],m['cell_ijk'],m['open_fraction'],m['alpha'],
              m['courant_limit_us'],m['global_out_rate_s']/m['mixed_out_rate_s'])
