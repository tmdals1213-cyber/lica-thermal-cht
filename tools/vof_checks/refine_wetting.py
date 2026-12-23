"""Repeat curved-wall spreading and retraction with halved time-step limits."""
import argparse,json,os
from pathlib import Path
from lica_thermal.runner import atomic_json
from .wetting import ROOT,sha,PLIC,MovingMassProjection,run


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',required=True,type=Path)
    parser.add_argument('--build',type=Path,default=Path('build/plic_002'))
    parser.add_argument('--pressure',type=Path,default=Path('build/moving_mass_002'))
    args=parser.parse_args()
    import psutil
    proc=psutil.Process()
    proc.cpu_affinity(proc.cpu_affinity()[-2:])
    if os.name=='nt':
        proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    os.environ['OMP_NUM_THREADS']='2'
    base=json.loads((args.run/'result.json').read_text())
    k=PLIC(args.build,2)
    if (any(sha(ROOT/p)!=s for p,s in base['sources'].items()) or
            k.meta['library_sha256']!=base['plic_sha'] or
            sha(args.pressure/'moving_mass.dll')!=base['pressure_sha']):
        raise ValueError('Source or binary changed')
    pr=MovingMassProjection(args.pressure)
    folder=args.run/'half_dt'
    folder.mkdir(exist_ok=False)
    rows=[]
    for b in base['runs']:
        if b['kind']!='sphere' or b['theta_deg']==90:
            continue
        theta=b['theta_deg']
        alt=run(k,pr,b['n'],'sphere',theta,folder/f'sphere_{theta}',
                end_ms=b['end_ms'],ceiling=b['ceiling_s']/2,co=b['courant_target']/2)
        if alt['initial_m3']!=b['initial_m3'] or alt['frames'][0]!=b['frames'][0]:
            raise AssertionError('Changed starting cap')
        rows.append(dict(theta_deg=theta,steps=alt['steps'],
                         dr_mm=alt['dr_mm'],dy_mm=alt['dy_mm'],
                         delta_dr_mm=alt['dr_mm']-b['dr_mm'],delta_dy_mm=alt['dy_mm']-b['dy_mm'],
                         end_deg=alt['frames'][-1]['apparent_deg'],
                         delta_deg=alt['frames'][-1]['apparent_deg']-b['frames'][-1]['apparent_deg']))
    atomic_json(folder/'comparison.json',rows)


if __name__=='__main__':
    main()
