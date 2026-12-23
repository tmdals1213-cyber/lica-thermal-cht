"""Same spin-up problem with Newtonian limit and shear-thinning liquid."""
from pathlib import Path
import argparse,json
from lica_thermal.rheology import CarreauYasuda
from lica_thermal.runner import atomic_json
from .spin import spin,PLIC,MovingMassProjection


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    out=p.parse_args().out
    out.mkdir(exist_ok=False,parents=True)
    k=PLIC('build/plic_002',2)
    pr=MovingMassProjection('build/moving_mass_002')
    result={}
    for name,n in [('constant',1.),('thinning',.52)]:
        path=out/name
        path.mkdir()
        law=CarreauYasuda(.025,.001,.03,n)
        row=spin(k,pr,35,12,path,law=law)
        hist=json.loads((path/'35.json').read_text())['history']
        result[name]=dict(row,law=vars(law),
                    min_mu=hist[-1]['pure_liquid_min_Pa_s'],max_mu=hist[-1]['pure_liquid_max_Pa_s'],
                    max_iter=max(r['viscosity_iterations'] for r in hist),
                    max_defect=max(r['relative_mu_change'] for r in hist))
    if not result['thinning']['min_mu']<result['constant']['min_mu']:
        raise AssertionError('Expected reduced viscosity')
    atomic_json(out/'result.json',result)


if __name__=='__main__':
    main()
