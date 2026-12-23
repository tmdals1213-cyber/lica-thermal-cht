"""Track spurious currents over a longer interval after the Laplace check."""
from pathlib import Path
import argparse,json,time
import numpy as np
from .two_phase import FLUID,ROOT,sha,sphere
from lica_thermal.vof import PLIC,GeometricVOF
from lica_thermal.vof_flow import ClosedTwoPhase,peak
from lica_thermal.moving_mass import MovingMassProjection
from lica_thermal.runner import atomic_json


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',required=True,type=Path)
    parser.add_argument('--pressure',type=Path,default=Path('build/moving_mass_002'))
    parser.add_argument('--build',type=Path,default=Path('build/plic_002'))
    args=parser.parse_args()
    clock=time.monotonic()
    old=json.loads((args.run/'result.json').read_text())
    if (any(sha(ROOT/f)!=s for f,s in old['sources'].items()) or
            sha(args.pressure/'moving_mass.dll')!=old['pressure_binary']):
        raise RuntimeError('Code version changed')
    k=PLIC(args.build,2)
    if k.meta['library_sha256']!=old['plic_binary']:
        raise RuntimeError('PLIC version changed')
    out=args.run/'drop_hold'
    out.mkdir(exist_ok=False)
    grid=GeometricVOF(k,(32,)*3,.024/32)
    r=.007
    sigma=.072
    dt=1.e-4
    flow=ClosedTwoPhase(grid,MovingMassProjection(args.pressure),FLUID,[0.,0.,0.],sigma=sigma)
    a0=sphere(32,r,grid.dx[0])
    a=a0.copy()
    u=flow.zeros()
    rows=[]
    def write(state,msg=''):
        atomic_json(out/'history.json',dict(status=state,reason=msg,elapsed_s=time.monotonic()-clock,
            n=32,dt_s=dt,sigma_N_m=sigma,radius_m=r,ref_Pa=2*sigma/r,
            t_capillary_s=float(np.sqrt(FLUID.rho_l*r**3/sigma)),steps=rows,sha256=sha(__file__)))
    try:
        for i in range(100):
            a,u,p,log=flow.advance(a,u,dt,step=i)
            dp=float(p[a>1-1.e-6].mean()-p[a<1.e-6].mean())
            rows.append(dict(t_s=(i+1)*dt,dp_Pa=dp,dp_rel=abs(dp/(2*sigma/r)-1),
                             peak_m_s=peak(u),alpha_L1=float(abs(a-a0).sum()/a0.sum()),
                             liquid_rel=float(abs(a.sum()/a0.sum()-1)),
                             continuity=log['continuity'],kinetic_J=log['kinetic_J']))
            if i in (0,9,24,49,74,99):
                np.savez_compressed(out/f'state_{i+1:03d}.npz',alpha=a,pressure_Pa=p,
                                    **{f'u{d}':v for d,v in enumerate(u)})
                write('running')
    except Exception as exc:
        write('stopped',str(exc))
        raise
    write('complete')
    print(rows[-1])


if __name__=='__main__':
    main()
