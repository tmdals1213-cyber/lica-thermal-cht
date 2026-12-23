"""Differential heating at Ra=1000, Pr=0.71 with spanwise symmetry walls."""
import argparse
from pathlib import Path
import numpy as np
from lica_thermal.vof import PLIC, GeometricVOF
from lica_thermal.vof_flow import ClosedTwoPhase,Phases
from lica_thermal.moving_mass import MovingMassProjection
from lica_thermal.runner import atomic_json
from lica_thermal.thermal_cavity import ThermalCavity


def solve(kernel,pr,n,out,ra=1000.,insert=False):
    L=.01
    h=L/n
    alpha=2.2e-5
    nu=.71*alpha
    rho=1.2
    beta=1/300.
    delta=ra*nu*alpha/(9.81*beta*L**3) if ra else 10.
    if insert:
        from lica_thermal.vof_wetting import embedded_grid
        i,j,z=np.indices((n+1,n+1,3))
        grid=embedded_grid(kernel,(i-n/2)**2+(j-n/2)**2-(.163*n)**2,h)
    else:
        grid=GeometricVOF(kernel,(n,n,2),h)
    flow=ClosedTwoPhase(grid,pr,Phases(rho,rho,rho*nu,rho*nu),
                        [0,-9.81 if ra else 0.,0],slip_axes=(2,),max_vof_substeps=16 if insert else 1)
    cavity=ThermalCavity(flow,alpha,beta,(300+delta/2,300-delta/2))
    T=np.broadcast_to(300+delta*(.5-(np.arange(n)[:,None,None]+.5)/n),grid.shape).copy()
    u=flow.zeros()
    t=0.
    peak_error=0.
    for i in range(2400):
        dt=flow.timestep(u,.004*L**2/alpha,courant=.34)
        T1,v,p,log=cavity.advance(T,u,dt,step=i)
        change=max(np.max(abs(v[d]-u[d])) for d in range(3))*L/alpha
        rel=max(change,float(abs(T1-T).max()/delta))/(dt*alpha/L**2)
        t+=dt
        T,u=T1,v
        peak_error=max(peak_error,abs(log['thermal_residual_K_m3']))
        if rel<1.e-5:
            break
    else:
        raise RuntimeError('Cavity not steady')
    Nu=lambda side:float(2*n*abs(T[side].mean()-cavity.wall[side])/delta)
    result=dict(n=n,steps=i+1,t_s=t,Ra=ra,Pr=.71,delta_K=delta,Nu_hot=Nu(0),Nu_cold=Nu(-1),
                circulation=float(u[1][0,n//2,:].mean()*L/alpha),
                max_thermal_residual_K_m3=peak_error,residual=rel)
    if insert:
        result.update(cylinder_diameter_m=.326*L,cut_cells=int(grid.partial.sum()))
    if abs(Nu(0)-Nu(-1))>1.e-5 or (not insert and abs(Nu(0)-(1.118 if ra else 1.))>.08):
        raise AssertionError(result)
    if ra and not (u[1][0,n//2,:].min()>0 and u[1][-1,n//2,:].max()<0):
        raise AssertionError('Wrong natural-convection direction')
    np.savez_compressed(out/f'cavity_{n}_{int(ra)}.npz',T=T,p=p,volume=grid.vol,**{f'u{d}':w for d,w in enumerate(u)})
    print(result,flush=True)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--insert',action='store_true')
    args=parser.parse_args()
    out=args.out
    out.mkdir(exist_ok=False,parents=True)
    k=PLIC('build/plic_002',2)
    pr=MovingMassProjection('build/moving_mass_002')
    rows=[solve(k,pr,24 if args.insert else 10,out,0,insert=args.insert)]
    for n in ((24,32) if args.insert else (12,20,32)):
        rows.append(solve(k,pr,n,out,insert=args.insert))
        if args.insert and n==24 and rows[-1]['Nu_hot']<=rows[0]['Nu_hot']:
            raise AssertionError('No convective enhancement at equal grid and geometry')
        atomic_json(out/'result.json',rows)
