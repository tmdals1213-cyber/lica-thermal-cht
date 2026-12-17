"""Plot saved native periodic-channel verification; never starts a solver."""
from pathlib import Path
import argparse,json,os
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--native-run',type=Path,required=True)
    p.add_argument('--timestep-run',type=Path,required=True);a=p.parse_args()
    run=json.loads((a.native_run/'status.json').read_text())
    time=json.loads((a.timestep_run/'status.json').read_text())
    if not run.get('passed') or not time.get('passed'):raise ValueError('Only accepted saved runs can be plotted')
    cases=run['cases'];grids=np.array([c['half_channel_cells'] for c in cases]);colors=['#2781b6','#e58331','#29986f']
    fig,ax=plt.subplots(2,2,figsize=(12,8),layout='constrained')
    for index,c in enumerate(cases):
        n=c['half_channel_cells'];folder=a.native_run/f'half_ny{n}'
        spec=json.loads((folder/'case.json').read_text())
        values=np.loadtxt(folder/'rans_profile.csv',skiprows=1,delimiter=',')[:n]
        half=np.load(folder/'reference_fields.npz')['edges_m'][-1]
        utau=np.sqrt(spec['acceleration_m_s2']*half)
        ax[0,0].semilogx(values[:,0]*utau/spec['nu_m2_s'],values[:,1]/utau,label=f'Native: {n} cells / half-height',color=colors[index%3])
    reference=np.load(folder/'reference_fields.npz')
    ax[0,0].semilogx(reference['y_plus'],reference['u_plus'],'k--',lw=1,label='Independent FV reference, finest grid')
    ax[0,0].set(xlabel='Wall distance y+',ylabel='Mean velocity u+',title='Calculated velocity profiles')
    bulk=np.array([c['bulk_velocity_m_s'] for c in cases]);cf=1/bulk**2
    ax[0,1].plot(grids[1:],100*abs(np.diff(bulk)/bulk[:-1]),'o-',label='Bulk velocity change')
    ax[0,1].plot(grids[1:],100*abs(np.diff(cf)/cf[:-1]),'s-',label='Cf change (same pressure forcing)')
    ax[0,1].axhline(1,ls=':',color='C0',label='Bulk limit: 1%');ax[0,1].axhline(2,ls=':',color='C1',label='Cf limit: 2%')
    ax[0,1].set(xlabel='Finer grid cells / half-height',ylabel='Change from previous grid [%]',title='Spatial self-convergence',xticks=grids[1:])
    for name,marker in [('momentum','o'),('k','s'),('omega','^')]:
        data=[c['stationary_balance_audit']['scaled_equation_residuals'][name] for c in cases]
        ax[1,0].semilogy(grids,data,marker+'-',label=f'{name}: stationary residual')
    ax[1,0].semilogy(grids,[max(c['stationary_balance_audit']['wall_shear_relative_errors']) for c in cases],'D-',color='black',label='Wall shear / pressure balance error')
    ax[1,0].axhline(1e-7,ls=':',color='gray',label='Equation limit: 1e-7')
    ax[1,0].axhline(1e-6,ls='--',color='black',label='Shear balance limit: 1e-6')
    ax[1,0].set(xlabel='Cells / half-height',ylabel='Dimensionless error',title='Final spatial equations, not step changes',xticks=grids)
    for name,m in time['metrics'].items():
        values=[m['coarse_pair_relative_L2'],m['fine_pair_relative_L2']]
        ax[1,1].loglog([.0005,.00025],values,'o-',label=f"{name}; observed p={m['observed_order']:.2f}")
    ax[1,1].set(xlabel='Larger timestep in each halving pair [s]',ylabel='Pair difference / finest-field L2 norm',title='Transient timestep check at t = 0.1 s')
    for axes in ax.flat:axes.grid(alpha=.2);axes.legend(fontsize=8)
    fig.suptitle('LICA + SST-2003m | Native periodic plane-channel verification\nFully developed; Re_tau = 392.24. General inlet/outlet, EARSM and CHT remain separate gates.',fontsize=13)
    path=ROOT/'verification/native_rans_verification.png';fig.savefig(path,dpi=180);plt.close(fig);print(path)


if __name__=='__main__':main()
