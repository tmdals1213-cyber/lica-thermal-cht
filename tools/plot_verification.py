"""Plot saved reference results; no solver is started."""
from pathlib import Path
import argparse,json,os
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser();p.add_argument('--suite',type=Path,required=True);a=p.parse_args()
    rans=a.suite/'rans_channel';heat=a.suite/'convection';spec=json.loads((rans/'case.json').read_text())
    dns=np.loadtxt(ROOT/'reference/MKM1999/chan395.means')
    fig,axes=plt.subplots(1,2,figsize=(11.5,4.4),layout='constrained')
    for n in spec['grids']:
        fields=np.load(rans/f'ny{n}/fields.npz');axes[0].semilogx(fields['y_plus'],fields['u_plus'],label=f'SST-2003m, {n} cells',lw=1.5)
    axes[0].semilogx(dns[1:,1],dns[1:,2],'k.',ms=3,label='MKM DNS, Re_tau=392.24')
    axes[0].set(xlabel='Wall distance y+',ylabel='Mean velocity u+',title='Solved U, k, omega: wall-normal reference',xlim=(.05,400))
    for prt in (.7,.9,1.1):
        data=np.load(heat/f'temperature_prt_{prt:.1f}.npz')
        axes[1].plot(data['y_m']/.01,350-data['temperature_K'],label=f'Pr_t={prt:.1f}',lw=1.8)
    axes[1].set(xlabel='Wall-normal coordinate y / half-height',ylabel='Wall-to-fluid temperature difference [K]',
                title='Fluid-only convection: same RANS velocity')
    for ax in axes:
        ax.grid(alpha=.2);ax.legend(fontsize=8,loc='best')
    fig.suptitle('LICA extension verification: reference cases (not native 3D RANS or CHT)',fontsize=12)
    path=ROOT/'verification/channel_reference.png';fig.savefig(path,dpi=180);plt.close(fig);print(path)

if __name__=='__main__':main()
