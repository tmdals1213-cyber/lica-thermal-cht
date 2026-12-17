"""Actual same-position bulk profiles at two independently solved flow rates."""
from pathlib import Path
import os,json
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
ROOT=Path(__file__).resolve().parents[1]


def main():
    pairs=[('gyroid_deterministic_001','gyroid_surface_separated_002'),
           ('gyroid_hpc_001_flow2x_fixed','gyroid_flow2x_001')]
    fig,axes=plt.subplots(1,2,figsize=(13,6),sharey=True,facecolor='#f7f9fc')
    fig.subplots_adjust(left=.07,right=.97,bottom=.22,top=.74,wspace=.13)
    for ax,(run,report) in zip(axes,pairs):
        r=json.loads((ROOT/'runs'/run/'result.json').read_text());a=json.loads((ROOT/'reports'/report/'temperature_audit.json').read_text())
        ax.plot(np.array(a['x_m'])*1000,a['hot_bulk_C'],color='#b8352c',lw=2.5,label='Hot water  ->')
        ax.plot(np.array(a['x_m'])*1000,a['cold_bulk_C'],color='#246cae',lw=2.5,label='Cold water <-')
        ax.axvspan(4,20,color='#dfe7f2',alpha=.45);ax.set(xlim=(0,24),ylim=(5,54),xlabel='Same physical position x [mm]')
        ax.grid(alpha=.17);ax.legend(loc='upper right',fontsize=9)
        rate=r['streams']['hot']['prescribed_port_net_kg_s']*3600
        ax.set_title(f'{rate:.2f} kg/h each | Q = {r["heat_transfer_W"]:.3f} W',fontweight='bold',pad=12)
        hot=r['streams']['hot']['outlet_K']-273.15;cold=r['streams']['cold']['outlet_K']-273.15
        ax.scatter([24],[hot],s=42,color='#b8352c',zorder=5);ax.scatter([0],[cold],s=42,color='#246cae',zorder=5)
        ax.text(.5,-.17,f'Cold OUT (left): {cold:.2f} C    |    Hot OUT (right): {hot:.2f} C\n'+('Outlet temperature cross' if cold>hot else 'No outlet temperature cross'),transform=ax.transAxes,ha='center',va='top',fontsize=10,linespacing=1.8)
    axes[0].set_ylabel('Bulk temperature [deg C]')
    fig.suptitle('More heat transferred, but less temperature change per stream.',fontsize=17,fontweight='bold',y=.95)
    fig.text(.5,.855,'Same geometry, grid and inlet temperatures. Both flow fields and CHT independently converged.',ha='center',fontsize=11)
    fig.text(.5,.025,'Shading: Gyroid core | Signed advective-enthalpy bulk temperatures | Laminar constant-property model; grid sensitivity assessed separately.',ha='center',fontsize=9,color='#526174')
    dest=ROOT/'reports/gyroid_flow_comparison_001.png';fig.savefig(dest,dpi=160);plt.close(fig)


if __name__=='__main__':main()
