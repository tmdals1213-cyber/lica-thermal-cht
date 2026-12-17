"""Plot actual CHT fields, with separate labeled fluid and solid color scales."""
from pathlib import Path
import argparse,json,os
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='2')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True);a=p.parse_args()
    r=json.loads((a.run/'result.json').read_text(encoding='utf-8'));f=np.load(a.run/'fields.npz')
    x,y,z=[f['edges_'+k]*1000 for k in 'xyz'];t=f['temperature_K'];mask=f['fluid_mask'];mid=t.shape[2]//2
    ns=int(np.flatnonzero(mask[0,:,mid])[0]);xc=.5*(x[1:]+x[:-1]);q=f['interface_flux_W_m2'][:,mid]
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig=plt.figure(figsize=(11,8),layout='constrained');gs=fig.add_gridspec(3,2,height_ratios=[2.1,1,1.25],width_ratios=[1.7,1])
    ax=fig.add_subplot(gs[0,:]);c=ax.pcolormesh(x,y[ns:],t[:,ns:,mid].T,shading='flat',cmap='inferno',vmin=300,vmax=330)
    fig.colorbar(c,ax=ax,label='Fluid temperature [K]',pad=.02)
    ax.set(xlabel='x [mm]',ylabel='y [mm]',title='Computed SST velocity transports heat through the fluid')
    ax.annotate('330 K inlet',xy=(2,17),xytext=(25,17),arrowprops={'arrowstyle':'<-','color':'#24323d'},color='#24323d')
    ax.text(105,17,'Flow direction →',color='#24323d',weight='bold')
    ax.axhline(y[ns],color='cyan',lw=2);ax.text(80,1.4,'Fluid–solid interface',color='#24323d',ha='center',bbox=dict(facecolor='white',alpha=.85,edgecolor='none',pad=2))
    ax=fig.add_subplot(gs[1,:]);c=ax.pcolormesh(x,y[:ns+1],t[:,:ns,mid].T,shading='flat',cmap='viridis')
    fig.colorbar(c,ax=ax,label='Solid temperature [K]',pad=.02)
    ax.set(xlabel='x [mm]',ylabel='y [mm]',title='Solid wall (separate temperature scale); outer face held at 300 K')
    ax.axhline(y[ns],color='cyan',lw=2)
    ax=fig.add_subplot(gs[2,0]);ax.plot(xc,q,color='#267a8d',lw=2,label='Fluid → solid');ax.set(xlabel='x [mm]',ylabel='Interface heat flux [W/m²]');ax.grid(alpha=.2);ax.legend()
    ax=fig.add_subplot(gs[2,1]);ax.axis('off')
    ax.text(0,1,f"Heat into solid: {r['interface']['fluid_to_solid_W']:.3f} W\nHeat leaving outer wall: {-r['outer_boundary_heat_into_domain_W']:.3f} W\nSteady heat balance: {r['steady_energy_balance_relative']*100:.4f}%\nFluid cells / solid cells: 2048 / 256\n\nCalculated flow held fixed; constant properties.\n3D grid, spanwise-uniform example.\nNo arbitrary-geometry IBM claim.",va='top',linespacing=1.6)
    fig.suptitle('SST → conjugate heat transfer | hot channel over a conducting wall',fontsize=15,weight='bold')
    fig.savefig(a.run/'cht_overview.png',dpi=170);plt.close(fig)


if __name__=='__main__':main()
