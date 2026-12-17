"""Plot the native 3D finite-fin flow and its computed shared-geometry CHT."""
from pathlib import Path
import argparse,json,os
os.environ.update(OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1')
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import colors,cm
from matplotlib.ticker import FormatStrFormatter
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from plot_longitudinal_fin import polygons,flux_polygons


def axes3d(ax,edges):
    ax.set(xlabel='x [mm]',xlim=(edges[0][0],edges[0][-1]),ylim=(edges[2][0],edges[2][-1]),zlim=(edges[1][0],8))
    ax.set_xticks(np.linspace(edges[0][0],edges[0][-1],5));ax.set_yticks(np.linspace(edges[2][0],edges[2][-1],3));ax.set_zticks([0,3,6])
    ax.view_init(elev=25,azim=-65);ax.set_box_aspect((3.5,1.3,1.2));ax.tick_params(labelsize=8,pad=0)
    ax.text2D(.02,.86,'Height y [mm]',transform=ax.transAxes,fontsize=8,color='#4b5966')
    ax.text2D(.78,.10,'z [mm]',transform=ax.transAxes,fontsize=9,color='#4b5966')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True);a=p.parse_args()
    r=json.loads((a.run/'result.json').read_text(encoding='utf-8'));f=np.load(a.run/'fields.npz')
    edges=[f['edges_'+k]*1000 for k in 'xyz'];centres=[.5*(e[1:]+e[:-1]) for e in edges]
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig=plt.figure(figsize=(13,9.5));gs=fig.add_gridspec(2,2,left=.055,right=.94,bottom=.19,top=.89,wspace=.28,hspace=.32)
    polys,ts=polygons(f);norm=colors.Normalize(ts.min(),ts.max())
    ax=fig.add_subplot(gs[0,0],projection='3d');ax.add_collection3d(Poly3DCollection([np.asarray(v)[:,[0,2,1]] for v in polys],facecolors=cm.viridis(norm(ts)),edgecolors='none'))
    axes3d(ax,edges);ax.set_title('Finite fin + conducting base',pad=5)
    fig.colorbar(cm.ScalarMappable(norm=norm,cmap='viridis'),ax=ax,shrink=.8,pad=.08,label='Solid cell temperature [K]',format=FormatStrFormatter('%.2f'))
    ax.text2D(.05,.02,'300 K inlet → x; base heated to 330 K',transform=ax.transAxes,fontsize=9)
    mid=f['temperature_K'].shape[2]//2;mask=f['fluid_mask'][:,:,mid]
    speed=np.sqrt(f['u_m_s']**2+f['v_m_s']**2+f['w_m_s']**2)
    ax=fig.add_subplot(gs[0,1]);ax.set_facecolor('#cbd3da')
    im=ax.pcolormesh(edges[0],edges[1],np.ma.masked_where(~mask,speed[:,:,mid]).T,cmap='cividis',vmin=0,shading='flat')
    xx,yy=np.meshgrid(centres[0],centres[1],indexing='ij');uu=np.ma.masked_where(~mask,f['u_m_s'][:,:,mid]);vv=np.ma.masked_where(~mask,f['v_m_s'][:,:,mid])
    # Physical x/y directions, with an explicit velocity key in the same SI scale.
    arrow_scale=float(speed.max())/5.
    arrows=ax.quiver(xx[::2,::2],yy[::2,::2],uu[::2,::2],vv[::2,::2],color='#fafafa',angles='xy',scale_units='xy',scale=arrow_scale,width=.003)
    key_speed=float(f['u_m_s'].max())/2
    ax.quiverkey(arrows,.70,.065,key_speed,f'{key_speed:.3f} m/s',labelpos='E',color='#263544',coordinates='axes')
    ax.set(xlabel='x [mm]',ylabel='y [mm]',title='Solved 3D flow: centre-span section')
    fig.colorbar(im,ax=ax,pad=.03,label='Velocity magnitude [m/s]')
    ax=fig.add_subplot(gs[1,0]);ax.set_facecolor('#cbd3da')
    im=ax.pcolormesh(edges[2],edges[1],np.ma.masked_where(~f['fluid_mask'][-1],f['temperature_K'][-1]),cmap='inferno',vmin=300,vmax=330,shading='flat')
    ax.set(xlabel='z [mm]',ylabel='y [mm]',title='Outlet fluid temperature');ax.set_aspect('equal')
    fig.colorbar(im,ax=ax,pad=.03,label='Fluid temperature [K]')
    ax=fig.add_subplot(gs[1,1],projection='3d');q=f['interface_heat_solid_to_fluid_W_m2'];normq=colors.Normalize(min(0,q.min()),q.max())
    ax.add_collection3d(Poly3DCollection([np.asarray(v)[:,[0,2,1]] for v in flux_polygons(f)],facecolors=cm.magma(normq(q)),edgecolors='none'))
    axes3d(ax,edges);ax.set_title('Computed solid-to-fluid heat flux',pad=5)
    fig.colorbar(cm.ScalarMappable(norm=normq,cmap='magma'),ax=ax,shrink=.8,pad=.08,label='Solid → fluid heat flux [W/m²]')
    fig.suptitle('Original LICA + SST | finite-fin conjugate heat transfer',fontsize=17,weight='bold',y=.97)
    fig.text(.5,.125,f"Heat to fluid: {r['thermal']['heat_solid_to_fluid_W']:.3f} W  |  Outlet bulk temperature: {r['outlet_bulk_temperature_K']:.3f} K",ha='center',weight='bold',fontsize=11)
    cfg=json.loads((Path(r['flow']['run'])/'input.json').read_text(encoding='utf-8'))
    fig.text(.5,.085,f"Inlet {cfg['inlet']['velocity_m_s']:.2f} m/s. Velocity, pressure and SST transport solved in 3D; converged flow fixed for CHT.",ha='center',fontsize=10)
    fig.text(.5,.045,'Stationary whole-cell walls; constant properties. No temperature-to-density feedback.\nCoarse implementation example; no sharp-interface IBM or grid-independent performance claim.',ha='center',fontsize=9,color='#4b5966',linespacing=1.5)
    fig.savefig(a.run/'native_fin_cht.png',dpi=170);plt.close(fig)


if __name__=='__main__':main()
