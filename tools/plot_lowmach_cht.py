"""Plot computed steady low-Mach CHT fields with explicit dimensional legends."""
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
    ax.set(xlabel='x [mm]',xlim=(edges[0][0],edges[0][-1]),ylim=(edges[2][0],edges[2][-1]),zlim=(edges[1][0],edges[1][-1]))
    ax.set_xticks(np.linspace(edges[0][0],edges[0][-1],5));ax.set_yticks(np.linspace(edges[2][0],edges[2][-1],3))
    ax.set_zticks(np.linspace(edges[1][0],edges[1][-1],4))
    ax.view_init(elev=25,azim=-65);ax.set_box_aspect((3.2,1.3,1.2));ax.tick_params(labelsize=8,pad=0)
    ax.text2D(.01,.86,'Height y [mm]',transform=ax.transAxes,fontsize=8)
    ax.text2D(.85,.08,'z [mm]',transform=ax.transAxes,fontsize=8)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True);a=p.parse_args()
    r=json.loads((a.run/'result.json').read_text(encoding='utf-8'));h=json.loads((a.run/'history.json').read_text(encoding='utf-8'))
    spec=json.loads((a.run/'input.json').read_text(encoding='utf-8'));f=np.load(a.run/'fields.npz');metrics=r['metrics']
    edges=[f['edges_'+v]*1000 for v in 'xyz'];centres=[.5*(e[:-1]+e[1:]) for e in edges]
    mid=f['temperature_K'].shape[2]//2;mask=f['fluid_mask'][:,:,mid]
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig=plt.figure(figsize=(17,10));gs=fig.add_gridspec(2,3,left=.04,right=.96,bottom=.20,top=.88,wspace=.35,hspace=.37)
    ax=fig.add_subplot(gs[0,0],projection='3d');polys,ts=polygons(f);norm=colors.Normalize(ts.min(),ts.max())
    ax.add_collection3d(Poly3DCollection([np.asarray(v)[:,[0,2,1]] for v in polys],facecolors=cm.viridis(norm(ts)),edgecolors='none'))
    axes3d(ax,edges);ax.set_title('Solid geometry + temperature',pad=5)
    fig.colorbar(cm.ScalarMappable(norm=norm,cmap='viridis'),ax=ax,shrink=.8,pad=.10,label='Solid temperature [K]',format=FormatStrFormatter('%.2f'))
    ax=fig.add_subplot(gs[0,1]);ax.set_facecolor('#cbd3da')
    thermal_bounds=[spec['thermodynamics']['inlet_temperature_K']]
    thermal_bounds.extend(b['temperature_K'] for b in spec['thermal_model']['boundaries'].values() if 'temperature_K' in b)
    tlo=min(min(thermal_bounds),float(f['temperature_K'].min()));thi=max(max(thermal_bounds),float(f['temperature_K'].max()))
    im=ax.pcolormesh(edges[0],edges[1],np.ma.masked_where(~mask,f['temperature_K'][:,:,mid]).T,vmin=tlo,vmax=thi,cmap='inferno',shading='flat')
    xx,yy=np.meshgrid(centres[0],centres[1],indexing='ij');u=np.ma.masked_where(~mask,f['u_m_s'][:,:,mid]);v=np.ma.masked_where(~mask,f['v_m_s'][:,:,mid])
    key=float(f['u_m_s'].max())/2;arrows=ax.quiver(xx[::2,::2],yy[::2,::2],u[::2,::2],v[::2,::2],angles='xy',scale_units='xy',scale=key/2.5,color='white',width=.003)
    ax.quiverkey(arrows,.63,.06,key,f'{key:.3f} m/s',coordinates='axes',labelpos='E',color='#263544')
    ax.set(xlabel='x [mm]',ylabel='y [mm]',title=f'Fluid temperature + velocity | z = {centres[2][mid]:.2f} mm')
    fig.colorbar(im,ax=ax,pad=.03,label='Fluid temperature [K]')
    ax=fig.add_subplot(gs[0,2]);ax.set_facecolor('#cbd3da')
    im=ax.pcolormesh(edges[0],edges[1],np.ma.masked_where(~mask,f['density_kg_m3'][:,:,mid]).T,cmap='cividis',shading='flat')
    ax.set(xlabel='x [mm]',ylabel='y [mm]',title='Density fed back to native flow')
    fig.colorbar(im,ax=ax,pad=.03,label='Fluid density [kg/m³]')
    ax=fig.add_subplot(gs[1,0],projection='3d');q=f['interface_heat_solid_to_fluid_W_m2'];normq=colors.Normalize(min(0,q.min()),q.max())
    ax.add_collection3d(Poly3DCollection([np.asarray(v)[:,[0,2,1]] for v in flux_polygons(f)],facecolors=cm.magma(normq(q)),edgecolors='none'))
    axes3d(ax,edges);ax.set_title('Calculated interface heat transfer',pad=5)
    fig.colorbar(cm.ScalarMappable(norm=normq,cmap='magma'),ax=ax,shrink=.8,pad=.10,label='Solid → fluid heat flux [W/m²]')
    ax=fig.add_subplot(gs[1,1]);it=[x['outer_iteration'] for x in h]
    ax.semilogy(it,[x['density_relative_EOS_defect']/spec['coupling']['density_relative_tolerance'] for x in h],'-o',ms=3,label='Density / EOS tolerance')
    ax.semilogy(it,[x['temperature_change_K']/spec['coupling']['temperature_tolerance_K'] for x in h],'-s',ms=3,label='Temperature / tolerance')
    ax.axhline(1,color='#777',ls='--',lw=1);ax.set(xlabel='Outer iteration (not physical time)',ylabel='Normalized convergence measure',title='Coupled steady convergence')
    ax.legend(fontsize=8);ax.grid(alpha=.2)
    ax=fig.add_subplot(gs[1,2]);ratio=[metrics['outlet_mass_kg_s']/metrics['inlet_mass_kg_s'],metrics['outlet_volume_m3_s']/metrics['inlet_volume_m3_s']]
    ax.bar(['Mass flow','Volume flow'],ratio,color=['#239b83','#ed9852'],width=.55)
    ax.axhline(1,color='#777',ls='--',lw=1);ax.set(ylim=(0,1.2),ylabel='Outlet / inlet',title='Expansion with conserved mass')
    for i,v in enumerate(ratio):ax.text(i,v+.025,f'{v:.4f}',ha='center',weight='bold')
    fig.suptitle('LICA | temperature–density–flow–CHT coupling',fontsize=19,weight='bold',y=.96)
    fig.text(.5,.135,f"Heat to fluid: {metrics['heat_solid_to_fluid_W']:.4f} W   |   Outlet: {metrics['outlet_bulk_temperature_K']:.3f} K   |   Mass flow: {metrics['inlet_mass_kg_s']*1e6:.3f} mg/s",ha='center',fontsize=12,weight='bold')
    fig.text(.5,.09,f"{spec['name']}\nInlet: {spec['thermodynamics']['inlet_temperature_K']:g} K at {spec['inlet']['velocity_m_s']:g} m/s; fixed thermodynamic pressure {spec['thermodynamics']['thermodynamic_pressure_Pa']:g} Pa.",ha='center',fontsize=9)
    fig.text(.5,.045,'Steady low-Mach outer iteration, original native 3D momentum and SST; constant dynamic viscosity, no gravity.\nWhole-cell coarse mesh; no physical heating transient, cut-cell IBM or grid-independent performance claim.',ha='center',fontsize=9,linespacing=1.5,color='#4b5966')
    fig.savefig(a.run/'lowmach_cht.png',dpi=160);plt.close(fig)


if __name__=='__main__':main()
