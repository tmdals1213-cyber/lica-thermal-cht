"""Labeled native-fan flow and downstream CHT figures from saved numerical data."""
from pathlib import Path
import argparse,json,os,sys
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import colors,cm
from matplotlib.ticker import FormatStrFormatter
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from plot_longitudinal_fin import polygons
from lica_thermal.fan_system import joined_history,read_average,load


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--flow-run',type=Path,required=True);p.add_argument('--thermal-run',type=Path,required=True)
    p.add_argument('--allow-preview',action='store_true');a=p.parse_args()
    r=load(a.thermal_run/'result.json');preview=not r['passed']
    if preview and not a.allow_preview:raise ValueError('Unaccepted thermal result: explicit preview flag required')
    spec,flow_edges,faces,pressure,nut,window=read_average(a.flow_run)
    if any(abs(window[k]-r['mean_window'][k])>1e-12 for k in window):raise ValueError('Flow/thermal averaging windows differ')
    thermal_spec=load(a.thermal_run/'thermal_model.json')
    if thermal_spec['name']!=spec['name']+' fixed thermal region':raise ValueError('Flow/thermal input names differ')
    f=dict(np.load(a.thermal_run/'fields.npz'));edges=[f['edges_'+v]*1000 for v in 'xyz'];centres=[.5*(e[:-1]+e[1:]) for e in edges]
    names=[thermal_spec['background']['name']]+[b['name'] for b in thermal_spec['bodies']]
    show=np.isin(f['body_ids'],[i for i,name in enumerate(names) if name not in ('fluid','casing')])
    surface=dict(f,body_ids=show.astype(int));polys,temperatures=polygons(surface)
    history=joined_history(a.flow_run);tin=spec['fluid']['inlet_temperature_K']
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig=plt.figure(figsize=(14,9));gs=fig.add_gridspec(2,2,left=.06,right=.94,bottom=.24,top=.87,hspace=.55,wspace=.27)
    ax=fig.add_subplot(gs[0,0],projection='3d');norm=colors.Normalize(float(temperatures.min()),float(temperatures.max()))
    ax.add_collection3d(Poly3DCollection([np.asarray(v)[:,[0,2,1]] for v in polys],facecolors=cm.viridis(norm(temperatures)),edgecolors='none'))
    ax.set(xlim=(edges[0][0],edges[0][-1]),ylim=(-7,7),zlim=(-10,0),xlabel='x [mm]',ylabel='z [mm]',title='Calculated solid temperature')
    ax.set_box_aspect((3.5,1,1));ax.view_init(elev=25,azim=-65)
    ax.text2D(.02,.87,'Height y [mm]',transform=ax.transAxes,fontsize=8)
    ax.tick_params(labelsize=8,pad=0);ax.set_yticks([-5,0,5]);ax.set_zticks([-10,-5,0])
    cax=fig.add_axes([.105,.573,.30,.015])
    fig.colorbar(cm.ScalarMappable(norm=norm,cmap='viridis'),cax=cax,orientation='horizontal',label='Solid cell temperature [K]',format=FormatStrFormatter('%.3f'),ticks=np.linspace(norm.vmin,norm.vmax,3))
    mid=int(np.argmin(abs(centres[2])));fluid=f['fluid_mask'][:,:,mid]
    ax=fig.add_subplot(gs[0,1]);ax.set_facecolor('#b9c1c7')
    data=np.ma.array(f['temperature_K'][:,:,mid].T,mask=~fluid.T)
    im=ax.pcolormesh(edges[0],edges[1],data,cmap='inferno',vmin=tin,vmax=float(f['temperature_K'].max()),shading='flat')
    xx,yy=np.meshgrid(centres[0],centres[1],indexing='ij')
    u=np.where(fluid,f['u_m_s'][:,:,mid],np.nan);v=np.where(fluid,f['v_m_s'][:,:,mid],np.nan)
    key=max(1e-9,float(f'{np.nanmax(np.hypot(u,v))/2:.1g}'))
    arrows=ax.quiver(xx[::2,::2],yy[::2,::2],u[::2,::2],v[::2,::2],color='white',angles='xy',scale_units='xy',scale=key/2,width=.003)
    ax.quiverkey(arrows,.72,.93,key,f'{key:g} m/s',labelpos='E',color='black')
    ax.set(xlabel='x [mm]',ylabel='y [mm]',title=f'Fluid temperature | z = {centres[2][mid]:.3g} mm')
    fig.colorbar(im,ax=ax,pad=.03,label='Fluid temperature [K]')
    ax=fig.add_subplot(gs[1,0]);ax.plot(history['time_s'],history['Q_inlet_m3_s']*1e6,label='Inlet',lw=1)
    ax.plot(history['time_s'],history['Q_outlet_m3_s']*1e6,label='Outlet',lw=1)
    ax.axvspan(window['sample_start_s'],window['sample_end_s'],color='#69bfae',alpha=.2,label='CHT flow averaging window')
    ax.set(xlabel='Physical time [s]',ylabel='Calculated volume flow [mL/s]',title='Actual rotation; no prescribed inlet flow')
    ax.legend(fontsize=8);ax.grid(alpha=.2)
    ax=fig.add_subplot(gs[1,1]);radius=spec['geometry']['casing_radius_mm']/1000
    fy=.5*(flow_edges[1][:-1]+flow_edges[1][1:]);fz=.5*(flow_edges[2][:-1]+flow_edges[2][1:]);y,z=np.meshgrid(fy,fz,indexing='ij')
    area=np.diff(flow_edges[1])[:,None]*np.diff(flow_edges[2])[None,:];duct=np.hypot(y,z)<radius
    # Only fixed clear sections outside both the fan and heatsink bodies. No
    # averaging through fictitious solid pressures or the swept moving blades.
    xc=.5*(flow_edges[0][:-1]+flow_edges[0][1:]);clear=np.ones(len(xc),dtype=bool)
    clear&=(xc<-.069)|(xc>-.057)
    for body in spec['geometry']['heatsink_boxes_mm']:
        clear&=(xc<body['lower_mm'][0]/1000)|(xc>body['upper_mm'][0]/1000)
    profile=np.sum(pressure*area*duct,axis=(1,2))/np.sum(area*duct)
    ax.plot(xc[clear]*1000,profile[clear],'o',ms=3,label='Clear-section area mean')
    for n,(name,point) in enumerate(r['native_static_pressure']['stations'].items()):
        ax.scatter(point['x_m']*1000,point['pressure_Pa'],s=35,marker='s',facecolors='none',edgecolors='black',label='Pressure diagnostic stations' if n==0 else None)
    ax.set(xlabel='x [mm]',ylabel='Mean static pressure [Pa]',title='Native pressure: clear diagnostic sections')
    ax.grid(alpha=.2);ax.legend(fontsize=8)
    title='UNSETTLED PREVIEW — NOT AN ACCEPTED COOLING RESULT' if preview else 'Actual rotating fan + heatsink | computed flow and CHT'
    fig.suptitle(title,fontsize=16,weight='bold',color='#9c3a32' if preview else '#1c2933',y=.97)
    fig.text(.5,.14,f"Target {abs(spec['rotor']['rpm']):g} rpm | Base power {spec['thermal']['base_power_W']*1000:g} mW | Maximum base {r['peak_base_temperature_K']:.2f} K | Outlet {r['outlet_bulk_temperature_K']:.2f} K",ha='center',fontsize=11,weight='bold')
    fig.text(.5,.095,f"Thermal face mapping: {r['thermal_mapping_relative_RMS_face_change']*100:.2f}% RMS correction | Relative heat-balance defect: {r['thermal']['relative_energy_imbalance']:.2e}",ha='center',fontsize=9)
    fig.text(.5,.045,'Laminar moving IBM; fixed downstream mean-flow CHT, constant properties and whole-cell thermal walls.\nGray = solid; casing hidden in 3D. No moving-wall SST, temperature-to-flow feedback or grid-independent device-performance claim.',ha='center',fontsize=9,color='#485862')
    fig.savefig(a.thermal_run/'fan_cht.png',dpi=160);plt.close(fig)


if __name__=='__main__':main()
