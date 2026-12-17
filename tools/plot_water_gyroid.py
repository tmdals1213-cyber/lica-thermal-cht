"""Labeled water-passage geometry and computed exchanger results."""
from pathlib import Path
import argparse,json,os,sys
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='8')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import psutil
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap,BoundaryNorm
from matplotlib.patches import Patch
from mpl_toolkits.mplot3d.art3d import Poly3DCollection


def mesh_from_mask(mask,edges):
    local=json.loads((ROOT/'private/local_environment.json').read_text());sys.path.insert(0,local['vtk_module_dir'])
    import vtk
    from vtk.util.numpy_support import numpy_to_vtk,vtk_to_numpy
    vtk.vtkSMPTools.Initialize(8)
    h=np.array([e[1]-e[0] for e in edges]);lo=np.array([e[0] for e in edges])-h/2
    data=np.pad(mask.astype(float),1)
    image=vtk.vtkImageData();image.SetDimensions(*data.shape);image.SetOrigin(*lo);image.SetSpacing(*h)
    image.GetPointData().SetScalars(numpy_to_vtk(data.ravel(order='F'),deep=True))
    contour=vtk.vtkFlyingEdges3D();contour.SetInputData(image);contour.SetValue(0,.5);contour.Update()
    mesh=contour.GetOutput();points=vtk_to_numpy(mesh.GetPoints().GetData())*1000
    triangles=vtk_to_numpy(mesh.GetPolys().GetConnectivityArray()).reshape(-1,3)
    return points[triangles][:,:,[0,2,1]]


def geometry(prepared,out):
    with np.load(prepared/'regions.npz') as f:region=f['region'];edges=[f['edges_'+a] for a in 'xyz']
    audit=json.loads((prepared/'geometry_audit.json').read_text());study=json.loads((prepared/'study.json').read_text())
    fig=plt.figure(figsize=(16,6.5));gs=fig.add_gridspec(1,3,left=.03,right=.97,top=.81,bottom=.23,wspace=.22)
    for index,(phase,name,color) in enumerate([(1,'Hot water: x = 0 to 24 mm','#d3483e'),(2,'Cold water: x = 24 to 0 mm','#2a78bd')]):
        ax=fig.add_subplot(gs[0,index],projection='3d')
        ax.add_collection3d(Poly3DCollection(mesh_from_mask(region==phase,edges),facecolors=color,linewidths=0,shade=True))
        ax.set(xlim=(0,24),ylim=(0,edges[2][-1]*1000),zlim=(0,edges[1][-1]*1000),xlabel='x [mm]',ylabel='z [mm]')
        ax.text2D(.0,.91,'Height y [mm]',transform=ax.transAxes,fontsize=9)
        ax.set_box_aspect((2.5,1,1));ax.view_init(elev=24,azim=-64);ax.set_title(name,fontsize=12)
    ax=fig.add_subplot(gs[0,2]);mid=region.shape[0]//2
    cmap=ListedColormap(['#9da6b0','#d3483e','#2a78bd']);norm=BoundaryNorm([-.5,.5,1.5,2.5],3)
    ax.pcolormesh(edges[2]*1000,edges[1]*1000,region[mid],cmap=cmap,norm=norm,shading='flat')
    ax.set(xlabel='z [mm]',ylabel='y [mm]',title='Section: two separated passages',aspect='equal')
    fig.legend(handles=[Patch(color='#d3483e',label='Hot water'),Patch(color='#2a78bd',label='Cold water'),Patch(color='#9da6b0',label='Conducting wall + enclosure')],loc='lower center',bbox_to_anchor=(.5,.14),ncol=3,frameon=False)
    fig.suptitle('Water-water Gyroid exchanger | counterflow setup',fontsize=20,fontweight='bold',y=.96)
    fig.text(.5,.88,'Fluid volumes are shown separately for clarity. They occupy different spaces inside the SAME conducting core.',ha='center',fontsize=11)
    fig.text(.5,.105,f"Inlets: {study['hot_inlet_K']-273.15:.1f} / {study['cold_inlet_K']-273.15:.1f} deg C  |  Each stream: {study['mass_flow_each_kg_s']*3600:.1f} kg/h  |  Insulated enclosure",ha='center')
    fig.text(.5,.065,f"Displayed grid: {audit['spacing_m']*1000:.3f} mm, {audit['cells']:,} cells. Outer wall and Gyroid sheet prevent mixing and bypass.",ha='center')
    fig.text(.5,.025,'Geometry preview, not temperature contours. Constant water properties at 30 deg C; whole-cell interfaces; straight port extensions.',ha='center',fontsize=9,color='#45505d')
    out.parent.mkdir(parents=True,exist_ok=True);fig.savefig(out,dpi=150);plt.close(fig)


def result(run,out):
    r=json.loads((run/'result.json').read_text())
    if not r['passed']:raise ValueError('Only converged results can be plotted as final results')
    with np.load(run/'fields.npz') as f:data={k:f[k].copy() for k in f.files}
    e=[data['edges_'+a]*1000 for a in 'xyz'];region=data['region'];T=data['temperature_K']-273.15
    fig,axes=plt.subplots(2,2,figsize=(13,9));fig.subplots_adjust(left=.07,right=.94,top=.87,bottom=.17,wspace=.3,hspace=.4)
    mid=region.shape[2]//2;lo=r['study']['cold_inlet_K']-273.15;hi=r['study']['hot_inlet_K']-273.15
    im=axes[0,0].pcolormesh(e[0],e[1],T[:,:,mid].T,cmap='coolwarm',vmin=lo,vmax=hi,shading='flat')
    axes[0,0].set(xlabel='x [mm]',ylabel='y [mm]',title='Water + shared-wall temperature')
    fig.colorbar(im,ax=axes[0,0],label='Temperature [deg C]')
    speed=np.sqrt(sum(data[a+'_m_s']**2 for a in 'uvw'));mask=region[:,:,mid]==0
    im=axes[0,1].pcolormesh(e[0],e[1],np.ma.masked_where(mask,data['u_m_s'][:,:,mid]).T,cmap='RdBu_r',shading='flat')
    limit=np.max(abs(data['u_m_s']));im.set_clim(-limit,limit);axes[0,1].set_facecolor('#9da6b0')
    axes[0,1].set(xlabel='x [mm]',ylabel='y [mm]',title='Opposite axial flow directions');fig.colorbar(im,ax=axes[0,1],label='Axial velocity u [m/s]')
    for name,color in [('hot','#d3483e'),('cold','#2a78bd')]:
        stream=r['streams'][name];axes[1,0].plot(['Inlet','Outlet'],[stream['inlet']['bulk_K']-273.15,stream['outlet']['bulk_K']-273.15],'-o',label=name.title(),color=color)
    axes[1,0].set(ylabel='Mass-weighted bulk temperature [deg C]',title='Temperature change in each stream');axes[1,0].legend();axes[1,0].grid(alpha=.2)
    dp=[r['streams'][n]['total_pressure_difference_Pa'] for n in ('hot','cold')]
    bars=axes[1,1].bar(['Hot side','Cold side'],dp,color=['#d3483e','#2a78bd']);axes[1,1].set(ylabel='Total pressure difference [Pa]',title='Loss including straight port extensions')
    for b,v in zip(bars,dp):axes[1,1].text(b.get_x()+b.get_width()/2,v,f'{v:.3f}',ha='center',va='bottom')
    fig.suptitle('Water-water Gyroid | computed counterflow CHT',fontsize=20,fontweight='bold',y=.96)
    fig.text(.5,.105,f"Heat transfer: {r['heat_transfer_W']:.3f} W  |  Effectiveness: {r['effectiveness']:.3f}  |  Hot/cold heat mismatch: {r['relative_heat_balance']:.2e}",ha='center',fontweight='bold')
    fig.text(.5,.055,'Original LICA native flow in both isolated passages; one global fluid/solid temperature solution.\nConstant water properties at 30 deg C. Whole-cell surfaces; mesh sensitivity and variable viscosity remain separate accuracy questions.',ha='center',fontsize=9,color='#45505d')
    out.parent.mkdir(parents=True,exist_ok=True);fig.savefig(out,dpi=150);plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prepared',type=Path);p.add_argument('--run',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    proc=psutil.Process();proc.cpu_affinity(list(range(16,24)));proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    if a.prepared:geometry(a.prepared,a.output)
    elif a.run:result(a.run,a.output)
    else:p.error('Choose prepared geometry or a completed run')
