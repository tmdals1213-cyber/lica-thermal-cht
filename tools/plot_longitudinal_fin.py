"""Scientific fin/body surface and section plots from saved computed fields."""
from pathlib import Path
import argparse,json,os
os.environ.update(OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1')
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import colors,cm
from mpl_toolkits.mplot3d.art3d import Poly3DCollection


def polygons(f):
    labels=f['body_ids'];edges=[f['edges_'+a]*1000 for a in 'xyz'];shape=labels.shape;polys=[];values=[]
    # Only external solid faces; base-fin contact is internal to the assembly.
    for index in np.argwhere(labels>0):
        i=tuple(index)
        for axis in range(3):
            other=[a for a in range(3) if a!=axis]
            for side in (0,1):
                neighbour=index.copy();neighbour[axis]+=2*side-1
                outside=neighbour[axis]<0 or neighbour[axis]>=shape[axis]
                if not outside and labels[tuple(neighbour)]>0:continue
                pts=[]
                for a,b in ((0,0),(1,0),(1,1),(0,1)):
                    vertex=np.zeros(3);vertex[axis]=edges[axis][index[axis]+side]
                    vertex[other[0]]=edges[other[0]][index[other[0]]+a]
                    vertex[other[1]]=edges[other[1]][index[other[1]]+b];pts.append(vertex)
                polys.append(pts);values.append(f['temperature_K'][i])
    return polys,np.asarray(values)


def flux_polygons(f):
    edges=[f['edges_'+a]*1000 for a in 'xyz'];result=[]
    for position,axis in zip(f['interface_positions_m']*1000,f['interface_axis']):
        other=[a for a in range(3) if a!=axis];pts=[]
        indices={a:np.searchsorted(edges[a],position[a],side='right')-1 for a in other}
        for a,b in ((0,0),(1,0),(1,1),(0,1)):
            v=position.copy();v[other[0]]=edges[other[0]][indices[other[0]]+a];v[other[1]]=edges[other[1]][indices[other[1]]+b];pts.append(v)
        result.append(pts)
    return result


def setup3d(ax,edges):
    ax.set(xlabel='x [mm]',ylabel='z [mm]',zlabel='',xlim=(edges[0][0],edges[0][-1]),
        ylim=(edges[2][0],edges[2][-1]),zlim=(edges[1][0],12))
    ax.view_init(elev=24,azim=-65);ax.set_box_aspect((3.5,1.3,1.4));ax.tick_params(labelsize=8,pad=0)
    ax.set_xticks([0,40,80,120,160]);ax.set_yticks([0,10,20]);ax.set_zticks([0,5,10])
    ax.text2D(.02,.85,'Height y [mm]',transform=ax.transAxes,fontsize=8,color='#4b5966')
    ax.xaxis.labelpad=1;ax.yaxis.labelpad=0;ax.zaxis.labelpad=0


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True);a=p.parse_args()
    r=json.loads((a.run/'result.json').read_text(encoding='utf-8'));f=np.load(a.run/'fin/fields.npz')
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig=plt.figure(figsize=(13,9.5));gs=fig.add_gridspec(2,2,left=.055,right=.94,bottom=.19,top=.89,wspace=.28,hspace=.32)
    edges=[f['edges_'+k]*1000 for k in 'xyz'];polys,ts=polygons(f);norm=colors.Normalize(ts.min(),ts.max())
    ax=fig.add_subplot(gs[0,0],projection='3d');collection=Poly3DCollection([np.asarray(p)[:,[0,2,1]] for p in polys],facecolors=cm.viridis(norm(ts)),edgecolors='none')
    ax.add_collection3d(collection);setup3d(ax,edges);ax.set_title('Conducting base + longitudinal fin',pad=5)
    fig.colorbar(cm.ScalarMappable(norm=norm,cmap='viridis'),ax=ax,shrink=.8,pad=.08,label='Solid cell temperature [K]')
    ax.text2D(.05,.02,'Flow → along x; hot base at 330 K',transform=ax.transAxes,fontsize=9)
    ax=fig.add_subplot(gs[0,1]);fluid=f['fluid_mask'][0]
    ax.set_facecolor('#cbd3da');im=ax.pcolormesh(edges[2],edges[1],np.ma.masked_where(~fluid,f['u_m_s']),cmap='cividis',vmin=0,shading='flat')
    ax.set(xlabel='z [mm]',ylabel='y [mm]',title='Calculated SST axial velocity U(y,z)',ylim=(edges[1][0],edges[1][-1]));ax.set_aspect('equal')
    fig.colorbar(im,ax=ax,pad=.03,label='Axial velocity [m/s]');ax.text(10,5,'Solid\nfin',ha='center',va='center',fontsize=8,color='#24323d')
    ax=fig.add_subplot(gs[1,0]);ax.set_facecolor('#cbd3da')
    im=ax.pcolormesh(edges[2],edges[1],np.ma.masked_where(~fluid,f['temperature_K'][-1]),cmap='inferno',vmin=300,vmax=330,shading='flat')
    ax.set(xlabel='z [mm]',ylabel='y [mm]',title='Fluid temperature near x = 160 mm');ax.set_aspect('equal')
    fig.colorbar(im,ax=ax,pad=.03,label='Fluid temperature [K]')
    ax=fig.add_subplot(gs[1,1],projection='3d');q=f['interface_heat_solid_to_fluid_W_m2'];normq=colors.Normalize(0,q.max())
    surface=Poly3DCollection([np.asarray(p)[:,[0,2,1]] for p in flux_polygons(f)],facecolors=cm.magma(normq(q)),edgecolors='none')
    ax.add_collection3d(surface);setup3d(ax,edges);ax.set_title('Computed heat leaving the solid',pad=5)
    fig.colorbar(cm.ScalarMappable(norm=normq,cmap='magma'),ax=ax,shrink=.8,pad=.08,label='Solid → fluid heat flux [W/m²]')
    b=r.get('baseline');fin=r['fin'];text=f"Fin heat: {fin['thermal']['heat_solid_to_fluid_W']:.2f} W  |  Air outlet: {fin['outlet_bulk_temperature_K']:.2f} K"
    if b:text+=f"  |  No-fin heat: {b['thermal']['heat_solid_to_fluid_W']:.2f} W  |  Flow ratio: {r['volume_flow_ratio_fin_to_no_fin']:.3f}"
    fig.text(.5,.125,text,ha='center',weight='bold',fontsize=11)
    fig.text(.5,.085,'Comparison at the same 6.4 Pa pressure drop and 300 K inlet. Separate, labeled color scales.',ha='center',fontsize=10)
    fig.text(.5,.045,'Fully developed cross-section flow + 3D steady temperature. Aligned cells; no finite-fin entrance or separation.\nImplementation example; no grid-independent or device-performance claim.',ha='center',fontsize=9,color='#4b5966',linespacing=1.5)
    fig.suptitle('Long plate fin | calculated flow, solid conduction and fluid heating',fontsize=17,weight='bold',y=.97)
    fig.savefig(a.run/'fin_cht_overview.png',dpi=170);plt.close(fig)


if __name__=='__main__':main()
