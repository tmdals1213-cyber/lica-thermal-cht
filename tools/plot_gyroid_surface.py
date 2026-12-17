"""Plot actual represented interfaces and accepted embedded CHT fields."""
from pathlib import Path
import os,sys,argparse,json
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,psutil
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from lica_thermal.gyroid_cut import GyroidCut
from lica_thermal.gyroid_cut_cht import interface_distances


def render(run,out):
    result=json.loads((run/'result.json').read_text())
    if not result['passed']:raise ValueError('Only independently converged states may be presented as final results')
    n=round(.008/result['geometry']['spacing_m']);g=GyroidCut(n).build()
    T=np.load(run/'temperature.npz')['temperature_K'];p=g.patches;nc=np.prod(g.shape)
    centers=g.phase_centroids.reshape(3*nc,3);tt=T.ravel();i=p['solid'];j=p['phase']*nc+p['fluid']
    df,ds=interface_distances(g)
    interface=(tt[i]*df/.6144+tt[j]*ds/15)/(df/.6144+ds/15)-273.15
    lo=8.8;hi=49.5;norm=Normalize(lo,hi);cmap=plt.get_cmap('coolwarm')
    fig=plt.figure(figsize=(16,8.7));gs=fig.add_gridspec(2,3,height_ratios=[3,1.35],left=.05,right=.96,bottom=.20,top=.83,wspace=.3,hspace=.4)
    ax=fig.add_subplot(gs[0,0],projection='3d')
    selected=np.isfinite(p['triangles']).all(axis=(1,2))&(p['phase']==1)&(p['point'][:,0]>=.004)&(p['point'][:,0]<=.020)
    triangles=p['triangles'][selected]*1000
    ax.add_collection3d(Poly3DCollection(triangles[:,:,[0,2,1]],facecolors=cmap(norm(interface[selected])),linewidths=0,antialiased=False))
    ax.set(xlim=(4,20),ylim=(0,9.333),zlim=(0,9.333),xlabel='x [mm]',ylabel='z [mm]',zlabel='y [mm]')
    ax.set_box_aspect((2,1,1));ax.view_init(22,-60);ax.set_title('Computed hot-side wall temperature',fontsize=11)
    x=g.centres[0][len(g.centres[0])//2];fine=np.linspace(0,g.edges[1][-1],601);yy,zz=np.meshgrid(fine,fine,indexing='ij')
    points=np.stack([np.full_like(yy,x),yy,zz],axis=-1)
    region=np.zeros(yy.shape,dtype=int);region[g.field(points,1)>0]=1;region[g.field(points,2)>0]=2
    index=np.clip(np.floor(points/g.h).astype(int),0,np.array(g.shape)-1)
    temperature=T[region,index[...,0],index[...,1],index[...,2]]-273.15
    if not np.isfinite(temperature).all():raise ValueError('Section sampled an absent material phase')
    ax2=fig.add_subplot(gs[0,1]);im=ax2.pcolormesh(zz*1000,yy*1000,temperature,cmap=cmap,norm=norm,shading='nearest')
    for phase in (1,2):ax2.contour(zz*1000,yy*1000,g.field(points,phase),levels=[0],colors='#25394b',linewidths=.65)
    ax2.plot([],[],color='#25394b',lw=.8,label='Material interface');ax2.legend(loc='upper right',fontsize=8)
    ax2.set(xlabel='z [mm]',ylabel='y [mm]',title='Water + wall section | actual cut geometry',aspect='equal')
    ax3=fig.add_subplot(gs[0,2]);xpos=np.arange(2)
    for name,color in [('hot','#c84939'),('cold','#286eae')]:
        s=result['streams'][name];ax3.plot(xpos,[s['inlet_K']-273.15,s['outlet_K']-273.15],'-o',color=color,label=name.title(),lw=2)
    ax3.set(xticks=xpos,xticklabels=['Inlet','Outlet'],ylabel='Bulk temperature [deg C]',title='Solved heat exchange');ax3.legend();ax3.grid(alpha=.2)
    ax4=fig.add_subplot(gs[1,:2])
    for name,color in [('hot','#c84939'),('cold','#286eae')]:
        history=json.loads((run/(name+'_history.json')).read_text());records=[v for v in history if v.get('flow_fraction',1)==1]
        ax4.semilogy(np.arange(1,len(records)+1),[v['nonlinear_residual'] for v in records],'-o',ms=4,color=color,label=name.title())
    ax4.axhline(1e-7,color='#687582',ls='--',label='Acceptance threshold')
    ax4.set(xlabel='Newton iteration at requested flow',ylabel='Native residual / inlet speed',title='Steady convergence, not a transient animation')
    ax4.legend(fontsize=9);ax4.grid(alpha=.2)
    ax5=fig.add_subplot(gs[1,2]);ax5.axis('off')
    ax5.text(0,.95,f"Heat transferred   {result['heat_transfer_W']:.3f} W\nEffectiveness        {result['effectiveness']:.3f}\nHeat imbalance     {result['relative_heat_balance']:.1e}\nBackground cells   {result['geometry']['cells']:,}",va='top',fontsize=12,linespacing=1.8)
    cax=fig.add_axes([.14,.075,.46,.018]);fig.colorbar(plt.cm.ScalarMappable(norm=norm,cmap=cmap),cax=cax,orientation='horizontal',label='Temperature [deg C]')
    flow=result['streams']['hot'].get('prescribed_port_net_kg_s',result['streams']['hot']['inlet_kg_s'])*3600
    fig.suptitle('Actual-surface Gyroid | water-water conjugate heat transfer',fontsize=19,fontweight='bold',y=.96)
    fig.text(.5,.89,f'Counterflow: 49.5 / 8.8 deg C | {flow:.3f} kg/h per stream | grid {g.h*1000:.3f} mm | 8 logical CPUs',ha='center',fontsize=12)
    fig.text(.69,.065,'Native LICA momentum + surface-intercept ghost constraints\nShared cut volumes, face apertures and conservative CHT\nLaminar, constant properties; first-order interface closure.\nNo mesh-independent performance claim.',ha='left',va='center',fontsize=9,color='#425261')
    out.parent.mkdir(parents=True,exist_ok=True);fig.savefig(out,dpi=160);plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    process=psutil.Process();process.cpu_affinity(list(range(16,24)));process.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    render(a.run,a.output)
