"""Separate computed hot-water, cold-water and solid temperature fields.

No synthetic temperature interpolation or transient is introduced. Surface
colours are the adjacent phase cell values; cut planes use the SAME represented
piecewise-linear geometry. Axial curves use signed upwind enthalpy flux.
"""
from pathlib import Path
import os, sys, json, argparse
os.environ.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from lica_thermal.gyroid_cut import GyroidCut, SHELL, PERIOD, WIDTH
from lica_thermal.gyroid_cut_cht import interface_distances
from lica_thermal.gyroid_exchanger import WATER, STEEL


def clip(poly, sign, level):
    """Clip a triangle/polygon carrying its linearly interpolated field."""
    result = []
    for a, b in zip(poly, poly[1:] + poly[:1]):
        fa, fb = sign*a[3]-level, sign*b[3]-level
        if fa >= 0: result.append(a)
        if (fa > 0 and fb < 0) or (fa < 0 and fb > 0):
            result.append(a + fa/(fa-fb)*(b-a))
    return result


def section_polygons(g, T, phase):
    iz = g.shape[2]//2; triangles = []; values = []
    for ix in range(g.n//2, (2*g.core_periods+1)*g.n//2):
        for iy in range(g.n//12, 13*g.n//12):
            indices = [(ix,iy,iz),(ix+1,iy,iz),(ix+1,iy+1,iz),(ix,iy+1,iz)]
            vertices = [np.r_[np.array(q)*g.h, g.node_field[q]] for q in indices]
            for order in ((0,1,2),(0,2,3)):
                poly = [vertices[q] for q in order]
                if phase == 1: poly = clip(poly,1,WIDTH)
                elif phase == 2: poly = clip(poly,-1,WIDTH)
                else:
                    poly = clip(poly,1,-WIDTH)
                    if poly: poly = clip(poly,-1,-WIDTH)
                for k in range(1,len(poly)-1):
                    tri = np.array([poly[0][:3],poly[k][:3],poly[k+1][:3]])
                    if np.linalg.norm(np.cross(tri[1]-tri[0],tri[2]-tri[0])) < 1e-25: continue
                    value = 273.15 if T is None else T[phase,ix,iy,iz]
                    if not np.isfinite(value): raise ValueError('Section intersects an absent phase')
                    triangles.append(tri); values.append(value-273.15)
    return np.array(triangles), np.array(values)


def bulk_curve(g, T, phase, q, Tin):
    tx = T[phase]; donor = np.empty_like(q)
    donor[1:-1] = np.where(q[1:-1] >= 0, tx[:-1], tx[1:])
    donor[0] = np.where(q[0] >= 0, Tin, tx[0])
    donor[-1] = np.where(q[-1] >= 0, tx[-1], Tin)
    flux = np.where(q != 0, q*np.nan_to_num(donor), 0.)
    denominator = q.sum(axis=(1,2))
    if np.any(abs(denominator) < 1e-18): raise ValueError('Zero axial net flow')
    return flux.sum(axis=(1,2))/denominator-273.15


def render(run, out):
    result = json.loads((run/'result.json').read_text())
    if not result['passed']: raise ValueError('Unconverged result')
    g = GyroidCut.load(run/'geometry.npz',result['geometry']);core_end=.004+g.core_periods*PERIOD;total_mm=g.edges[0][-1]*1000
    T = np.load(run/'temperature.npz')['temperature_K']; p = g.patches
    out.mkdir(parents=True,exist_ok=True)
    norm = Normalize(8.8,49.5); cmap = plt.get_cmap('coolwarm')
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig = plt.figure(figsize=(17,10),facecolor='#f7f9fc')
    gs = fig.add_gridspec(2,3,left=.035,right=.97,top=.83,bottom=.22,hspace=.30,height_ratios=[1.8,1])
    sh,sc=result['streams']['hot'],result['streams']['cold']
    names = [(1,'HOT-WATER PASSAGE',f"Flow  +x   |   {sh['inlet_K']-273.15:.2f} -> {sh['outlet_K']-273.15:.2f} C"),
             (2,'COLD-WATER PASSAGE',f"Flow  -x   |   {sc['outlet_K']-273.15:.2f} <- {sc['inlet_K']-273.15:.2f} C"),
             (0,'SOLID GYROID','Conduction through the separating wall')]
    nc = int(np.prod(g.shape)); zcut = g.edges[2][g.shape[2]//2]
    for col,(phase,title,subtitle) in enumerate(names):
        ax = fig.add_subplot(gs[0,col],projection='3d',facecolor='#f7f9fc')
        keep = np.isfinite(p['triangles']).all(axis=(1,2)) & (p['point'][:,0]>=.004) & (p['point'][:,0]<=core_end) & (p['point'][:,2]>=zcut-1e-12)
        if phase: keep &= p['phase']==phase
        tri = p['triangles'][keep]
        index = (p['phase'][keep]*nc+p['fluid'][keep]) if phase else p['solid'][keep]
        values = T.ravel()[index]-273.15
        st, sv = section_polygons(g,T,phase)
        tri = np.concatenate([tri,st]); values = np.concatenate([values,sv])
        if not np.isfinite(values).all(): raise ValueError('Invalid displayed temperature')
        ax.add_collection3d(Poly3DCollection(tri[:,:,[0,2,1]]*1000,facecolors=cmap(norm(values)),linewidths=0,antialiased=False))
        ax.set(xlim=(4,core_end*1000),ylim=(SHELL*1000,(SHELL+PERIOD)*1000),zlim=(SHELL*1000,(SHELL+PERIOD)*1000),xlabel='x [mm]',ylabel='z [mm]',zlabel='y [mm]')
        ax.set_box_aspect((g.core_periods,1,1)); ax.view_init(24,-65)
        ax.set_title(title+'\n'+subtitle,fontsize=11,pad=17,linespacing=1.6)
        ax.tick_params(labelsize=8); ax.set_xticks([4,(.004+core_end)*500,core_end*1000]); ax.set_yticks([1,5,9]); ax.set_zticks([1,5,9])
        ax.text2D(.5,-.025,'Core cutaway | front half removed',transform=ax.transAxes,ha='center',fontsize=9,color='#596679')
        ax2 = fig.add_subplot(gs[1,col],facecolor='#e5eaf1')
        xx, yy = np.meshgrid(np.linspace(.004,core_end,769),np.linspace(SHELL,SHELL+PERIOD,385),indexing='ij')
        pts = np.stack([xx,yy,np.full_like(xx,zcut+1e-12)],axis=-1)
        region = np.zeros(xx.shape,dtype=int)
        for ph in (1,2): region[g.field(pts,ph)>0] = ph
        index3 = np.clip(np.floor(pts/g.h).astype(int),0,np.array(g.shape)-1)
        temp = T[phase,index3[...,0],index3[...,1],index3[...,2]]-273.15
        temp = np.ma.masked_where(region!=phase,temp)
        ax2.pcolormesh(xx*1000,yy*1000,temp,cmap=cmap,norm=norm,shading='nearest',rasterized=True)
        for ph in (1,2): ax2.contour(xx*1000,yy*1000,g.field(pts,ph),levels=[0],colors='#37475c',linewidths=.35)
        ax2.set(xlabel='x [mm]',ylabel='y [mm]',aspect='equal',title=f'Interior plane | z = {zcut*1000:.3f} mm')
        if phase:
            ax2.annotate('',xy=(.90 if phase==1 else .1,.07),xytext=(.1 if phase==1 else .9,.07),xycoords='axes fraction',arrowprops=dict(arrowstyle='->',lw=2,color='#37475c'))
    fig.suptitle('Two isolated water passages. One conducting Gyroid.',fontsize=22,fontweight='bold',y=.96,color='#182d46')
    flow=result['streams']['hot']['prescribed_port_net_kg_s']*3600
    fig.text(.5,.897,f'Computed steady 3D CHT  |  {flow:.3f} kg/h each  |  {result["heat_transfer_W"]:.3f} W  |  grid {g.h*1000:.3f} mm  |  shared temperature scale',ha='center',fontsize=12)
    cax=fig.add_axes([.23,.135,.54,.019]);fig.colorbar(plt.cm.ScalarMappable(norm=norm,cmap=cmap),cax=cax,orientation='horizontal',label='Computed phase temperature [deg C]',ticks=[8.8,20,30,40,49.5])
    fig.text(.5,.025,'Colours: phase-cell temperature (including near-wall fluid), not an assumed wall temperature. Grey: other phases hidden.\nBlack lines: actual represented material interfaces. Core only; inlet/outlet values refer to the complete device including straight extensions.\nLaminar, constant properties, first-order embedded CHT; no mesh-independent performance claim.',ha='center',fontsize=9,color='#526174',linespacing=1.5)
    fig.savefig(out/'separated_temperature.png',dpi=160);plt.close(fig)

    hot=np.load(run/'hot_checkpoint.npz')['volume_flux_0']
    cold=-np.load(run/'cold_checkpoint.npz')['volume_flux_0'][::-1]
    bh=bulk_curve(g,T,1,hot,result['streams']['hot']['inlet_K'])
    bc=bulk_curve(g,T,2,cold,result['streams']['cold']['inlet_K'])
    solid=np.nansum(T[0]*g.volume[0],axis=(1,2))/g.volume[0].sum(axis=(1,2))-273.15
    df,ds=interface_distances(g); j=p['phase']*nc+p['fluid']; i=p['solid']
    q=p['area']/(df/WATER['k_W_mK']+ds/STEEL['k_W_mK'])*(T.ravel()[j]-T.ravel()[i])
    reverse={}
    for phase,name in [(1,'hot'),(2,'cold')]:
        expected=q[p['phase']==phase]*(1 if phase==1 else -1)
        reverse[name]=dict(reverse_W=float(-expected[expected<0].sum()),forward_W=float(expected[expected>0].sum()))
    audit=dict(source_run=str(run.resolve()),minimum_same_x_bulk_difference_K=float(np.min(bh-bc)),
        maximum_same_x_bulk_difference_K=float(np.max(bh-bc)),outlet_cross_K=result['streams']['cold']['outlet_K']-result['streams']['hot']['outlet_K'],
        axial_bulk_definition='Signed upwind advective enthalpy flux / signed net volume flux at each x face; both curves share global x',
        solid_curve_definition='Volume-weighted solid temperature in each x slab, including enclosure',
        interface_reverse_heat=reverse,x_m=g.edges[0].tolist(),hot_bulk_C=bh.tolist(),cold_bulk_C=bc.tolist())
    (out/'temperature_audit.json').write_text(json.dumps(audit,indent=2))
    fig=plt.figure(figsize=(12,7.7),facecolor='#f7f9fc');ax=fig.add_axes([.09,.32,.82,.50],facecolor='white')
    ax.axvspan(4,core_end*1000,color='#e8edf5',alpha=.7,label='Gyroid core')
    ax.plot(g.edges[0]*1000,bh,lw=2.5,color='#bc382e',label='Hot water: signed enthalpy-flux bulk')
    ax.plot(g.edges[0]*1000,bc,lw=2.5,color='#236bae',label='Cold water: signed enthalpy-flux bulk')
    ax.plot(g.centres[0]*1000,solid,lw=1.8,color='#525d6e',ls='--',label='Solid: volume-weighted slab mean')
    ax.set(xlim=(0,total_mm),ylim=(5,53),xlabel='Same physical position x [mm]',ylabel='Temperature [deg C]')
    ax.legend(loc='upper right',fontsize=9);ax.grid(alpha=.16)
    for y,xy,xytext,color in [(50,(total_mm-2,50),(2,50),'#bc382e'),(7,(2,7),(total_mm-2,7),'#236bae')]:
        ax.annotate('',xy=xy,xytext=xytext,arrowprops=dict(arrowstyle='->',color=color,lw=1.8))
    fig.suptitle('The outlets are at opposite ends.',fontsize=22,fontweight='bold',y=.95,color='#182d46')
    fig.text(.5,.875,f'At every x section here, hot bulk > cold bulk. Minimum difference: {np.min(bh-bc):.2f} K.',ha='center',fontsize=12)
    left=f"x = 0 mm\nHot IN    {result['streams']['hot']['inlet_K']-273.15:.2f} C\nCold OUT  {result['streams']['cold']['outlet_K']-273.15:.2f} C"
    right=f"x = {total_mm:g} mm\nHot OUT   {result['streams']['hot']['outlet_K']-273.15:.2f} C\nCold IN   {result['streams']['cold']['inlet_K']-273.15:.2f} C"
    fig.text(.19,.205,left,ha='center',va='center',fontsize=12,linespacing=1.5)
    fig.text(.81,.205,right,ha='center',va='center',fontsize=12,linespacing=1.5)
    fig.text(.5,.20,'HOT  ---------->\n\nCOLD <----------',ha='center',va='center',fontsize=12,color='#37475c')
    fig.text(.5,.065,'A cold outlet hotter than the hot outlet is possible in counterflow.\nThe outlets are at different locations; their crossover alone does not imply cold-to-hot heat transfer.',ha='center',fontsize=11,linespacing=1.6)
    fig.savefig(out/'counterflow_positions.png',dpi=160);plt.close(fig)
    print(json.dumps({k:v for k,v in audit.items() if k not in ('x_m','hot_bulk_C','cold_bulk_C')},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if os.name=='nt':
        import psutil
        psutil.Process().cpu_affinity(list(range(16,24)));psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    render(a.run,a.output)
