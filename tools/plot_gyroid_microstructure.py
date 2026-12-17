"""Categorical geometry sections; colours are materials, not temperature."""
from pathlib import Path
import os,json
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
import numpy as np,psutil
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.patches import Patch
from plot_gyroid_separated import section_polygons
from lica_thermal.gyroid_cut import GyroidCut,SHELL
ROOT=Path(__file__).resolve().parents[1]


def main():
    psutil.Process().cpu_affinity([23]);psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    source=ROOT/'verification/gyroid_microstructure_001';report=json.loads((source/'result.json').read_text())
    out=ROOT/'reports/gyroid_microstructure';out.mkdir(exist_ok=True)
    fig,axes=plt.subplots(2,3,figsize=(14,8.6));fig.subplots_adjust(top=.82,bottom=.10,hspace=.53,wspace=.2)
    records=[dict(id='Base',label='Baseline: 8 mm cells',geometry=report['baseline'])]+report['candidates']
    colors=['#8b98a6','#e99566','#70a7ce']
    for ax,record in zip(axes.ravel(),records):
        g=GyroidCut(48) if record['id']=='Base' else GyroidCut.load(source/record['id']/'geometry.npz',record['geometry'])
        for phase in (0,1,2):
            triangles,_=section_polygons(g,None,phase);vertices=triangles[:,:,:2]*1000-np.array([4,SHELL*1000])
            ax.add_collection(PolyCollection(vertices,facecolors=colors[phase],edgecolors='none',linewidths=0,antialiaseds=False,rasterized=True))
        ar=record['geometry']['interface_area_m2'][0]/report['baseline']['interface_area_m2'][0]-1
        ax.set(xlim=(0,16),ylim=(0,8),aspect='equal',xlabel='Core x [mm]',ylabel='y [mm]')
        ax.set_title(record['id']+' / '+record['label'],fontsize=11,fontweight='bold',pad=24)
        ax.text(.5,1.025,f'Hot-side interface area {ar*100:+.1f}% | separator bound {record["geometry"]["separator_distance_lower_bound_m"]*1000:.3f} mm',transform=ax.transAxes,ha='center',fontsize=8.5)
    ax=axes.ravel()[-1];ax.axis('off')
    ax.legend(handles=[Patch(color=colors[1],label='Hot-water passage'),Patch(color=colors[2],label='Cold-water passage'),Patch(color=colors[0],label='Conducting solid')],loc='upper left',frameon=False,fontsize=11)
    ax.text(.02,.55,'Actual represented geometry only.\nNo temperature or velocity result is shown.\n\nSame envelope and material volume at n48.\nM4 retains the baseline port pattern.\nOther refined designs change port apertures.\nBoth passages are connected in 3D.',transform=ax.transAxes,va='top',fontsize=10,linespacing=1.5)
    fig.suptitle('Smaller Gyroid cells: four design directions',fontsize=22,fontweight='bold',y=.98)
    fig.text(.5,.91,'Primary objective: absolute heat transfer at matched flow. Pressure and pumping power remain separate reported costs.',ha='center',fontsize=11)
    fig.text(.5,.035,'Mid-z material section | h = 0.1667 mm | new designs: 24–32 cells per smallest nominal period | variable wall thickness, not a constant-thickness manufacturing model',ha='center',fontsize=9,color='#53616e')
    fig.savefig(out/'geometry_options.png',dpi=160);fig.savefig(out/'geometry_options.pdf');plt.close(fig)


if __name__=='__main__':main()
