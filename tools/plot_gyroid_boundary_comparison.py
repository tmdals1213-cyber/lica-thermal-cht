"""Compare the archived whole-cell geometry with its analytic target surface.

Diagnostic only: no surface rendering or marker generated here changes the
momentum, projection or thermal operators used in the archived calculation.
"""
from pathlib import Path
import argparse, json, os, sys
os.environ.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='8')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch, Rectangle
from matplotlib.lines import Line2D
from scipy.optimize import brentq
from lica_thermal.gyroid_exchanger import check_package
from lica_thermal.model import gyroid_field


def render(prepared, output):
    check_package(prepared)
    with np.load(prepared/'regions.npz') as data:
        r = data['region']; edges = [data['edges_'+a] for a in 'xyz']
    centers = [(e[:-1]+e[1:])/2 for e in edges]
    mid = len(centers[0])//2; x = centers[0][mid]
    shell = .008/12
    geom = dict(period_m=.008, level_half_width=.65,
                lower_m=[.004, shell, shell], upper_m=[.020, shell+.008, shell+.008],
                origin_m=[.004, shell, shell])
    def field(y, z):
        return gyroid_field(geom, [np.asarray(x), np.asarray(y), np.asarray(z)])
    # Inspect the interior sheet; housing planes are outside this zoom.
    low, high = shell+.001, shell+.005
    fine = np.linspace(low, high, 501); yy, zz = np.meshgrid(fine, fine, indexing='ij')
    f = field(yy, zz)
    analytic = np.zeros_like(f); analytic[f>.65] = 1; analytic[f<-.65] = 2
    colors = ['#aab2bc', '#f0aca2', '#96c9ed']
    cmap = ListedColormap(colors); norm = BoundaryNorm([-.5,.5,1.5,2.5], 3)
    fig, axes = plt.subplots(1, 3, figsize=(15, 6.1))
    fig.subplots_adjust(left=.045, right=.985, bottom=.27, top=.77, wspace=.19)
    axes[0].pcolormesh(edges[2]*1000, edges[1]*1000, r[mid], cmap=cmap, norm=norm, shading='flat')
    for ax in axes[1:]:
        ax.pcolormesh(zz*1000, yy*1000, analytic, cmap=cmap, norm=norm, shading='nearest')
    for ax in axes:
        ax.contour(zz*1000, yy*1000, f, levels=[-.65,.65], colors='#172535', linewidths=1.7, linestyles='solid')
        for e in edges[1]: ax.axhline(e*1000, color='#687582', lw=.5, alpha=.65)
        for e in edges[2]: ax.axvline(e*1000, color='#687582', lw=.5, alpha=.65)
        ax.set(xlim=(low*1000,high*1000), ylim=(low*1000,high*1000),
               xlabel='z [mm]', ylabel='y [mm]', aspect='equal')
    # True level-set intersections along cell-centre links. These are geometry
    # samples, NOT the staggered velocity forcing points from a native solve.
    samples=[]
    for axis in (0,1):
        for a in range(len(centers[1])):
            for b in range(len(centers[2])):
                q = np.array([centers[1][a], centers[2][b]])
                if not np.all((q>low)&(q<high)): continue
                idx = [a,b]; idx[axis] += 1
                if idx[axis]>=len(centers[axis+1]): continue
                end = np.array([centers[1][idx[0]],centers[2][idx[1]]])
                for level in (-.65,.65):
                    fa, fb = field(*q)-level, field(*end)-level
                    if fa*fb>=0: continue
                    t = brentq(lambda s: float(field(*(q+s*(end-q)))-level),0,1,xtol=1e-14)
                    pt=q+t*(end-q); samples.append([*pt,level,float(abs(field(*pt)-level))])
    s=np.asarray(samples)
    axes[1].scatter(s[:,1]*1000,s[:,0]*1000,s=12,color='#e1a000',edgecolors='#5c4500',linewidths=.3,zorder=5)
    # Mark grid cells intersected by contours in this slice using a dense sample.
    # This is a display diagnostic, not 3D volume/aperture reconstruction.
    intersected=0
    for a in range(len(edges[1])-1):
        for b in range(len(edges[2])-1):
            lo=np.array([edges[1][a],edges[2][b]]); hi=np.array([edges[1][a+1],edges[2][b+1]])
            if np.any(hi<=low) or np.any(lo>=high): continue
            v,w=np.meshgrid(np.linspace(lo[0],hi[0],13),np.linspace(lo[1],hi[1],13),indexing='ij')
            values=field(v,w)
            if any(values.min()<level<values.max() for level in (-.65,.65)):
                axes[2].add_patch(Rectangle((lo[1]*1000,lo[0]*1000),(hi[1]-lo[1])*1000,(hi[0]-lo[0])*1000,
                    fill=False,edgecolor='#d68a00',linewidth=1.6));intersected+=1
    for ax,title in zip(axes,['Current CHT branch\nWhole-cell material assignment',
                            'Interpolated IBM concept\nFixed grid + true surface location',
                            'Cut-cell concept\nSplit only the intersected cells']):
        ax.set_title(title,fontsize=12,pad=10)
    fig.suptitle('Gyroid boundary: the surface and the calculation grid are different',fontsize=18,fontweight='bold',y=.96)
    fig.text(.5,.875,f'Actual input geometry section at x = {x*1000:.3f} mm | background spacing {np.diff(edges[0])[0]*1000:.3f} mm',ha='center',fontsize=11)
    fig.legend(handles=[Patch(color=colors[1],label='Hot passage'),Patch(color=colors[2],label='Cold passage'),
        Patch(color=colors[0],label='Solid wall'),Line2D([],[],color='#172535',lw=1.7,label='Analytic surface'),
        Line2D([],[],marker='o',lw=0,color='#e1a000',label='Surface / centre-link intersection')],
        loc='lower center',bbox_to_anchor=(.5,.15),ncol=5,frameon=False,fontsize=9)
    fig.text(.5,.12,'IBM: interpolate velocity and temperature to the real interface.   |   Cut cells: also reconstruct volumes and open-face areas.',ha='center',fontsize=10)
    fig.text(.5,.07,'Right two panels show geometry treatment concepts, not implemented solver results.\nA smooth rendering alone does not change the flow or thermal boundary condition.',ha='center',fontsize=10,color='#384a5a')
    output.parent.mkdir(parents=True,exist_ok=True);fig.savefig(output,dpi=150);plt.close(fig)
    audit=dict(prepared=str(prepared.resolve()),section_x_m=float(x),grid_spacing_m=float(np.diff(edges[0])[0]),
        surface_link_intersections=len(samples),max_level_residual=float(s[:,-1].max()),
        displayed_intersected_cells=intersected,solver_operators_changed=False,
        scope='Analytic-surface geometry diagnostic, not cut-cell/ghost-cell solver execution')
    if audit['max_level_residual']>1e-11:raise ValueError('Surface intersection check failed')
    output.with_suffix('.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
    return audit


if __name__=='__main__':
    import psutil
    process=psutil.Process();process.cpu_affinity(list(range(16,24)))
    if os.name=='nt':process.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prepared',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    print(json.dumps(render(a.prepared,a.output),indent=2))
